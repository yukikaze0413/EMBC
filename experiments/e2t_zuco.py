"""Official Wang & Ji (AAAI 2022) EEG-To-Text (BrainTranslator) trained & evaluated on the complete ZuCo 1.0+2.0
corpus (SR + NR + TSR; 1,534 canonical sentences, 30 readers) under our exact TRACE/GLIM evaluation protocol.

Uses unmodified official code from external/EEG-To-Text (`model_decoding.BrainTranslator`, `train_decoding.train_model`)
with official one-step hyperparameters (SGD lr=5e-7, momentum=0.9, StepLR(30, 0.1), batch_size=32, seed=312, 30 epochs,
BART-large, float src_key_padding_mask with MHA fastpath disabled to match training).

Evaluates the locked test set ONCE across:
  - real        : Real word-level EEG embeddings (840-d GD 8-band)
  - near        : Temporal-neighbour real EEG (same reader/file, nearest different sentence)
  - donor       : Same-reader same-length donor real EEG
  - noise_infer : Length/segmentation-matched Gaussian N(0,1) noise fed to the real-trained model
  - noise       : Full retrain from scratch on length/segmentation-matched Gaussian N(0,1) noise
  + free generation (official BrainTranslator.generate, beam=4, no teacher forcing) on real, near, and noise.

Run with external/venv_e2t/bin/python:
  external/venv_e2t/bin/python experiments/e2t_zuco.py [--smoke] [--epochs 30] [--no-noise-retrain]
Outputs -> experiments/runs/e2t/e2t_test.pkl
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import SGD, lr_scheduler
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "experiments"
E2T_REPO = ROOT / "external" / "EEG-To-Text"
sys.path[:0] = [str(E2T_REPO), str(ROOT), str(ROOT / "scripts"), str(S)]
import model_decoding  # noqa: E402  (official unmodified)
import train_decoding  # noqa: E402  (official unmodified)
from e2t.baselines import center_loo, donors_for, nra_of  # noqa: E402
from e2t.decode import make_pools  # noqa: E402

BART = str(sorted(Path.home().glob(".cache/huggingface/hub/models--facebook--bart-large/snapshots/*"))[0])
DATA = S / "data" / "e2t_official"
OUT = S / "runs" / "e2t"
MAX_LEN, D_IN = 56, 840
LR, MOMENTUM, BSZ, SEED = 5e-7, 0.9, 32, 312
DEV = torch.device("cuda:0")

# Match official BrainTranslator float mask behavior consistently across train and eval
torch.backends.mha.set_fastpath_enabled(False)
torch.set_float32_matmul_precision("high")

ROWS = None
TOK_CACHE: dict = {}


def rows_array():
    global ROWS
    if ROWS is None:
        ROWS = np.load(DATA / "rows.npy", mmap_mode="r")
    return ROWS


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def eeg_of(r, noise: bool) -> torch.Tensor:
    """[MAX_LEN, 840] padded input embeddings of recording r."""
    x = torch.zeros(MAX_LEN, D_IN)
    n = int(r.seq_len)
    if noise:
        x[:n] = torch.from_numpy(np.random.default_rng(_seed(r.rec)).standard_normal((n, D_IN)).astype(np.float32))
    else:
        x[:n] = torch.from_numpy(np.array(rows_array()[int(r.offset) : int(r.offset) + n]))
    return x


def masks(n: int):
    m = torch.zeros(MAX_LEN)
    m[:n] = 1
    return m, 1 - m


class OfficialTuple(Dataset):
    """Exact tuple layout expected by official train_decoding.train_model."""

    def __init__(self, meta: pd.DataFrame, noise: bool):
        self.meta, self.noise = meta.reset_index(drop=True), noise

    def __len__(self):
        return len(self.meta)

    def __getitem__(self, i):
        r = self.meta.iloc[i]
        m, inv = masks(int(r.seq_len))
        tgt = torch.as_tensor(r.target_ids)
        return (
            eeg_of(r, self.noise),
            int(r.seq_len),
            m,
            inv,
            tgt,
            (tgt != 1).long(),
            torch.tensor(-100),
            torch.zeros(D_IN),
        )


def new_model():
    from transformers import BartForConditionalGeneration

    bart = BartForConditionalGeneration.from_pretrained(BART)
    return model_decoding.BrainTranslator(
        bart,
        in_feature=D_IN,
        decoder_embedding_size=1024,
        additional_encoder_nhead=8,
        additional_encoder_dim_feedforward=2048,
    )


class Tee(io.TextIOBase):
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for t in self.s:
            t.write(x)
        return len(x)

    def flush(self):
        for t in self.s:
            t.flush()


def train(tr: pd.DataFrame, dv: pd.DataFrame, noise: bool, epochs: int, tag: str, limit=None):
    from transformers import BartTokenizer

    d = OUT / tag
    d.mkdir(parents=True, exist_ok=True)
    state_path = d / "resume.pt"
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    tok = BartTokenizer.from_pretrained(BART)
    model = new_model().to(DEV)
    for p in model.parameters():
        p.requires_grad = True
    opt = SGD(model.parameters(), lr=LR, momentum=MOMENTUM)
    sched = lr_scheduler.StepLR(opt, step_size=30, gamma=0.1)
    if limit:
        tr, dv = tr.iloc[:limit], dv.iloc[: max(8, limit // 8)]
    loaders = {
        "train": DataLoader(OfficialTuple(tr, noise), batch_size=BSZ, shuffle=True, num_workers=4, pin_memory=True),
        "dev": DataLoader(OfficialTuple(dv, noise), batch_size=1, shuffle=False, num_workers=2),
    }
    train_decoding.tokenizer = tok
    train_decoding.dataset_sizes = {"train": len(tr), "dev": len(dv)}
    hist, start = [], 0
    if state_path.exists():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        torch.set_rng_state(st["rng"])
        torch.cuda.set_rng_state_all(st["cuda_rng"])
        np.random.set_state(st["np_rng"])
        hist, start = st["hist"], st["epoch"]
        print(f"[{tag}] resumed after epoch {start}", flush=True)
    t0 = time.time()
    for ep in range(start, epochs):
        ep_t0 = time.time()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            model = train_decoding.train_model(
                loaders,
                DEV,
                model,
                nn.CrossEntropyLoss(),
                opt,
                sched,
                num_epochs=1,
                checkpoint_path_best=str(d / "official_best.pt"),
                checkpoint_path_last=str(d / "official_last.pt"),
            )
        txt = buf.getvalue()
        tr_m = re.findall(r"train Loss: ([0-9.eE+-]+)", txt)
        dv_m = re.findall(r"dev Loss: ([0-9.eE+-]+)", txt)
        rec = {
            "epoch": ep + 1,
            "train_loss": float(tr_m[-1]) if tr_m else None,
            "dev_loss": float(dv_m[-1]) if dv_m else None,
            "sec": round(time.time() - ep_t0, 1),
        }
        hist.append(rec)
        print(f"[{tag}] {json.dumps(rec)}", flush=True)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "epoch": ep + 1,
                "hist": hist,
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "np_rng": np.random.get_state(),
            },
            state_path,
        )
    for f in ("official_best.pt", "official_last.pt"):
        (d / f).unlink(missing_ok=True)
    return model, hist, time.time() - t0


def _row(source, rec):
    mp, lookup = source
    s = lookup.loc[mp[rec]]
    return pd.Series({"rec": mp[rec], "offset": s["offset"], "seq_len": s["seq_len"]})


@torch.no_grad()
def score(model, recs: pd.DataFrame, sent_text, pools, noise: bool, source=None, chunk=64):
    """Sum of candidate token log-probabilities given EEG."""
    from transformers import BartTokenizer

    tok = BartTokenizer.from_pretrained(BART)
    model.eval()
    out = {}
    for r in recs.itertuples():
        src = r if source is None else _row(source, r.rec)
        x = eeg_of(src, noise)[None].to(DEV)
        m, inv = masks(int(src.seq_len))
        enc = model.addin_forward(x, inv[None].to(DEV))
        pool = pools[r.sid]
        lp = []
        for b in range(0, len(pool), chunk):
            cs = pool[b : b + chunk]
            key = tuple(int(c) for c in cs)
            if key not in TOK_CACHE:
                TOK_CACHE[key] = tok(
                    [sent_text[c] for c in key],
                    padding="max_length",
                    max_length=MAX_LEN,
                    truncation=True,
                    return_tensors="pt",
                ).input_ids
            lab = TOK_CACHE[key].to(DEV)
            lab_m = lab.clone()
            lab_m[lab_m == tok.pad_token_id] = -100
            o = model.pretrained(
                inputs_embeds=enc.expand(len(cs), -1, -1),
                attention_mask=m[None].expand(len(cs), -1).to(DEV),
                labels=lab_m,
                return_dict=True,
            )
            l = torch.log_softmax(o.logits.float(), -1).gather(2, lab.clamp(min=0)[..., None])[..., 0]
            lp.append(((l * (lab_m != -100)).sum(1)).cpu().numpy())
        out[r.rec] = np.concatenate(lp)
    return out


@torch.no_grad()
def generate(model, recs: pd.DataFrame, noise: bool, source=None, bs=32):
    """Official BrainTranslator.generate (beam=4, no teacher forcing)."""
    from transformers import BartTokenizer

    tok = BartTokenizer.from_pretrained(BART)
    model.eval()
    out, rl = {}, list(recs.itertuples())
    for b in range(0, len(rl), bs):
        rb = rl[b : b + bs]
        srcs = [r if source is None else _row(source, r.rec) for r in rb]
        X = torch.stack([eeg_of(s, noise) for s in srcs]).to(DEV)
        mm = [masks(int(s.seq_len)) for s in srcs]
        M = torch.stack([m for m, _ in mm]).to(DEV)
        INV = torch.stack([i for _, i in mm]).to(DEV)
        ids = model.generate(X, M, INV, None, num_beams=4, max_length=MAX_LEN)
        for r, t in zip(rb, tok.batch_decode(ids, skip_special_tokens=True)):
            out[r.rec] = t.strip()
    return out


def package(recs, pools, scores, donor_sid=None, gen=None):
    out = []
    for r in recs.itertuples():
        if r.rec not in scores:
            continue
        pool = pools[r.sid]
        d = {
            "rec": r.rec,
            "subject": r.subject,
            "sid": int(r.sid),
            "pool": pool,
            "true_idx": int(np.flatnonzero(pool == r.sid)[0]),
            "score": scores[r.rec],
        }
        if donor_sid is not None:
            d["donor_sid"] = donor_sid.get(r.rec, -1)
        if gen is not None:
            d["generated"] = gen.get(r.rec)
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-gen", action="store_true", help="skip slow beam-4 free generation")
    ap.add_argument("--no-noise-retrain", action="store_true", help="train real model only (still scores noise_infer)")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / ("final_smoke.pkl" if args.smoke else "e2t_test.pkl")
    if target.exists() and not args.smoke:
        raise SystemExit(f"already exists: {target}")

    meta = pd.read_pickle(DATA / "meta.pkl")
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    sent_text = {int(s): " ".join(json.loads(w)) for s, w in zip(reg["sid"], reg["words_json"])}
    pools = make_pools(reg)

    dev = meta[meta["split"] == "dev"].reset_index(drop=True)
    if args.smoke:
        epochs, limit = 1, 256
        tr = dev[dev["fold"] != 4].reset_index(drop=True)
        test = dev[dev["fold"] == 4].iloc[:120].reset_index(drop=True)
    else:
        epochs, limit = args.epochs, None
        tr = dev
        test = meta[meta["split"] == "test"].reset_index(drop=True)
    log_dev = dev[dev["fold"] == 4].iloc[:64].reset_index(drop=True)

    print(f"E2T BrainTranslator: train={len(tr)}, test={len(test)}, epochs={epochs}, smoke={args.smoke}", flush=True)

    donor = donors_for(test)
    near = {}
    for _, g in test.groupby("file"):
        g = g.sort_values("sent_idx")
        for r in g.itertuples():
            c = g[g["sid"] != r.sid]
            if len(c):
                near[r.rec] = c.loc[(c["sent_idx"] - r.sent_idx).abs().idxmin(), "rec"]
    sid_of = dict(zip(test["rec"], test["sid"]))
    donor_sid = {k: int(sid_of[v]) for k, v in donor.items()}
    lookup = test.set_index("rec")

    out = {"meta": {"epochs": epochs, "n_train": len(tr), "n_test": len(test)}}
    conds = [("real", False)] if args.no_noise_retrain else [("real", False), ("noise", True)]

    for cond_model, noise in conds:
        tag = f"final_{cond_model}" + ("_smoke" if args.smoke else "")
        model, hist, secs = train(tr, log_dev, noise, epochs, tag, limit=limit)
        out["meta"][f"{cond_model}_train_min"] = round(secs / 60.0, 2)
        out["meta"][f"{cond_model}_hist"] = hist

        t_sc = time.time()
        sc = score(model, test, sent_text, pools, noise)
        gen = None if args.skip_gen else generate(model, test, noise)
        out[cond_model] = package(test, pools, sc, donor_sid, gen)
        print(f"[{cond_model}] scored test in {(time.time()-t_sc)/60:.1f} min", flush=True)

        if cond_model == "real":
            # Length/segmentation-matched Gaussian noise at inference
            t_ni = time.time()
            sc_ni = score(model, test, sent_text, pools, True)
            out["noise_infer"] = package(test, pools, sc_ni, donor_sid, None)
            print(f"[noise_infer] scored in {(time.time()-t_ni)/60:.1f} min", flush=True)

            for cname, mp in (("donor", donor), ("near", near)):
                t_c = time.time()
                sub = test[test["rec"].isin(mp)]
                s2 = score(model, sub, sent_text, pools, False, source=(mp, lookup))
                g2 = None if (args.skip_gen or cname != "near") else generate(model, sub, False, source=(mp, lookup))
                out[cname] = package(sub, pools, s2, donor_sid, g2)
                print(f"[{cname}] scored {len(sub)} recs in {(time.time()-t_c)/60:.1f} min", flush=True)
        del model
        torch.cuda.empty_cache()

    with target.open("wb") as fh:
        pickle.dump(out, fh)

    recs = pd.DataFrame([{"rec": r["rec"], "sid": r["sid"]} for r in out["real"]])
    summary = {}
    for c in ("real", "near", "donor", "noise_infer", "noise"):
        if c not in out:
            continue
        sc_map = {r["rec"]: r["score"] for r in out[c]}
        summary[c] = {
            "raw": round(nra_of(sc_map, recs, pools, False), 4),
            "loo": round(nra_of(center_loo(sc_map, recs, pools), recs, pools, False), 4),
        }
    print("[E2T SUMMARY] " + json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
