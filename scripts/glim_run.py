"""Official GLIM (external/GLIM, commit e1f202c) trained on OUR split and scored under OUR protocol.

Run with external/venv_glim/bin/python. The GLIM model, prompt embedder, EEG encoder, aligner,
losses, dataset class and text-distinct batch sampler are used unchanged; this driver only
(1) supplies our train/val/test assignment, (2) loads EEG lazily from data/glim/eeg.npy,
(3) scores candidates as cosine(EEG embedding, text embedding) exactly like GLIM's retrieval head,
(4) adds control inputs (donor, temporal neighbour, duration-preserving noise).

  select : train on dev folds 0-3 (val = fold 4), checkpoint every K epochs, pick the epoch with
           the best candidate-centred fold-4 normalized rank (never loads test EEG)
  final  : retrain on all dev for the selected epochs (real EEG, and duration-preserving noise),
           then score the locked test set once and free-generate text (beam 2, as GLIM.predict)
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import typing
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.Dict, torch.Any = typing.Dict, typing.Any          # GLIM annotations predate torch 2.5
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "GLIM"))
sys.path.insert(0, str(ROOT))
import lightning as L  # noqa: E402
from lightning.pytorch.callbacks import ModelCheckpoint  # noqa: E402
from lightning.pytorch.loggers import CSVLogger  # noqa: E402
from transformers.modeling_outputs import BaseModelOutput  # noqa: E402

from model.glim import GLIM  # noqa: E402
from data.datamodule import GLIMDataModule, GLIMSampler, ZuCoDataset  # noqa: E402
from e2t.baselines import center_by_candidate, donors_for, nra_of  # noqa: E402
from e2t.decode import make_pools  # noqa: E402

OUT = ROOT / "runs" / "glim"
T5 = str(ROOT / "external" / "models" / "flan-t5-large")
TARGETS = ["lexical simplification (v0)", "lexical simplification (v1)", "semantic clarity (v0)",
           "semantic clarity (v1)", "syntax simplification (v0)", "syntax simplification (v1)",
           "naive rewritten", "naive simplified"]
EEG = None


def eeg_array():
    global EEG
    if EEG is None:
        EEG = np.load(ROOT / "data" / "glim" / "eeg.npy", mmap_mode="r")
    return EEG


def materialise(eeg_index: int, length: int, noise: bool) -> tuple[np.ndarray, np.ndarray]:
    x = np.zeros((1280, 128), np.float32)
    if noise:   # duration-preserving noise: same validity mask, no EEG content
        x[:length, :104] = np.random.default_rng(int(eeg_index)).standard_normal((length, 104))
    else:
        x[:, :104] = eeg_array()[eeg_index]
    m = np.zeros(1280, np.int8)
    m[:length] = 1
    return x, m


class LazyZuCo(ZuCoDataset):
    """GLIM's ZuCoDataset with 'eeg' / 'mask' columns holding the memmap row and valid length."""
    noise = False

    def __getitem__(self, idx):
        item = super().__getitem__(idx) if False else None   # base would call torch.from_numpy on ints
        x, m = materialise(self.data["eeg"][idx], self.data["mask"][idx], self.noise)
        d = self.data
        return {"eeg": torch.from_numpy(x), "mask": torch.from_numpy(m), "prompt": d["prompt"][idx],
                "text uid": d["text uid"][idx], "input text": d["input text"][idx],
                "target text": d["target text"][idx], "sentiment label": d["sentiment label"][idx],
                "relation label": d["relation label"][idx], "raw task key": d["raw task key"][idx],
                "raw input text": d["raw input text"][idx], "all target texts": d["all target texts"][idx]}


class OurDataModule(GLIMDataModule):
    def __init__(self, df: pd.DataFrame, noise: bool, **kw):
        self._df, self._noise = df, noise
        p = OUT / "_placeholder.df"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
        super().__init__(data_path=str(p), **kw)

    def setup(self, stage: str) -> None:
        LazyZuCo.noise = self._noise
        if stage == "fit":
            self.train_set = LazyZuCo(self._df, "train")
            self.val_set = LazyZuCo(self._df, "val")
            self.n_target_text = self.val_set.n_target_text


def glim_frame(meta: pd.DataFrame, phase_of) -> pd.DataFrame:
    df = pd.DataFrame({
        "eeg": meta["eeg_index"].to_numpy(), "mask": meta["eeg_len"].to_numpy(),
        "task": meta["glim_task"], "dataset": meta["glim_dataset"], "subject": meta["glim_subject"],
        "text uid": meta["sid"].astype(int), "input text": meta["input text"],
        "sentiment label": meta["sentiment label"], "relation label": meta["relation label"],
        "phase": [phase_of(r) for r in meta.itertuples()]})
    for t in TARGETS:
        df[t] = meta[t].to_numpy()
    return df[df["phase"].notna()].reset_index(drop=True)


def new_model():
    return GLIM(input_eeg_len=1280, hidden_eeg_len=96, input_text_len=96, tgt_text_len=64, input_dim=128,
                hidden_dim=256, embed_dim=1024, text_model_id=T5, prompt_nums=(3, 3, 31),
                prompt_dropout_probs=(0.0, 1.0, 1.0), evaluate_prompt_embed="src", n_in_blocks=6,
                n_out_blocks=6, in_temporal_modulate=True, out_is_causal=True, prompt_tuning_len=0,
                dropout=0, clip_loss_weight=0.5, commitment_loss_weight=0.0, commitment_loss_key="mse",
                use_y_mask=False, bsz_train=72, bsz_val=24, lr=1e-4, weight_decay=0,
                full_val_interval=10 ** 6, bs_retrieval=24)          # values from GLIM train.py


class GlimCSVLogger(CSVLogger):
    """CSV logger exposing the two wandb-only calls GLIM makes (define_metric, log_table) as no-ops."""

    @property
    def experiment(self):
        exp = super().experiment
        if not hasattr(exp, "define_metric"):
            exp.define_metric = lambda *a, **k: None
        return exp

    def log_table(self, *a, **k):
        pass


def train(df, noise, epochs, tag, every, limit=None, ckpt_path=None):
    L.seed_everything(42, workers=True)
    torch.set_float32_matmul_precision("medium")
    dm = OurDataModule(df, noise, bsz_train=72, bsz_val=24, num_workers=4)
    model = new_model()
    model.strict_loading = False      # GLIM's on_save_checkpoint drops the frozen T5 weights (reloaded in setup())
    ckdir = OUT / tag / "checkpoints"
    trainer = L.Trainer(accelerator="gpu", devices=[0], max_epochs=epochs, precision="bf16-mixed",
                        logger=GlimCSVLogger(str(OUT / tag), name="log"), use_distributed_sampler=False,
                        num_sanity_val_steps=0, enable_progress_bar=False, limit_val_batches=0.25,
                        limit_train_batches=limit or 1.0,
                        callbacks=[ModelCheckpoint(dirpath=str(ckdir), save_top_k=-1, every_n_epochs=every,
                                                   filename="{epoch}")])
    t0 = time.time()
    trainer.fit(model, datamodule=dm, ckpt_path=None if ckpt_path is None else str(ckpt_path))
    return model, time.time() - t0, ckdir


def load_ckpt(path):
    m = GLIM.load_from_checkpoint(str(path), map_location="cuda:0", strict=False)
    m.setup("test")
    return m.eval().cuda()


@torch.no_grad()
def text_embeddings(model, sent_text):
    texts = ["To English: " + sent_text[i] for i in range(len(sent_text))]
    out = []
    for b in range(0, len(texts), 64):
        ids, mask = model.tokenize(texts[b:b + 64], model.input_text_len - model.prompt_tuning_len)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h, _ = model.encode_text(ids, mask)
            e = model.aligner.embed_text(h, mask)
        out.append(torch.nn.functional.normalize(e.float(), dim=-1).cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def eeg_embeddings(model, recs, noise, source=None, generate=False):
    """recs: meta rows to score; source: rec -> rec whose EEG is fed (controls)."""
    lookup = recs.set_index("rec") if source is None else source[1]
    emb, gen = {}, {}
    rows = list(recs.itertuples())
    for b in range(0, len(rows), 32):
        chunk = rows[b:b + 32]
        src = [lookup.loc[source[0][r.rec]] if source else r for r in chunk]
        xs, ms = zip(*[materialise(s.eeg_index, s.eeg_len, noise) for s in src])
        x = torch.from_numpy(np.stack(xs)).cuda()
        m = torch.from_numpy(np.stack(ms)).cuda()
        prompts = [tuple("<NR>" for _ in chunk), tuple(r.glim_dataset for r in chunk), tuple(r.glim_subject for r in chunk)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pid = model.p_embedder.encode(prompts, device=model.device)
            pe = model.p_embedder(pid, model.eval_pembed)
            h, _ = model.eeg_encoder(x, m, pe)
            embs, vec = model.aligner.embed_eeg(h)
            if generate:
                ids = model.text_model.generate(encoder_outputs=BaseModelOutput(embs), num_beams=2,
                                                min_length=0, max_length=model.tgt_text_len)
        vec = torch.nn.functional.normalize(vec.float().reshape(len(chunk), -1), dim=-1).cpu().numpy()
        for r, v in zip(chunk, vec):
            emb[r.rec] = v
        if generate:
            for r, g in zip(chunk, model.tokenizer.batch_decode(ids, skip_special_tokens=True)):
                gen[r.rec] = g.strip()
    return emb, gen


def scores_for(emb, recs, T, pools):
    return {r.rec: T[pools[r.sid]] @ emb[r.rec] for r in recs.itertuples() if r.rec in emb}


def setup_common():
    meta = pd.read_pickle(ROOT / "data" / "glim" / "meta.pkl")
    reg = pd.read_csv(ROOT / "data" / "registry" / "sentences.csv")
    reg["sid"] = np.arange(len(reg))
    sent_text = {int(s): " ".join(json.loads(w)) for s, w in zip(reg["sid"], reg["words_json"])}
    return meta, reg, sent_text, make_pools(reg)


def stage_select(args):
    meta, reg, sent_text, pools = setup_common()
    dev = meta[meta["split"] == "dev"]
    df = glim_frame(dev, lambda r: "val" if r.fold == 4 else "train")
    tag = "select_smoke" if args.smoke else "select"
    model, secs, ckdir = train(df, False, 1 if args.smoke else args.epochs, tag, args.every,
                               limit=40 if args.smoke else None)
    print(f"training took {secs / 60:.1f} min", flush=True)
    val = dev[dev["fold"] == 4].reset_index(drop=True)
    if args.smoke:
        val = val.iloc[:200]
    hist = {}
    for ck in sorted(ckdir.glob("*.ckpt"), key=lambda p: int(p.stem.split("=")[1])):
        m = load_ckpt(ck)
        T = text_embeddings(m, sent_text)
        emb, _ = eeg_embeddings(m, val, False)
        sc = scores_for(emb, val, T, pools)
        hist[int(ck.stem.split("=")[1]) + 1] = {"centered": nra_of(sc, val, pools),
                                                "raw": nra_of(sc, val, pools, center=False)}
        print(ck.name, hist, flush=True)
        del m
        torch.cuda.empty_cache()
    best = max(hist, key=lambda e: hist[e]["centered"])
    res = {"history": hist, "best_epoch": best, "train_minutes": secs / 60, "epochs": args.epochs,
           "n_train_recordings": int((df["phase"] == "train").sum()), "n_val_recordings": int((df["phase"] == "val").sum())}
    (OUT / tag / "selection.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def package(recs, pools, scores, donor_sid=None, gen=None):
    out = []
    for r in recs.itertuples():
        if r.rec not in scores:
            continue
        pool = pools[r.sid]
        d = {"rec": r.rec, "subject": r.subject, "sid": int(r.sid), "pool": pool,
             "true_idx": int(np.flatnonzero(pool == r.sid)[0]), "score": scores[r.rec]}
        if donor_sid is not None:
            d["donor_sid"] = donor_sid.get(r.rec, -1)
        if gen is not None:
            d["generated"] = gen.get(r.rec)
        out.append(d)
    return out


def stage_final(args):
    target = OUT / ("final_smoke.pkl" if args.smoke else "glim_test.pkl")
    if target.exists() and not args.smoke:
        raise SystemExit("final stage already run; the test set is evaluated once")
    meta, reg, sent_text, pools = setup_common()
    dev = meta[meta["split"] == "dev"]
    if args.smoke:      # code-path check only: fold 4 stands in for the test set, test EEG never read
        epochs, limit = 1, 20
        df = glim_frame(dev, lambda r: "val" if r.fold == 4 else "train")
        test = dev[dev["fold"] == 4].iloc[:100].reset_index(drop=True)
    else:
        epochs, limit = json.loads((OUT / "select" / "selection.json").read_text())["best_epoch"], None
        df = glim_frame(dev, lambda r: "val" if r.fold == 4 else "train")
        df.loc[df["phase"] == "val", "phase"] = "train"          # retrain on ALL development data ...
        df = pd.concat([df, glim_frame(dev[dev["fold"] == 4], lambda r: "val")], ignore_index=True)  # ... val only for logging
        test = meta[meta["split"] == "test"].reset_index(drop=True)
    donor = donors_for(test.assign(stratum=test["stratum"], n_words=test["n_words"]))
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
    out = {}
    for cond_model, noise in (("real", False), ("noise", True)):
        tag = f"final_{cond_model}" + ("_smoke" if args.smoke else "")
        ckdir = OUT / tag / "checkpoints"
        saved = sorted(ckdir.glob("*.ckpt"), key=lambda p: int(p.stem.split("=")[1])) if ckdir.exists() else []
        if args.resume and saved and saved[-1].name == f"epoch={epochs - 1}.ckpt":
            secs = None                      # training already complete: same reload-then-score path as before
            print(f"[final] {cond_model}: resume - reusing completed checkpoint {saved[-1]}", flush=True)
        else:                                # checkpoints every 5 epochs so an interruption loses <=5 epochs
            resume_from = saved[-1] if (args.resume and saved) else None
            if resume_from is not None:
                print(f"[final] {cond_model}: resume - continuing training from {resume_from}", flush=True)
            _, secs, ckdir = train(df, noise, epochs, tag, min(5, epochs), limit=limit, ckpt_path=resume_from)
        ck = sorted(ckdir.glob("*.ckpt"), key=lambda p: int(p.stem.split("=")[1]))[-1]
        assert ck.name == f"epoch={epochs - 1}.ckpt", ck
        m = load_ckpt(ck)
        T = text_embeddings(m, sent_text)
        emb, gen = eeg_embeddings(m, test, noise, generate=True)
        out[cond_model] = package(test, pools, scores_for(emb, test, T, pools), donor_sid, gen)
        if cond_model == "real":
            for cname, mp in (("donor", donor), ("near", near)):
                sub = test[test["rec"].isin(mp)]
                e2, g2 = eeg_embeddings(m, sub, False, source=(mp, lookup), generate=(cname == "near"))
                out[cname] = package(sub, pools, scores_for(e2, sub, T, pools), donor_sid, g2 or None)
        del m
        torch.cuda.empty_cache()
        took = "reused saved checkpoint" if secs is None else f"{secs / 60:.1f} min"
        print(f"[final] {cond_model}: trained {epochs} epochs ({took})", flush=True)
    pickle.dump(out, target.open("wb"))
    recs = pd.DataFrame([{"rec": r["rec"], "sid": r["sid"]} for r in out["real"]])
    print("[final] GLIM: " + json.dumps({c: {"raw": nra_of({r["rec"]: r["score"] for r in v}, recs, pools, False),
                                             "centered": nra_of({r["rec"]: r["score"] for r in v}, recs, pools)}
                                         for c, v in out.items()}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["select", "final"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true", help="final stage: reuse/continue saved checkpoints")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"select": stage_select, "final": stage_final}[args.stage](args)


if __name__ == "__main__":
    main()
