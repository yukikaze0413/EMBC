"""full ZuCo 1.0+2.0 (PROTOCOL.md part 4): official GLIM trained on the full ZuCo 1.0+2.0 split, scored on the full ZuCo 1.0+2.0 test set.

Reuses the EMBC3 GLIM driver (scripts/glim_run.py: model, hyper-parameters, data module, training loop,
retrieval scoring) with the full ZuCo 1.0+2.0 data. Differences: task prompts follow GLIM's own convention (<TSR> for
task3, <NR> otherwise) in training and testing; 60 epochs (best EMBC3 dev epoch, extension.json); no noise
model; recordings without GLIM targets are not used for training. The test set is scored once: real EEG,
temporal-neighbour EEG, same-subject same-length donor EEG, and (descriptive) real/neighbour EEG with the
task prompt forced to <NR>. Run with external/venv_glim/bin/python.

  glim_zuco.py [--smoke] [--resume]   -> experiments/runs/glim/glim_test.pkl
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import glim_run as G  # noqa: E402
from e2t.baselines import center_loo, donors_for, nra_of  # noqa: E402
from e2t.decode import make_pools  # noqa: E402

S = ROOT / "experiments"
G.OUT = S / "runs" / "glim"
G.EEG = np.load(S / "data" / "glim" / "eeg.npy", mmap_mode="r")      # read by G.materialise (and workers)
EPOCHS = 60


def setup():
    meta = pd.read_pickle(S / "data" / "glim" / "meta.pkl")
    reg = pd.read_csv(S / "data" / "registry" / "sentences.csv")
    reg["sid"] = np.arange(len(reg))
    sent_text = {int(s): " ".join(json.loads(w)) for s, w in zip(reg["sid"], reg["words_json"])}
    return meta, reg, sent_text, make_pools(reg)


@torch.no_grad()
def eeg_embeddings(model, recs, source=None, force_nr=False):
    """As glim_run.eeg_embeddings (no generation), with GLIM's task prompt of the scored recording."""
    lookup = recs.set_index("rec") if source is None else source[1]
    emb = {}
    rows = list(recs.itertuples())
    for b in range(0, len(rows), 32):
        chunk = rows[b:b + 32]
        src = [lookup.loc[source[0][r.rec]] if source else r for r in chunk]
        xs, ms = zip(*[G.materialise(s.eeg_index, s.eeg_len, False) for s in src])
        x = torch.from_numpy(np.stack(xs)).cuda()
        m = torch.from_numpy(np.stack(ms)).cuda()
        task = tuple("<NR>" if (force_nr or r.glim_task != "task3") else "<TSR>" for r in chunk)
        prompts = [task, tuple(r.glim_dataset for r in chunk), tuple(r.glim_subject for r in chunk)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pid = model.p_embedder.encode(prompts, device=model.device)
            pe = model.p_embedder(pid, model.eval_pembed)
            h, _ = model.eeg_encoder(x, m, pe)
            _, vec = model.aligner.embed_eeg(h)
        vec = torch.nn.functional.normalize(vec.float().reshape(len(chunk), -1), dim=-1).cpu().numpy()
        for r, v in zip(chunk, vec):
            emb[r.rec] = v
    return emb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="code-path check: 1 epoch, 20 batches, dev fold 4")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    G.OUT.mkdir(parents=True, exist_ok=True)
    target = G.OUT / ("final_smoke.pkl" if args.smoke else "glim_test.pkl")
    if target.exists() and not args.smoke:
        raise SystemExit("already run; the test set is scored once")
    meta, reg, sent_text, pools = setup()
    dev = meta[meta["split"] == "dev"]
    train_dev = dev[dev["label_matched"]]
    if args.smoke:
        epochs, limit = 1, 20
        df = G.glim_frame(train_dev, lambda r: "val" if r.fold == 4 else "train")
        test = dev[dev["fold"] == 4].iloc[:300].reset_index(drop=True)
    else:
        epochs, limit = EPOCHS, None
        df = G.glim_frame(train_dev, lambda r: "train")                                   # all development data
        df = pd.concat([df, G.glim_frame(train_dev[train_dev["fold"] == 4], lambda r: "val")],  # logging only
                       ignore_index=True)
        test = meta[meta["split"] == "test"].reset_index(drop=True)
    print(f"train recordings {int((df.phase == 'train').sum())}; test recordings {len(test)}", flush=True)
    tag = "final_real" + ("_smoke" if args.smoke else "")
    ckdir = G.OUT / tag / "checkpoints"
    saved = sorted(ckdir.glob("*.ckpt"), key=lambda p: int(p.stem.split("=")[1])) if ckdir.exists() else []
    secs = None
    if not (args.resume and saved and saved[-1].name == f"epoch={epochs - 1}.ckpt"):
        resume_from = saved[-1] if (args.resume and saved) else None
        print(f"training {epochs} epochs" + (f", resuming from {resume_from}" if resume_from else ""), flush=True)
        _, secs, ckdir = G.train(df, False, epochs, tag, 1, limit=limit, ckpt_path=resume_from)   # checkpoint every epoch
    ck = sorted(ckdir.glob("*.ckpt"), key=lambda p: int(p.stem.split("=")[1]))[-1]
    assert ck.name == f"epoch={epochs - 1}.ckpt", ck
    t0 = time.time()
    m = G.load_ckpt(ck)
    T = G.text_embeddings(m, sent_text)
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
    out = {"donor_sid": donor_sid, "near_rec": near, "checkpoint": str(ck),
           "train_minutes": None if secs is None else secs / 60}
    for cname, mp, force in (("real", None, False), ("near", near, False), ("donor", donor, False),
                             ("real_nr", None, True), ("near_nr", near, True)):
        sub = test if mp is None else test[test["rec"].isin(mp)]
        emb = eeg_embeddings(m, sub, None if mp is None else (mp, lookup), force_nr=force)
        out[cname] = G.scores_for(emb, sub, T, pools)
    out["test_recs"] = test[["rec", "sid", "subject", "stratum", "n_words", "file", "sent_idx", "glim_task"]]
    with target.open("wb") as fh:
        pickle.dump(out, fh)
    recs = test[["rec", "sid"]]
    print("[GLIM] " + json.dumps({c: {"raw": round(nra_of(out[c], recs, pools, center=False), 4),
                                       "v3": round(nra_of(center_loo(out[c], recs, pools), recs, pools,
                                                          center=False), 4)}
                                   for c in ("real", "near", "donor", "real_nr", "near_nr")}), flush=True)
    print(f"scoring took {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
