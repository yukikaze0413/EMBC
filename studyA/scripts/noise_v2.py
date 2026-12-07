"""Pure-noise ablations / controls (Jo et al. 2024/2026) for final TRACE on the locked Study A test set.

Evaluates three strict pure-noise controls preserving the EXACT real fixation masks F of all 5,125 test recordings:
  1. zero_eeg      : Replace test EEG with all zeros (exact tie -> 0.5000).
  2. gauss_infer   : Replace test EEG with 20x i.i.d. standard Gaussian noise N(0, 1) fed to trained TRACE (seed 0).
  3. gauss_retrain : Replace ALL train & test EEG with pure i.i.d. Gaussian noise BEFORE training and run the
                     entire TRACE pipeline (PCA, ResMLP-3blk S1+S2, within-rec Ridge D_u, EB P_u, word-centred
                     scoring) from scratch on real fixation masks -> proves ZERO fixation-pattern or pipeline leak!

Also reports exact donor-EEG level from test_v2/per_recording.pkl for completeness.

Usage:
  python studyA/scripts/noise_v2.py -> studyA/runs/noise_v2/results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studyA/scripts"), str(ROOT / "scripts"), str(ROOT)]
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.decode import _seed  # noqa: E402
from e2t.features import text_feature_table  # noqa: E402
from opt_trace import build_text_inputs  # noqa: E402
from opt_ah4 import Fold4  # noqa: E402
from opt_ah5 import train_res  # noqa: E402
from dev_v2_cv import JOINT_LAMS, JOINT_SPEC, RES_KW, fit_ridge_eb_gpu  # noqa: E402
from test_eval import nra, wsc  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "noise_v2"
DEV = torch.device("cuda:0")
N_DRAWS = 20


def eval_on_Y(F: Fold4, Y_eval_override, H, nw, W0, D, P_u, meta, test_sids):
    """Score all test recordings with Y replaced by Y_eval_override [len(F.wo), d_eeg]."""
    d_phi = W0.shape[0]
    W_u = W0[None] + D
    A_all = np.zeros((len(F.wo), d_phi), np.float64)
    for u in range(F.n_subj):
        m = (~F.tr) & (F.subj == u)
        if m.any():
            A_all[m] = Y_eval_override[m].astype(np.float64) @ P_u[u] @ W_u[u].T

    rows = []
    for rec, mt in meta.iterrows():
        q = int(mt["sid"])
        pool = F.pools[q]
        if len(pool) < 2:
            continue
        TC = H[pool, : int(nw[q])]
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        s = wsc(TC, F.pos[ix], A_all[ix])
        val, top1 = nra(s, pool, q)
        val_u, _ = nra(s, pool, q, allowed=test_sids)
        rows.append({"rec": rec, "sid": q, "nra": val, "top1": top1, "nra@unseen": val_u})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    words = pd.read_pickle(S / "data/prepared/words.pkl")
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)

    test_sids = np.array(sorted(reg.loc[reg["split"] == "test", "sid"].astype(int)))
    reg2 = reg.copy()
    reg2.loc[reg2["split"] == "test", "fold"] = 99
    reg2["split"] = "dev"

    F_j = Fold4(99, "joint", JOINT_SPEC, 0.0, words, arrays, reg2, rec_pca=False)
    X, nw = build_text_inputs(reg, t, hid12, hid20, F_j.train_sids, rich=False)
    meta = F_j.meta

    # Train real TRACE single model (seed 0) to evaluate zero_eeg & gauss_infer
    H, W0, b0, inf_real = train_res(F_j, X, nw, win=3, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
    D, P_u, _ = fit_ridge_eb_gpu(F_j, H, W0, b0, F_j.tr, block_lams=JOINT_LAMS)

    # 1. Zero EEG at inference
    df_zero = eval_on_Y(F_j, np.zeros_like(F_j.Y), H, nw, W0, D, P_u, meta, test_sids)
    df_zero["method"] = "zero_eeg"

    # 2. 20x Gaussian N(0, 1) noise at inference (exact real fixation masks)
    rng = np.random.default_rng(2026)
    g_draws = []
    for k in range(N_DRAWS):
        Y_noise = rng.standard_normal(F_j.Y.shape, dtype=np.float32)
        g_draws.append(eval_on_Y(F_j, Y_noise, H, nw, W0, D, P_u, meta, test_sids))
    df_ginf = g_draws[0][["rec", "sid"]].copy()
    df_ginf["nra"] = np.mean([d["nra"].to_numpy() for d in g_draws], axis=0)
    df_ginf["top1"] = np.mean([d["top1"].to_numpy() for d in g_draws], axis=0)
    df_ginf["nra@unseen"] = np.mean([d["nra@unseen"].to_numpy() for d in g_draws], axis=0)
    df_ginf["method"] = "gauss_infer"

    # 3. Full retrain from scratch on pure Gaussian noise (train + test EEG BOTH pure N(0,1), real fixation masks!)
    F_j.Y = np.random.default_rng(12345).standard_normal(F_j.Y.shape, dtype=np.float32)
    Hn, W0n, b0n, inf_noise = train_res(F_j, X, nw, win=3, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
    Dn, P_un, _ = fit_ridge_eb_gpu(F_j, Hn, W0n, b0n, F_j.tr, block_lams=JOINT_LAMS)
    df_gretr = eval_on_Y(F_j, F_j.Y, Hn, nw, W0n, Dn, P_un, meta, test_sids)
    df_gretr["method"] = "gauss_retrain"

    # Also grab donor level directly from test_v2/per_recording.pkl
    df_tv2 = pd.read_pickle(S / "runs/test_v2/per_recording.pkl")
    df_v2 = df_tv2[df_tv2.method == "V2"].reset_index(drop=True)

    df_all = pd.concat([df_zero, df_ginf, df_gretr], ignore_index=True)
    sents = sorted(df_all["sid"].unique())
    reader = lambda r: r.split(":")[0].split("_")[0] + "_" + r.split(":")[0].split("_")[-1]
    cb = Crossed(sents, sorted(df_all["rec"].map(reader).unique()))
    piv = {m: g.reset_index(drop=True) for m, g in df_all.groupby("method")}

    res = {"minutes": round((time.time() - t0) / 60.0, 2), "n_draws_gauss_infer": N_DRAWS,
           "noise_retrain_info": inf_noise}
    for m in ("zero_eeg", "gauss_infer", "gauss_retrain"):
        res[f"level:{m}"] = cb.stat([(1, cb.matrix(piv[m], "nra"))])
        res[f"level:{m}@unseen"] = cb.stat([(1, cb.matrix(piv[m], "nra@unseen"))])
        res[f"top1:{m}"] = float(piv[m].groupby("sid")["top1"].mean().mean())
    res["level:donor:V2"] = cb.stat([(1, cb.matrix(df_v2, "donor"))])
    res["level:near:V2"] = cb.stat([(1, cb.matrix(df_v2, "near"))])
    res["level:perm:V2"] = cb.stat([(1, cb.matrix(df_v2, "perm"))])
    res["level:real:V2"] = cb.stat([(1, cb.matrix(df_v2, "real"))])

    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n==================== TRACE PURE-NOISE ABLATIONS ====================", flush=True)
    for k in ("level:real:V2", "level:near:V2", "level:perm:V2", "level:donor:V2",
              "level:zero_eeg", "level:gauss_infer", "level:gauss_retrain", "level:gauss_retrain@unseen"):
        v = res[k]
        print(f"  {k:28s}: {v['est']:.4f}  crossed 95% CI [{v['ci_crossed'][0]:.4f}, {v['ci_crossed'][1]:.4f}]", flush=True)
    print("  Top-1 (noise):", {m: round(res[f"top1:{m}"], 4) for m in ("zero_eeg", "gauss_infer", "gauss_retrain")}, flush=True)


if __name__ == "__main__":
    main()
