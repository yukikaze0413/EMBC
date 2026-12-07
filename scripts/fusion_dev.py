"""Cross-fitted Bayesian fusion of evidence sources (conditional logit) on a dev CV run.

Weights are non-negative and fit on the other four folds; each fold is evaluated with
weights it did not influence. Reports top-1, normalized rank and bits for source sets, the
paired gain of adding word-specific EEG to gaze, and reader accumulation of the fused score.
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyze_dev import derive  # noqa: E402

SETS = {
    "gaze": ["gaze"],
    "eeg_c": ["frp_c", "band_c"],
    "gaze+eeg_c": ["gaze", "frp_c", "band_c"],
    "gaze+eeg_c+lm": ["gaze", "frp_c", "band_c", "lm"],
    "gaze+eeg_full": ["gaze", "frp", "band"],
}


def pad(results, srcs):
    K = max(len(r["pool"]) for r in results)
    S = np.zeros((len(results), K, len(srcs)))
    M = np.zeros((len(results), K), bool)
    for i, r in enumerate(results):
        n = len(r["pool"])
        S[i, :n] = np.stack([r["derived"][s] for s in srcs], 1)
        M[i, :n] = True
    # per-source scale normalisation (helps the optimiser; does not change rankings)
    sd = np.array([np.std(S[..., j][M]) for j in range(len(srcs))]) + 1e-12
    return S / sd, M, np.array([r["true_idx"] for r in results]), sd


def fit_weights(S, M, t):
    def f(w):
        z = np.where(M, S @ w, -np.inf)
        zmax = z.max(1, keepdims=True)
        p = np.exp(z - zmax) * M
        Z = p.sum(1, keepdims=True)
        p /= Z
        ll = (z[np.arange(len(t)), t] - zmax[:, 0] - np.log(Z[:, 0])).mean()
        g = (S[np.arange(len(t)), t] - (p[..., None] * S).sum(1)).mean(0)
        return -ll, -g
    res = minimize(f, np.full(S.shape[2], 0.5), jac=True, method="L-BFGS-B",
                   bounds=[(0, None)] * S.shape[2])
    return res.x


def evaluate(S, M, t, w):
    z = np.where(M, S @ w, -np.inf)
    zt = z[np.arange(len(t)), t]
    n = M.sum(1)
    better = (z > zt[:, None]).sum(1)
    ties = (z == zt[:, None]).sum(1) - 1
    rank = 1 + better + ties / 2
    zmax = z.max(1, keepdims=True)
    lse = zmax[:, 0] + np.log((np.exp(z - zmax) * M).sum(1))
    bits = (zt - lse + np.log(n)) / np.log(2)
    return pd.DataFrame({"top1": (rank == 1).astype(float), "nra": (n - rank) / (n - 1), "bits": bits})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    results = pickle.load((args.run / "results.pkl").open("rb"))
    results = [r for r in results if len(r["pool"]) > 1]
    eeg_keys = [k for k in results[0]["scores"] if k != "gaze"]
    for r in results:
        r["derived"] = derive(r, eeg_keys)
    folds = np.array([r["fold"] for r in results])
    sids = np.array([r["sid"] for r in results])
    out, per = {}, {}
    for name, srcs in SETS.items():
        S, M, t, sd = pad(results, srcs)
        frames, weights = [], []
        for f in np.unique(folds):
            w = fit_weights(S[folds != f], M[folds != f], t[folds != f])
            weights.append((w / sd).tolist())
            e = evaluate(S[folds == f], M[folds == f], t[folds == f], w)
            e["sid"] = sids[folds == f]
            frames.append(e)
        e = pd.concat(frames)
        per[name] = e.groupby("sid")[["top1", "nra", "bits"]].mean()
        out[name] = {"top1": e.top1.mean(), "nra": e.nra.mean(), "bits": e.bits.mean(),
                     "weights_raw_scale_by_fold": weights}
        print(f"{name:16s} top1={e.top1.mean():.4f} nra={e.nra.mean():.4f} bits={e.bits.mean():.4f} "
              f"w(fold0)={np.round(weights[0], 4).tolist()}")
    rng = np.random.default_rng(0)
    for a, b in (("gaze+eeg_c", "gaze"), ("gaze+eeg_c+lm", "gaze+eeg_c")):
        d = (per[a] - per[b]).dropna()
        idx = rng.integers(0, len(d), (2000, len(d)))
        res = {}
        for m in ("top1", "nra", "bits"):
            v = d[m].to_numpy()
            boots = v[idx].mean(1)
            res[m] = {"diff": v.mean(), "ci": np.quantile(boots, [.025, .975]).tolist(),
                      "p_le0": float((boots <= 0).mean())}
        out[f"{a} vs {b}"] = res
        print(f"{a} vs {b}: " + "; ".join(f"{m} {r['diff']:+.4f} [{r['ci'][0]:+.4f},{r['ci'][1]:+.4f}]"
                                          for m, r in res.items()))
    (args.run / "fusion.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
