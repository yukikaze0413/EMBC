"""Study A development summary: cross-fitted FRP+band fusion (conditional logit, weights fit on the other four
folds, as scripts/fusion_dev.py), fused single-reader NRA, temporal-neighbour control, and the pre-registered
selection rule (PROTOCOL.md part 2).

  python studyA/scripts/dev_summary.py [--deep dev_deep]
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from fusion_dev import evaluate, fit_weights, pad  # noqa: E402

S = ROOT / "studyA"
SIGS = ("frp_c", "band_c")
GRID2 = [f"A_lm{lm}_{enc}_{obj}" for lm in (0, 12, 20) for enc in ("mlp", "ctx") for obj in ("reg", "con")]
GRID3 = [f"B_{enc}_lr{lr}_a{a}" for enc in ("mlp", "lin") for lr in ("1e-4", "3e-4", "1e-3") for a in (0, 1)]


def load_linear(name):
    """run_fold output -> word-centred scores (scores - bag_scores) and neighbour scores."""
    res = pickle.load((S / "runs" / name / "results.pkl").open("rb"))
    out = []
    for r in res:
        d = {"rec": r["rec"], "subject": r["subject"], "sid": r["sid"], "pool": r["pool"],
             "true_idx": r["true_idx"], "fold": r["fold"],
             "real": {f"{k}_c": r["scores"][k] - r["bag_scores"][k] for k in ("frp", "band")}}
        if "near_c_scores" in r:
            d["near"] = {f"{k}_c": r["near_c_scores"][k] for k in ("frp", "band")}
        out.append(d)
    return out


def load_deep(deep, cfg):
    by = {}
    for f in range(5):
        for sig in ("frp", "band"):
            p = S / "runs" / deep / cfg / f"fold{f}_{sig}.pkl"
            if not p.exists():
                return None
            for r in pickle.load(p.open("rb"))["results"]:
                d = by.setdefault(r["rec"], {k: r[k] for k in ("rec", "subject", "sid", "pool", "true_idx")}
                                  | {"fold": f, "real": {}, "near": {}})
                d["real"][f"{sig}_c"] = r["real"]
                if "near" in r:
                    d["near"][f"{sig}_c"] = r["near"]
    out = []
    for d in by.values():
        if len(d["near"]) < 2:
            d.pop("near")
        out.append(d)
    return out


def fused(results, key):
    """Cross-fitted fusion; weights always fit on real scores of the other folds."""
    res = [r for r in results if len(r["pool"]) > 1]
    for r in res:
        r["derived"] = r["real"]
    S_, M, t, sd = pad(res, list(SIGS))
    folds = np.array([r["fold"] for r in res])
    W = {f: fit_weights(S_[folds != f], M[folds != f], t[folds != f]) for f in np.unique(folds)}
    sub = [r for r in res if key in r]
    for r in sub:
        r["derived"] = r[key]
    S2, M2, t2, _ = pad(sub, list(SIGS))
    S2 = S2 * (pad(sub, list(SIGS))[3] / sd)                    # same per-source scale as the weight fit
    f2 = np.array([r["fold"] for r in sub])
    frames = []
    for f in np.unique(f2):
        e = evaluate(S2[f2 == f], M2[f2 == f], t2[f2 == f], W[f])
        e["rec"] = [r["rec"] for r in sub if r["fold"] == f]
        e["sid"] = [r["sid"] for r in sub if r["fold"] == f]
        frames.append(e)
    return pd.concat(frames).set_index("rec"), {int(f): (W[f] / sd).tolist() for f in W}


def single(results, key, sig):
    rows = []
    for r in results:
        if len(r["pool"]) < 2 or key not in r:
            continue
        s = r[key][sig]
        st = s[r["true_idx"]]
        rank = 1 + np.sum(s > st) + (np.sum(s == st) - 1) / 2
        rows.append((len(s) - rank) / (len(s) - 1))
    return float(np.mean(rows))


def sent_boot(v_by_sid, n=2000, seed=0):
    v = v_by_sid.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    return [float(x) for x in np.quantile(v[idx].mean(1), [0.025, 0.975])]


def summarize(results):
    real, w = fused(results, "real")
    near, _ = fused(results, "near")
    both = real.join(near, rsuffix="_near", how="inner")
    d = (both["nra"] - both["nra_near"]).groupby(both["sid"]).mean()
    return {"nra": float(real.nra.mean()), "nra_sentmean": float(real.groupby("sid").nra.mean().mean()),
            "nra_ci_sent": sent_boot(real.groupby("sid").nra.mean()), "top1": float(real.top1.mean()),
            "near_nra": float(both.nra_near.mean()), "real_minus_near": float(d.mean()),
            "real_minus_near_ci": sent_boot(d), "n_rec": int(len(real)), "n_rec_near": int(len(both)),
            "frp_c": single(results, "real", "frp_c"), "band_c": single(results, "real", "band_c"),
            "weights_by_fold": w}, real


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", default="dev_deep")
    ap.add_argument("--part", type=int, default=2, choices=[2, 3])
    args = ap.parse_args()
    GRID = GRID2 if args.part == 2 else GRID3
    out, per = {}, {}
    for name in ("dev_L0", "dev_L1"):
        if (S / "runs" / name / "results.pkl").exists():
            out[name[4:]], per[name[4:]] = summarize(load_linear(name))
    for cfg in (["L0chk"] if args.part == 2 else []) + GRID:
        res = load_deep(args.deep, cfg)
        if res is not None:
            out[cfg], per[cfg] = summarize(res)
    for k, v in out.items():
        print(f"{k:16s} NRA {v['nra']:.4f} (sent {v['nra_sentmean']:.4f} [{v['nra_ci_sent'][0]:.3f},"
              f"{v['nra_ci_sent'][1]:.3f}]) top1 {v['top1']:.3f} | frp {v['frp_c']:.4f} band {v['band_c']:.4f}"
              f" | real-near {v['real_minus_near']:+.4f} [{v['real_minus_near_ci'][0]:+.3f},"
              f"{v['real_minus_near_ci'][1]:+.3f}]")
    done = [c for c in GRID if c in out]
    if len(done) == len(GRID):
        # pre-registered rule: highest fused NRA; within 0.002 of the best, prefer the simpler config
        if args.part == 2:
            simple = lambda c: (c.split("_")[2] != "mlp", c.split("_")[3] != "reg", c.split("_")[1] != "lm0")
        else:                                                    # part 3: lin before mlp, then alpha 0 before 1
            simple = lambda c: (c.split("_")[1] != "lin", c.split("_")[3] != "a0")
        best = max(out[c]["nra"] for c in GRID)
        near_best = [c for c in GRID if best - out[c]["nra"] < 0.002]
        sel = min(near_best, key=lambda c: (simple(c), -out[c]["nra"]))
        out["selection"] = {"best_nra": best, "within_0.002": near_best, "selected": sel}
        if args.part == 3:                                       # A2: best configuration of the other encoder
            other = [c for c in GRID if c.split("_")[1] != sel.split("_")[1]]
            out["selection"]["A2"] = max(other, key=lambda c: out[c]["nra"])
        print("selection:", out["selection"])
    refs = ("L0", "L1") + ((out["selection"]["selected"],) if "selection" in out else ())
    for ref in refs:
        for c in done:
            if c == ref:
                continue
            if ref in per:
                d = (per[c].nra - per[ref].nra.reindex(per[c].index)).dropna()
                dm = d.groupby(per[c].loc[d.index, "sid"]).mean()
                out.setdefault("paired", {})[f"{c} - {ref}"] = {"diff": float(d.mean()), "ci": sent_boot(dm)}
    (S / "runs" / args.deep).mkdir(parents=True, exist_ok=True)
    (S / "runs" / args.deep / "dev_summary.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
