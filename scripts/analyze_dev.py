"""Analyse a dev CV run: source table, controls, reader accumulation, calibrated bits."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2t.metrics import accumulate, bootstrap_ci, sentence_mean, table  # noqa: E402


def derive(res: dict, eeg_keys) -> dict:
    d = {"lm": res["lm"]}
    if "gaze" in res["scores"]:
        d["gaze"] = res["scores"]["gaze"]
    for k in eeg_keys:
        d[k] = res["scores"][k]
        d[f"{k}_bag"] = res["bag_scores"][k]
        d[f"{k}_c"] = res["scores"][k] - res["bag_scores"][k]          # word-specific part
        if "nbag_scores" in res:
            d[f"{k}_nbag"] = res["nbag_scores"][k]
    return d


def add_fused(results):
    """eeg_* = cross-fitted conditional-logit fusion of FRP and band evidence. The weights are
    fit on the word-specific (centered) scores of the other folds and applied unchanged to the
    raw, bag, nbag and centered variants so the decomposition stays additive."""
    from fusion_dev import fit_weights, pad
    folds = sorted({r["fold"] for r in results})
    for f in folds:
        tr = [r for r in results if r["fold"] != f]
        S, M, t, sd = pad(tr, ["frp_c", "band_c"])
        w = fit_weights(S, M, t) / sd
        for r in results:
            if r["fold"] != f:
                continue
            d = r["derived"]
            for suf in ("", "_bag", "_c", "_nbag"):
                if f"frp{suf}" in d and f"band{suf}" in d:
                    d[f"eeg{suf}"] = w[0] * d[f"frp{suf}"] + w[1] * d[f"band{suf}"]


def fit_tau(results, src, key="derived"):
    S = [r[key][src] for r in results]
    T = [r["true_idx"] for r in results]
    def nll(log_tau):
        tau = np.exp(log_tau)
        return -np.mean([tau * s[t] - logsumexp(tau * s) for s, t in zip(S, T)])
    opt = minimize_scalar(nll, bounds=(-12, 4), method="bounded", options={"xatol": 1e-2})
    return float(np.exp(opt.x))


def crossfit_bits(results, src, key="derived"):
    """Fit the temperature on the other folds; return mean bits gained per recording."""
    folds = sorted({r["fold"] for r in results})
    bits = []
    for f in folds:
        tr = [r for r in results if r["fold"] != f]
        te = [r for r in results if r["fold"] == f]
        tau = fit_tau(tr, src, key)
        for r in te:
            s = tau * r[key][src]
            lp = s[r["true_idx"]] - logsumexp(s)
            bits.append({"sid": r["sid"], "bits": (lp + np.log(len(s))) / np.log(2)})
    b = pd.DataFrame(bits).groupby("sid")["bits"].mean()
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 12])
    args = ap.parse_args()
    results = pickle.load((args.run / "results.pkl").open("rb"))
    results = [r for r in results if len(r["pool"]) > 1]          # singleton pools carry no test
    eeg_keys = [k for k in results[0]["scores"] if k != "gaze"]
    for r in results:
        r["derived"] = derive(r, eeg_keys)
    if {"frp", "band"} <= set(eeg_keys):
        add_fused(results)
    names = list(results[0]["derived"].keys())
    out = {}

    # 1. single-reader table on the full pool
    df = table(results, {n: {n: 1.0} for n in names}, key="derived")
    mat = sentence_mean(df)
    rows = []
    for n in names:
        mean, ci, ns = bootstrap_ci(mat, [n])
        rows.append({"source": n, "nra": mean[0], "lo": ci[0][0], "hi": ci[0][1], "n_sent": ns,
                     "top1": df[df.source == n].top1.mean(), "mrr": df[df.source == n].mrr.mean()})
    t1 = pd.DataFrame(rows)
    print("== single reader, full length-matched pool (chance nra = 0.5)")
    print(t1.round(4).to_string(index=False))
    out["single_reader"] = t1.to_dict("records")

    # 2. paired contrasts
    print("\n== paired contrasts (sentence-cluster bootstrap)")
    contrasts = []
    for k in eeg_keys + (["eeg"] if "eeg" in names else []):
        for a, b in ((k, f"{k}_bag"), (f"{k}_bag", f"{k}_nbag"), (f"{k}_c", None)):
            if b is None:
                mean, ci, ns = bootstrap_ci(mat, [a])
                d, ci, p = mean[0] - 0.5, [ci[0][0] - 0.5, ci[0][1] - 0.5], None
            else:
                if b not in mat:
                    continue
                d, ci, ns, p = bootstrap_ci(mat, [a, b], diff=(a, b))
            contrasts.append({"contrast": f"{a} - {b or 'chance'}", "diff": d, "lo": ci[0], "hi": ci[1], "p_boot": p})
    tc = pd.DataFrame(contrasts)
    print(tc.round(4).to_string(index=False))
    out["contrasts"] = tc.to_dict("records")

    # 3. per-subject word-specific evidence
    subj = df[df.source.str.endswith("_c")].groupby(["source", "subject"])["nra"].mean().unstack(0)
    print("\n== per-subject word-specific (centered) nra; subjects > 0.5:",
          {c: int((subj[c] > 0.5).sum()) for c in subj}, "of", len(subj))
    out["per_subject_centered"] = subj.round(4).to_dict()

    # 4. accumulation across readers
    print("\n== reader accumulation (nra / top1)")
    acc_rows = []
    acc_keys = eeg_keys + (["eeg"] if "eeg" in names else [])
    for n in [g for g in ["gaze"] if g in names] + [x for k in acc_keys for x in (k, f"{k}_bag", f"{k}_c")]:
        acc = accumulate(results, {n: 1.0}, ks=args.ks, key="derived")
        g = acc.groupby(["k", "sid"])[["nra", "top1"]].mean().groupby("k")
        for k, grp in g:
            vals = grp["nra"].dropna().to_numpy()
            boots = np.random.default_rng(0).choice(vals, (2000, len(vals))).mean(1)
            acc_rows.append({"source": n, "k": k, "nra": vals.mean(), "lo": np.quantile(boots, .025),
                             "hi": np.quantile(boots, .975), "top1": grp["top1"].mean(), "n_sent": len(vals)})
    ta = pd.DataFrame(acc_rows)
    print(ta.pivot(index="source", columns="k", values="nra").round(4).to_string())
    print(ta[ta.source.str.endswith("_c")].round(4).to_string(index=False))
    out["accumulation"] = ta.to_dict("records")

    # 5. cross-fitted calibrated information (bits per recording, sentence-averaged)
    print("\n== cross-fitted information gain (bits/recording)")
    bit_rows = []
    for n in [g for g in ["gaze"] if g in names] + ["lm"] + [x for k in acc_keys for x in (k, f"{k}_c")]:
        b = crossfit_bits(results, n)
        boots = np.random.default_rng(0).choice(b.to_numpy(), (2000, len(b))).mean(1)
        bit_rows.append({"source": n, "bits": b.mean(), "lo": np.quantile(boots, .025), "hi": np.quantile(boots, .975)})
    tb = pd.DataFrame(bit_rows)
    print(tb.round(4).to_string(index=False))
    out["bits"] = tb.to_dict("records")
    (args.run / "analysis.json").write_text(json.dumps(out, indent=2, default=float))


if __name__ == "__main__":
    main()
