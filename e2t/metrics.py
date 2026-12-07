"""Rank metrics, evidence fusion, reader accumulation and sentence-cluster bootstrap."""

from __future__ import annotations

import numpy as np
import pandas as pd


def rank_of_true(scores: np.ndarray, true_idx: int) -> float:
    """1-based rank of the true candidate, ties counted as the average rank."""
    s = scores[true_idx]
    better = np.sum(scores > s)
    ties = np.sum(scores == s) - 1
    return 1.0 + better + ties / 2.0


def rank_metrics(scores: np.ndarray, true_idx: int) -> dict:
    n = len(scores)
    r = rank_of_true(scores, true_idx)
    return {"nra": (n - r) / (n - 1) if n > 1 else np.nan, "top1": float(r == 1.0),
            "mrr": 1.0 / r, "pool": n}


def combine(res: dict, weights: dict, key: str = "scores") -> np.ndarray:
    out = np.zeros(len(res["pool"]))
    for src, wgt in weights.items():
        if wgt == 0:
            continue
        out = out + wgt * (res["lm"] if src == "lm" else res[key][src])
    return out


def table(results: list, sources: dict, key: str = "scores", exclude_donor: bool = False) -> pd.DataFrame:
    """Per-recording metrics for each named source combination.

    With `exclude_donor`, the donor's own sentence is removed from the pool (required for
    the paired real-vs-donor comparison, and applied identically to both conditions).
    """
    rows = []
    for res in results:
        if key not in res or (exclude_donor and res.get("donor_sid", -1) < 0):
            continue
        keep = np.ones(len(res["pool"]), bool)
        if exclude_donor:
            keep = res["pool"] != res["donor_sid"]
        t = int(np.flatnonzero(np.flatnonzero(keep) == res["true_idx"])[0])
        for name, weights in sources.items():
            m = rank_metrics(combine(res, weights, key)[keep], t)
            rows.append({"rec": res["rec"], "subject": res["subject"], "sid": res["sid"],
                         "source": name, **m})
    return pd.DataFrame(rows)


def sentence_mean(df: pd.DataFrame, metric: str = "nra") -> pd.DataFrame:
    """Average recordings within sentence, then return [sid x source] matrix."""
    return df.groupby(["sid", "source"])[metric].mean().unstack("source")


def bootstrap_ci(mat: pd.DataFrame, cols, n_boot: int = 2000, seed: int = 0, diff=None):
    """Sentence-cluster bootstrap of column means (or of a column difference)."""
    rng = np.random.default_rng(seed)
    X = mat[list(cols)].dropna().to_numpy()
    n = len(X)
    idx = rng.integers(0, n, size=(n_boot, n))
    if diff is not None:
        a, b = [list(cols).index(c) for c in diff]
        v = X[:, a] - X[:, b]
        boots = v[idx].mean(1)
        return float(v.mean()), np.quantile(boots, [0.025, 0.975]).tolist(), n, float((boots <= 0).mean())
    boots = X[idx].mean(1)
    return X.mean(0).tolist(), np.quantile(boots, [0.025, 0.975], axis=0).T.tolist(), n


def accumulate(results: list, weights: dict, ks=(1, 2, 4, 8), n_draws: int = 20, seed: int = 0,
               key: str = "scores") -> pd.DataFrame:
    """Sum the log-likelihood scores of k readers of the same sentence (same pool required)."""
    rng = np.random.default_rng(seed)
    by_sid = {}
    for res in results:
        if key in res:
            by_sid.setdefault(res["sid"], []).append(res)
    rows = []
    for sid, rs in by_sid.items():
        # readers must be scored against an identical pool; regroup on the full pool
        pools = {}
        for r in rs:
            pools.setdefault(tuple(r["pool"]), []).append(r)
        for pool, group in pools.items():
            for k in ks:
                if k > len(group):
                    continue
                for d in range(n_draws if k < len(group) else 1):
                    pick = rng.choice(len(group), size=k, replace=False)
                    tot = sum(combine(group[i], weights, key) for i in pick)
                    m = rank_metrics(tot, group[0]["true_idx"])
                    rows.append({"sid": sid, "k": k, "draw": d, **m})
    return pd.DataFrame(rows)
