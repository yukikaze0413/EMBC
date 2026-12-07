"""POSTHOC_PROTOCOL addendum 8: crossed sentence x reader bootstrap for the paper's CIs, and (8.2) the
similarity of official EEG-To-Text candidate scores with real vs temporal-neighbour EEG. Uses stored
per-recording results only (no model is refit).

Each replicate draws multinomial weights for sentences and, independently, for readers; a recording's weight
is the product. Statistic: per-sentence reader-weighted mean of the recordings, then the sentence-weighted
mean (identical to the unweighted per-sentence-mean average when all weights are 1). Paired contrasts use
the same weights for both terms. 4,000 replicates, seed 0. Sentence-only CIs are recomputed with the same
code (reader weights fixed at 1) for comparison.

  python scripts/crossed_bootstrap.py   -> runs/addendum8/crossed_bootstrap.json
"""
from __future__ import annotations

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("runs/addendum8")
B = 4000


def reader_of(rec: str) -> str:
    f = rec.split(":")[0]
    return f.split("_")[0] + "_" + f.split("_")[-1]


class Crossed:
    def __init__(self, sents, readers, seed=0):
        self.s_idx = {s: i for i, s in enumerate(sents)}
        self.r_idx = {r: i for i, r in enumerate(readers)}
        rng = np.random.default_rng(seed)
        S, R = len(sents), len(readers)
        self.Ws = rng.multinomial(S, np.full(S, 1 / S), size=B).astype(float)     # [B, S]
        self.Wr = rng.multinomial(R, np.full(R, 1 / R), size=B).astype(float)     # [B, R]

    def matrix(self, df: pd.DataFrame, col: str):
        """(sum, count) per sentence x reader, so that unit weights reproduce the plain per-sentence mean over
        recordings exactly (29 sentence-reader pairs have two recordings)."""
        Ssum = np.zeros((len(self.s_idx), len(self.r_idx)))
        Scnt = np.zeros_like(Ssum)
        g = df.dropna(subset=[col]).assign(r=lambda d: d["rec"].map(reader_of)).groupby(["sid", "r"])[col]
        for (s, r), v in g.sum().items():
            if s in self.s_idx:
                Ssum[self.s_idx[s], self.r_idx[r]] = v
        for (s, r), v in g.count().items():
            if s in self.s_idx:
                Scnt[self.s_idx[s], self.r_idx[r]] = v
        return (Ssum, Scnt)

    @staticmethod
    def _sent_means(X, Wr):
        Ssum, Scnt = X
        num, den = Ssum @ Wr.T, Scnt @ Wr.T                                              # [S, b]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(den > 0, num / den, np.nan)

    def _combine(self, terms, Ws, Wr):
        """terms: list of (sign, X). Per-sentence sum of signed reader-weighted means, then sentence-weighted mean."""
        parts = [sign * self._sent_means(X, Wr) for sign, X in terms]
        d = np.sum(parts, axis=0)                                                       # NaN if any term missing
        valid = np.isfinite(d)
        w = Ws.T * valid
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.nansum(np.where(valid, d, 0) * Ws.T, 0) / w.sum(0)

    def stat(self, terms, sentences=None):
        keep = np.ones(len(self.s_idx), bool) if sentences is None else np.isin(list(self.s_idx), list(sentences))
        terms = [(sg, (X[0] * keep[:, None], X[1] * keep[:, None])) for sg, X in terms]
        point = float(self._combine(terms, np.ones((1, len(self.s_idx))), np.ones((1, len(self.r_idx))))[0])
        crossed = self._combine(terms, self.Ws, self.Wr)
        sent_only = self._combine(terms, self.Ws, np.ones_like(self.Wr))
        q = lambda v: np.quantile(v[np.isfinite(v)], [.025, .975]).tolist()
        return {"est": point, "ci_crossed": q(crossed), "ci_sentence": q(sent_only),
                "p_le0_crossed": float((crossed <= 0).mean()), "p_le_half_crossed": float((crossed <= 0.5).mean()),
                "width_ratio": float(np.diff(q(crossed))[0] / np.diff(q(sent_only))[0])}


def main():
    warnings.simplefilter("ignore")
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv("data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    stratum = dict(zip(reg["sid"], reg["stratum"]))
    per = pickle.load(open("runs/compare_test_e2t/per_recording.pkl", "rb"))
    mask = pd.read_pickle("runs/addendum5/mask_control_rows.pkl")
    dur = pd.read_pickle("runs/addendum7/duration_control_rows.pkl")
    recs = pd.concat([mask[["rec", "sid"]], per["TRACE:real"][["rec", "sid"]]])
    sents = sorted(recs["sid"].unique())
    readers = sorted(recs["rec"].map(reader_of).unique())
    cb = Crossed(sents, readers)
    by_st = {st: [s for s in sents if stratum[s] == st] for st in ("SR", "NR")}
    res = {"n_readers": len(readers), "n_sentences": len(sents), "readers": readers}

    # A. confirmatory endpoint (full test set)
    res["confirmatory"] = cb.stat([(1, cb.matrix(mask, "real"))])

    # B/C. Table I and paired contrasts (three-way common recordings)
    X = {k: cb.matrix(v, "nra") for k, v in per.items() if isinstance(v, pd.DataFrame) and "nra" in v}
    for m in ("TRACE", "GLIM", "E2T"):
        for pk in ("", "@unseen"):
            for st, ss in (("all", None), ("SR", by_st["SR"]), ("NR", by_st["NR"])):
                res[f"{m}:real-near{pk}:{st}"] = cb.stat([(1, X[f"{m}:real{pk}"]), (-1, X[f"{m}:near{pk}"])], ss)
        res[f"{m}:real"] = cb.stat([(1, X[f"{m}:real"])])
    for m in ("GLIM", "E2T"):
        for pk in ("", "@unseen"):
            for st, ss in (("all", None), ("SR", by_st["SR"]), ("NR", by_st["NR"])):
                res[f"TRACE-{m}{pk}:{st}"] = cb.stat([(1, X[f"TRACE:real{pk}"]), (-1, X[f"TRACE:near{pk}"]),
                                                       (-1, X[f"{m}:real{pk}"]), (1, X[f"{m}:near{pk}"])], ss)

    # D. Table II rows and contrasts cited in the text (full test set)
    MX = {c: cb.matrix(mask, c) for c in ("real", "perm", "donor:ctrl_b", "near:ctrl_b", "donor:ctrl_orig",
                                          "near:ctrl_orig", "donor:real_a", "donor:ctrl_a", "near:real_a", "near:ctrl_a")}
    DX = {c: cb.matrix(dur, c) for c in ("eeg_c:band", "eeg_c:both", "near:both", "band_c:res")}
    for st, ss in (("all", None), ("SR", by_st["SR"]), ("NR", by_st["NR"])):
        for c, Xc in list(MX.items()) + list(DX.items()):
            res[f"level:{c}:{st}"] = cb.stat([(1, Xc)], ss)
        res[f"mask:donor_a:{st}"] = cb.stat([(1, MX["donor:real_a"]), (-1, MX["donor:ctrl_a"])], ss)
        res[f"mask:near_a:{st}"] = cb.stat([(1, MX["near:real_a"]), (-1, MX["near:ctrl_a"])], ss)
        res[f"dur:both:real-near:{st}"] = cb.stat([(1, DX["eeg_c:both"]), (-1, DX["near:both"])], ss)

    # 8.2 score similarity, real vs temporal-neighbour EEG (raw candidate scores)
    sim = {}
    for m, path in (("E2T", "runs/e2t/e2t_test.pkl"), ("GLIM", "runs/glim/glim_test.pkl")):
        o = pickle.load(open(path, "rb"))
        real = {r["rec"]: np.asarray(r["score"], float) for r in o["real"]}
        near = {r["rec"]: np.asarray(r["score"], float) for r in o["near"]}
        ks = [k for k in real if k in near and len(real[k]) > 2]
        cors = [np.corrcoef(real[k], near[k])[0, 1] for k in ks]
        rel = [np.abs(real[k] - near[k]).mean() / (real[k].std() + 1e-12) for k in ks]
        sim[m] = {"median_within_pool_corr": float(np.median(cors)), "q05_corr": float(np.quantile(cors, .05)),
                  "mean_abs_diff_over_candidate_sd": float(np.mean(rel)), "n": len(ks)}
    res["score_similarity_real_vs_neighbour"] = sim

    (OUT / "crossed_bootstrap.json").write_text(json.dumps(res, indent=1))
    changed = []
    for k, v in res.items():
        if isinstance(v, dict) and "ci_crossed" in v:
            zero = 0.5 if (k.startswith("level:") or k in ("confirmatory",) or k.endswith(":real")) else 0.0
            a, b = v["ci_sentence"][0] > zero, v["ci_crossed"][0] > zero
            flag = "  <-- CHANGED" if a != b else ""
            if a != b:
                changed.append(k)
            print(f"{k:34s} {v['est']:+.4f} sent[{v['ci_sentence'][0]:+.4f},{v['ci_sentence'][1]:+.4f}] "
                  f"crossed[{v['ci_crossed'][0]:+.4f},{v['ci_crossed'][1]:+.4f}] x{v['width_ratio']:.2f}{flag}")
    print("score similarity:", json.dumps(sim))
    print("conclusions changed:", changed)
    res["conclusions_changed"] = changed
    (OUT / "crossed_bootstrap.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
