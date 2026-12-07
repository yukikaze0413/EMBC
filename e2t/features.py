"""Recording-level word tables, observed oculomotor nuisance, and candidate text features."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .corpus import load_corpus

MS_PER_SAMPLE = 2.0          # ZuCo durations are stored in 500 Hz samples
GAZE_Y = ("log_ffd", "log_gd", "log_trt", "log_nfix")
NUISANCE = ("log_ffd", "log_gd", "log_trt", "log_nfix", "log_dur1",
            "dx_in", "dy_in", "dx_out", "dy_out", "reg_in", "reg_out",
            "log_dur_prev", "log_dur_next", "has_prev", "has_next", "order_rel", "x_rel", "y_rel")


@dataclass
class Corpus:
    words: pd.DataFrame          # one row per recording-word (canonical recordings only)
    registry: pd.DataFrame       # one row per canonical sentence
    frp: np.ndarray              # [rows, 105, 30] float16, indexed by words.row
    band_trt: np.ndarray         # [rows, 840]
    band_ffd: np.ndarray


def _first_fixation_nuisance(words: pd.DataFrame, fix: pd.DataFrame) -> pd.DataFrame:
    """Per word row: oculomotor covariates of its chronologically first fixation."""
    rec = words.set_index("row")[["file", "sent_idx"]]
    fix = fix.join(rec, on="word")
    fix = fix[np.isfinite(fix["t0"])].sort_values(["file", "sent_idx", "t0"])
    g = fix.groupby(["file", "sent_idx"], sort=False)
    fix["rank"] = g.cumcount()
    fix["n_in_sent"] = g["t0"].transform("size")
    for col in ("x", "y", "dur"):
        fix[f"{col}_prev"] = g[col].shift(1)
        fix[f"{col}_next"] = g[col].shift(-1)
    # sentence-relative position of the gaze (line layout) - normalised within sentence
    fix["x_rel"] = fix["x"] - g["x"].transform("min")
    fix["y_rel"] = fix["y"] - g["y"].transform("min")
    first = fix.sort_values("t0").groupby("word", sort=False).head(1).set_index("word")
    out = pd.DataFrame(index=first.index)
    out["log_dur1"] = np.log(np.clip(first["dur"], 20, None))
    out["dx_in"] = (first["x"] - first["x_prev"]).fillna(0.0)
    out["dy_in"] = (first["y"] - first["y_prev"]).fillna(0.0)
    out["dx_out"] = (first["x_next"] - first["x"]).fillna(0.0)
    out["dy_out"] = (first["y_next"] - first["y"]).fillna(0.0)
    out["reg_in"] = (out["dx_in"] < 0).astype(float)
    out["reg_out"] = (out["dx_out"] < 0).astype(float)
    out["has_prev"] = first["x_prev"].notna().astype(float)
    out["has_next"] = first["x_next"].notna().astype(float)
    out["log_dur_prev"] = np.log(np.clip(first["dur_prev"].fillna(200.0), 20, None))
    out["log_dur_next"] = np.log(np.clip(first["dur_next"].fillna(200.0), 20, None))
    out["order_rel"] = first["rank"] / first["n_in_sent"].clip(lower=1)
    out["x_rel"] = first["x_rel"]
    out["y_rel"] = first["y_rel"]
    return out


def build_corpus(words_dir: Path, registry_csv: Path) -> Corpus:
    words, _, arrays, fix = load_corpus(words_dir, with_frp=True, with_bands=True)
    reg = pd.read_csv(registry_csv)
    reg["sid"] = np.arange(len(reg))
    canon = {k: json.loads(w) for k, w in zip(reg["key"], reg["words_json"])}
    # keep recordings whose word list equals the canonical list
    words = words.sort_values(["file", "sent_idx", "word_pos"])
    ok = []
    for (f, s), grp in words.groupby(["file", "sent_idx"], sort=False):
        key = grp["key"].iloc[0]
        ok.append(((f, s), key in canon and grp["content"].tolist() == canon[key]))
    good = pd.Series(dict(ok))
    good.index = pd.MultiIndex.from_tuples(good.index, names=["file", "sent_idx"])
    words = words.join(good.rename("canonical"), on=["file", "sent_idx"])
    words = words[words["canonical"]].drop(columns="canonical")
    words = words.merge(reg[["key", "sid", "split", "fold", "stratum", "n_words"]], on="key", how="left")
    words["rec"] = words["file"] + ":" + words["sent_idx"].astype(str)
    words["fixated"] = np.isfinite(words["nFixations"]) & (words["nFixations"] > 0)
    for src, dst in (("FFD", "log_ffd"), ("GD", "log_gd"), ("TRT", "log_trt")):
        words[dst] = np.where(words["fixated"], np.log(np.clip(words[src] * MS_PER_SAMPLE, 20, None)), np.nan)
    words["log_nfix"] = np.where(words["fixated"], np.log(np.clip(words["nFixations"], 1, None)), np.nan)
    nuis = _first_fixation_nuisance(words, fix)
    words = words.join(nuis, on="row")
    for col in NUISANCE:
        if col not in words:
            continue
        words[col] = words[col].astype(float)
    words["eeg_ok"] = words["fixated"] & words["frp_valid"] & words["log_dur1"].notna()
    return Corpus(words.reset_index(drop=True), reg, arrays["frp"], arrays["band_TRT"], arrays["band_FFD"])


# ----------------------------------------------------------------------------- text side
CUR = ("length", "zipf", "surp", "ent", "content", "punct")
PREV = ("length", "zipf", "surp", "content")
NEXT = ("length", "zipf")


def text_feature_table(textfeat: Path, registry: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Flat table of (sid, pos) with raw scalar features, plus hidden states [rows, H]."""
    d = np.load(textfeat)
    keys = d["keys"].astype(str)
    if list(keys) != registry["key"].tolist():
        raise ValueError("text features were computed for a different registry")
    t = pd.DataFrame({k: d[k] for k in ("sent", "pos", *CUR)}).rename(columns={"sent": "sid"})
    t["content"] = t["content"].astype(float)
    t["punct"] = t["punct"].astype(float)
    return t, d["hidden_L12"].astype(np.float32), d["sent_logprob2"]


class TextFeaturizer:
    """Fold-specific standardisation + hidden-state PCA; returns per-(sid,pos) vectors."""

    def __init__(self, table: pd.DataFrame, hidden: np.ndarray, train_sids, n_pcs: int = 16,
                 families=("surface", "context", "semantic"), quadratic: bool = True):
        self.table = table
        self.families = families
        tr = table["sid"].isin(set(train_sids)).to_numpy()
        cols = {}
        fam_of = {"length": "surface", "zipf": "surface", "content": "surface", "punct": "surface",
                  "surp": "context", "ent": "context"}
        sid, pos = table["sid"].to_numpy(), table["pos"].to_numpy()
        same_prev = np.r_[False, sid[1:] == sid[:-1]]
        same_next = np.r_[sid[:-1] == sid[1:], False]
        for f in CUR:
            if fam_of[f] in families:
                cols[f"cur_{f}"] = table[f].to_numpy(float)
        for f in PREV:
            if fam_of[f] in families:
                v = np.r_[0.0, table[f].to_numpy(float)[:-1]]
                cols[f"prev_{f}"] = np.where(same_prev, v, 0.0)
        for f in NEXT:
            if fam_of[f] in families:
                v = np.r_[table[f].to_numpy(float)[1:], 0.0]
                cols[f"next_{f}"] = np.where(same_next, v, 0.0)
        cols["is_first"] = (~same_prev).astype(float)
        cols["is_last"] = (~same_next).astype(float)
        if quadratic:
            for f in ("length", "zipf", "surp"):
                if f"cur_{f}" in cols:
                    cols[f"cur_{f}_sq"] = None   # filled after standardisation
        X = pd.DataFrame({k: v for k, v in cols.items() if v is not None})
        mu, sd = X[tr].mean(), X[tr].std().replace(0, 1.0)
        X = (X - mu) / sd
        if quadratic:
            for f in ("length", "zipf", "surp"):
                if f"cur_{f}" in X:
                    X[f"cur_{f}_sq"] = X[f"cur_{f}"] ** 2 - 1.0
        if "semantic" in families and n_pcs > 0:
            H = hidden
            hm = H[tr].mean(0)
            _, _, vt = np.linalg.svd(H[tr] - hm, full_matrices=False)
            P = (H - hm) @ vt[:n_pcs].T
            P /= P[tr].std(0)
            for j in range(n_pcs):
                X[f"pc{j}"] = P[:, j]
        self.names = list(X.columns)
        self.X = X.to_numpy(np.float64)
        # index: sid -> rows (ordered by pos)
        self.start = np.searchsorted(sid, np.arange(sid.max() + 1))
        self.nw = np.bincount(sid, minlength=sid.max() + 1)

    def sentence(self, sid: int) -> np.ndarray:
        a = self.start[sid]
        return self.X[a:a + self.nw[sid]]

    def rows(self, sid: np.ndarray, pos: np.ndarray) -> np.ndarray:
        return self.X[self.start[sid] + pos]
