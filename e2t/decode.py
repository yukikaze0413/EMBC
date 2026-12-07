"""Fold-level fitting and candidate-pool scoring for TRACE."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .features import GAZE_Y, NUISANCE, TextFeaturizer
from .models import ForwardEEG, GazeModel


def make_pools(registry: pd.DataFrame) -> dict[int, np.ndarray]:
    pools = {}
    for _, grp in registry.groupby(["stratum", "n_words"]):
        sids = grp["sid"].to_numpy()
        for s in sids:
            pools[int(s)] = sids
    return pools


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


@dataclass
class SignalSpec:
    name: str                    # e.g. "frp", "band"
    use_nuisance: bool = True
    n_pcs: int | None = None
    lam: float = 1.0


@dataclass
class FoldConfig:
    families: tuple = ("surface", "context", "semantic")
    n_text_pcs: int = 16
    quadratic: bool = True
    gaze_lam: float = 1.0
    gaze_C: float = 1.0
    signals: list = field(default_factory=lambda: [SignalSpec("frp")])
    permute_text: int | None = None      # seed: permute text features across training sentences
    rich_nuisance: bool = False          # add nonlinear oculomotor and within-sentence position terms
    permute_positions: bool = False      # with permute_text: also shuffle word positions per sentence
    eeg_only: bool = True                # eye tracking is a segmentation tool only: no gaze model,
                                         # no oculomotor covariates in the EEG model


def subject_zscore(X: np.ndarray, subj: np.ndarray, train: np.ndarray):
    """Per-subject z-score from that subject's training rows; a subject with no training rows
    (cross-subject evaluation) is normalised with its own rows (label-free)."""
    out = np.empty(X.shape, np.float32)
    for s in np.unique(subj):
        m = subj == s
        tr = m & train
        if not tr.any():
            tr = m
        mu = X[tr].mean(0)
        sd = X[tr].std(0) + 1e-6
        out[m] = (X[m] - mu) / sd
    return out


CHANPOS = Path(__file__).resolve().parents[1] / "assets" / "zuco_chanpos.csv"
TIME_WINDOWS = {"t-100_0": (0, 5), "t0_100": (5, 10), "t100_200": (10, 15), "t200_300": (15, 20),
                "t300_500": (20, 30)}   # 20 ms bins; bin 0 starts at -100 ms


def channel_groups() -> dict:
    x = pd.read_csv(CHANPOS)["x"].to_numpy()          # +x anterior, -x posterior
    return {"front": np.flatnonzero(x > 3), "cent": np.flatnonzero(np.abs(x) <= 3),
            "post": np.flatnonzero(x < -3)}


def frp_view(X: np.ndarray, view: str) -> np.ndarray:
    """X [n, 105, 30] -> flattened subset for a channel group or fixed time window."""
    if not view:
        return X.reshape(len(X), -1)
    if view in TIME_WINDOWS:
        a, b = TIME_WINDOWS[view]
        return X[:, :, a:b].reshape(len(X), -1)
    return X[:, channel_groups()[view], :].reshape(len(X), -1)


def signal_matrix(name: str, rows: np.ndarray, arrays: dict) -> np.ndarray:
    base, _, view = name.partition("@")
    if base == "frp":
        return frp_view(arrays["frp"][rows].astype(np.float32), view)
    if base == "noise":                                   # pattern-only control
        return np.random.default_rng(12345).standard_normal((len(rows), 105 * 30)).astype(np.float32)
    if name == "band":
        x = arrays["band_trt"][rows].astype(np.float32)
        return np.log(np.clip(x, 1e-4, None))
    if name == "band_ffd":
        x = arrays["band_ffd"][rows].astype(np.float32)
        return np.log(np.clip(x, 1e-4, None))
    raise ValueError(name)


def signal_ok(name: str, words: pd.DataFrame, arrays: dict) -> np.ndarray:
    base = name.partition("@")[0]
    ok = words["eeg_ok"].to_numpy() if base in ("frp", "frp_clean", "noise") else (
        words["fixated"].to_numpy() & words["log_dur1"].notna().to_numpy())
    if name.startswith("band"):
        key = "band_trt" if name == "band" else "band_ffd"
        finite = np.isfinite(arrays[key][words["row"].to_numpy()].astype(np.float32)).all(1)
        ok = ok & finite
    return ok


def rich_terms(w: pd.DataFrame) -> np.ndarray:
    """Nonlinear oculomotor covariates + within-sentence position bins (all observed, text-free)."""
    cols = []
    for c in ("dx_in", "dx_out", "dy_in", "dy_out"):
        v = np.nan_to_num(w[c].to_numpy(float))
        cols += [np.abs(v), v ** 2 / 100.0]
    cols.append(np.nan_to_num(w["dx_in"].to_numpy(float) * w["dy_in"].to_numpy(float)) / 100.0)
    cols.append(np.nan_to_num(w["dx_out"].to_numpy(float) * w["dy_out"].to_numpy(float)) / 100.0)
    for c in ("log_ffd", "log_dur1", "log_trt", "log_dur_prev", "log_dur_next"):
        v = np.nan_to_num(w[c].to_numpy(float), nan=5.3)
        cols.append((v - 5.3) ** 2)
    cols.append((np.nan_to_num(w["log_nfix"].to_numpy(float)) > 0).astype(float))     # refixated
    small_out = (np.abs(np.nan_to_num(w["dx_out"].to_numpy(float))) < 15).astype(float)  # within-word
    cols.append(small_out)
    rel = w["word_pos"].to_numpy(float) / np.maximum(w["n_words"].to_numpy(float) - 1, 1)
    for b in range(5):
        cols.append(((rel >= b / 5) & (rel < (b + 1) / 5 + (b == 4))).astype(float))
    cols.append(w["word_pos"].to_numpy(float) / 20.0)
    return np.column_stack(cols)


def saccade_clean(rows, train_mask, arrays, log=print) -> np.ndarray:
    """Remove saccade-locked (time-shifted, amplitude-scaled) potentials and corneoretinal steps
    from FRP epochs. Kernel weights are fit on training rows only (analysis control; uses the
    eye-tracker's saccade timing, which the decoder itself never sees)."""
    d = arrays["sacc_design"]
    idx = d["index"][rows]
    if (idx < 0).any():
        raise ValueError("saccade design missing for some FRP rows")
    D = d["D"][idx].astype(np.float32)                       # [n, 30, C]
    Y = arrays["frp"][rows].astype(np.float32).transpose(0, 2, 1)   # [n, 30, 105]
    tr = train_mask
    A = D[tr].reshape(-1, D.shape[2])
    B = Y[tr].reshape(-1, Y.shape[2])
    beta = np.linalg.lstsq(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ B, rcond=None)[0]  # [C, 105]
    pred = D @ beta
    r2 = 1 - ((Y[tr] - pred[tr]) ** 2).sum() / (Y[tr] ** 2).sum()
    log(f"  [frp_clean] saccade design explains {r2:.4f} of training FRP power")
    return (Y - pred).transpose(0, 2, 1).reshape(len(rows), -1)


def run_fold(words: pd.DataFrame, registry: pd.DataFrame, table, hidden, lp2, arrays: dict,
             train_sids, eval_sids, cfg: FoldConfig, log=print) -> list[dict]:
    """Fit all models on `train_sids` recordings and score every recording of `eval_sids`."""
    train_sids, eval_sids = set(map(int, train_sids)), set(map(int, eval_sids))
    feat = TextFeaturizer(table, hidden, sorted(train_sids), n_pcs=cfg.n_text_pcs,
                          families=cfg.families, quadratic=cfg.quadratic)
    w = words[words["sid"].isin(train_sids | eval_sids)].reset_index(drop=True)
    subj_codes = {s: i for i, s in enumerate(sorted(words["subject"].unique()))}
    subj = w["subject"].map(subj_codes).to_numpy()
    sid, pos = w["sid"].to_numpy(), w["word_pos"].to_numpy()
    is_tr = w["sid"].isin(train_sids).to_numpy()
    T_true = feat.rows(sid, pos)
    if cfg.permute_text is not None:
        # null model: each training sentence's EEG is paired with the text of another
        # training sentence of the same stratum and length (within-sentence order kept)
        rng = np.random.default_rng(cfg.permute_text)
        reg = registry.set_index("sid")
        tr_reg = reg.loc[sorted(train_sids)]
        mapping = {}
        for _, grp in tr_reg.groupby(["stratum", "n_words"]):
            s = grp.index.to_numpy()
            mapping.update(dict(zip(s, rng.permutation(s))))
        sid_tr = np.where(is_tr, pd.Series(sid).map(mapping).fillna(-1).astype(int).to_numpy(), sid)
        pos_fit = pos.copy()
        if cfg.permute_positions:
            # one random position permutation per training sentence (shared by its readers)
            nw = w["n_words"].to_numpy()
            perm = {int(s): rng.permutation(int(n)) for s, n in zip(sid[is_tr], nw[is_tr])}
            pos_fit = np.where(is_tr, [perm[int(s)][int(p)] if t else int(p)
                                       for s, p, t in zip(sid, pos, is_tr)], pos)
        T_fit = feat.rows(np.where(is_tr, sid_tr, sid), pos_fit)
    else:
        T_fit = T_true

    fixated = w["fixated"].to_numpy()
    Yg = w[list(GAZE_Y)].to_numpy(float)
    gaze = None
    if not cfg.eeg_only:
        gaze = GazeModel(cfg.gaze_lam, cfg.gaze_C).fit(T_fit[is_tr], subj[is_tr], fixated[is_tr],
                                                        np.nan_to_num(Yg[is_tr]))
    Nz_all = w[list(NUISANCE)].to_numpy(float)
    if cfg.rich_nuisance:
        Nz_all = np.c_[Nz_all, rich_terms(w)]

    eeg_models, eeg_evidence, eeg_ok = {}, {}, {}
    for spec in cfg.signals:
        ok = signal_ok(spec.name, w, arrays)
        rows = w["row"].to_numpy()[ok]
        if spec.name == "frp_clean":
            X = saccade_clean(rows, is_tr[ok], arrays, log)
        else:
            X = signal_matrix(spec.name, rows, arrays)
        Z = subject_zscore(X, subj[ok], is_tr[ok])
        del X
        tr = is_tr[ok]
        use_nz = spec.use_nuisance and not cfg.eeg_only
        m = ForwardEEG(spec.lam, spec.n_pcs, use_nz).fit(Z[tr], T_fit[ok][tr], Nz_all[ok][tr])
        log(f"  [{spec.name}{'' if spec.use_nuisance else '-nonuis'}] train words={tr.sum()} "
            f"text+nuis R2={m.r2_text:.4f} shrink={m.shrinkage:.3f}")
        a = np.full((len(w), T_true.shape[1]), np.nan)
        ev = ~tr
        a[np.flatnonzero(ok)[ev]] = m.evidence(Z[ev], Nz_all[ok][ev])
        key = spec.name + ("" if (spec.use_nuisance or cfg.eeg_only) else "_nonuis")
        eeg_models[key], eeg_evidence[key], eeg_ok[key] = m, a, ok
        del Z

    pools = make_pools(registry)
    reg_info = registry.set_index("sid")
    ev_w = w[~is_tr]
    recs = ev_w.groupby("rec", sort=True)
    rec_meta = ev_w.groupby("rec").agg(subject=("subject", "first"), sid=("sid", "first"),
                                       stratum=("stratum", "first"), n_words=("n_words", "first"),
                                       file=("file", "first"), sent_idx=("sent_idx", "first"))
    by_file = {f: g.sort_values("sent_idx") for f, g in rec_meta.groupby("file")}
    # donor candidates: same subject, stratum, length, different sentence, same eval fold
    by_group = {k: g.index.to_numpy() for k, g in rec_meta.groupby(["subject", "stratum", "n_words"])}
    sent_cache = {}

    def TC_of(sids):
        out = []
        for s in sids:
            if s not in sent_cache:
                sent_cache[s] = feat.sentence(s)
            out.append(sent_cache[s])
        return np.stack(out)

    def observed(idx):
        g = w.loc[idx]
        o = {"fixated": g["fixated"].to_numpy(), "Yg": g[list(GAZE_Y)].to_numpy(float),
             "subj": int(subj[idx[0]])}
        for key in eeg_evidence:
            okm = eeg_ok[key][idx]
            o[key] = (g["word_pos"].to_numpy()[okm], eeg_evidence[key][idx][okm])
        return o

    def score_all(TC, o):
        s = {} if gaze is None else {"gaze": gaze.score(TC, o["subj"], o["fixated"], o["Yg"])}
        for key, m in eeg_models.items():
            p, a = o[key]
            s[key] = m.score(TC[:, p], a) if len(p) else np.zeros(len(TC))
        return s

    def score_bag(TC, o, src=None):
        """Position-preserving controls: target's observed positions, EEG evidence replaced
        by the mean evidence of `src` (own recording -> 'bag'; donor -> 'dbag')."""
        src = src or o
        s = {}
        for key, m in eeg_models.items():
            p, _ = o[key]
            _, a_src = src[key]
            if len(p) and len(a_src):
                abar = np.broadcast_to(a_src.mean(0), (len(p), a_src.shape[1]))
                s[key] = m.score(TC[:, p], abar)
            else:
                s[key] = np.zeros(len(TC))
        return s

    results = []
    for rec, grp in recs:
        idx = grp.index.to_numpy()
        meta = rec_meta.loc[rec]
        q = int(meta["sid"])
        pool = pools[q]
        cands = by_group[(meta["subject"], meta["stratum"], meta["n_words"])]
        cands = [r for r in cands if rec_meta.loc[r, "sid"] != q]
        donor, dq = None, -1
        if cands:
            rng = np.random.default_rng(_seed(rec))
            donor = cands[rng.integers(len(cands))]
            dq = int(rec_meta.loc[donor, "sid"])
        TC = TC_of(pool)
        o = observed(idx)
        res = {"rec": rec, "subject": meta["subject"], "sid": q, "pool": pool,
               "true_idx": int(np.flatnonzero(pool == q)[0]), "lm": lp2[pool],
               "n_eeg": {k: int(len(o[k][0])) for k in eeg_evidence},
               "scores": score_all(TC, o), "bag_scores": score_bag(TC, o),
               "donor": donor, "donor_sid": dq}
        if donor is not None:
            od = observed(recs.get_group(donor).index.to_numpy())
            res["donor_scores"] = score_all(TC, od)
            res["dbag_scores"] = score_bag(TC, o, od)
            own_bag = score_bag(TC, od, od)
            res["donor_c_scores"] = {k: res["donor_scores"][k] - own_bag[k] for k in own_bag}
        # temporal-neighbour control: nearest-in-time eval recording of the same session
        same = by_file[meta["file"]]
        same = same[same["sid"] != q]
        if len(same):
            near = (same["sent_idx"] - meta["sent_idx"]).abs().idxmin()
            res["near_gap"] = int(abs(same.loc[near, "sent_idx"] - meta["sent_idx"]))
            onear = observed(recs.get_group(near).index.to_numpy())
            res["nbag_scores"] = score_bag(TC, o, onear)
            n_t = TC.shape[1]       # neighbour word i is compared with candidate word i (i < n)
            otr = dict(onear)
            for key in eeg_evidence:
                pp, aa = onear[key]
                otr[key] = (pp[pp < n_t], aa[pp < n_t])
            near_all, near_bag = score_all(TC, otr), score_bag(TC, otr, otr)
            res["near_c_scores"] = {k: near_all[k] - near_bag[k] for k in near_bag}
        results.append(res)
    return results
