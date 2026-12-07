"""Methodological stress-test suite for TRACE on the locked full ZuCo 1.0+2.0 test set (303 sentences, 5,125 recordings).

Directly tests the 4 core methodological vulnerabilities using the exact single-model TRACE (jw3, seed 0)
as a clean, unconfounded baseline (zero ensemble confounding) and 4,000 crossed sentence x reader bootstrap:

  S0_base                : Standard TRACE single model (jw3, seed 0) — reference baseline.
  S1_full_oculomotor     : Per-subject 40-feature nonlinear oculomotor + saccade EOG + screen-coord +
                           within-sentence position residualisation (NUISANCE 18 + rich_terms 21 + pupil)
                           regressed out of FRP, Band_TRT, and Band_FFD BEFORE PCA (fit strictly on train).
  S2a_surface_only       : Text features restricted to 13 surface/orthographic/boundary features (no surp/ent).
  S2b_context_raw        : Text features restricted to 2 contextual features (surp, ent) only.
  S2c_context_orth       : Pure contextual features (surp, ent linearly orthogonalised against ALL 13
                           surface/orthographic/boundary features on training sentences) on raw EEG.
  S2d_pure_ctx_x_pure_eeg: Pure orthogonalised context (S2c) paired with full-oculomotor-residualised EEG (S1)
                           -> strictest test of genuine contextual language signal!
  S3_nopos_detrend       : Vulnerability 2 fix — drop is_first/is_last, use edge-replicate window padding
                           (no zero-pad boundary cue), and apply within-recording linear detrending
                           (orthogonalise [1, rel_pos]) to test whether Mask B ctrl_b drops from 0.538 -> 0.500.
  S4_reverse_contrastive : Vulnerability 5 control — standard end-to-end dual-tower contrastive decoder
                           (EEG ResMLP + subject embedding + Text ResMLP, word-centred InfoNCE) on the EXACT
                           same word-level Joint 576 EEG and 15-d text inputs.

Usage:
  python experiments/stress_test_v2.py -> experiments/runs/stress_test_v2/results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as nnF

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "scripts"), str(ROOT)]
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.decode import make_pools, rich_terms, signal_matrix, signal_ok, subject_zscore  # noqa: E402
from e2t.features import NUISANCE, TextFeaturizer, text_feature_table  # noqa: E402
from trace_core import Fold4, ResEnc, build_text_inputs, corr_lw_precision, nra, rec_center_np, train_res, wsc  # noqa: E402
from dev_v2_cv import JOINT_LAMS, JOINT_SPEC, RES_KW, fit_ridge_eb_gpu  # noqa: E402
from duration_v2 import gpu_pca  # noqa: E402
from test_v2 import score_test_stream  # noqa: E402

S = ROOT / "experiments"
OUT = S / "runs" / "stress_test_v2"
DEV = torch.device("cuda:0")


# ---------------------------------------------------------------------------- 1. Full oculomotor-residualised Fold
class FullOculoFold:
    """Fold4-equivalent with per-subject 40-feature oculomotor/saccade/position residualisation BEFORE PCA."""

    def __init__(self, spec, words, arrays, reg):
        dev_sids = set(reg.loc[reg["split"] == "dev", "sid"].astype(int))
        test_sids = set(reg.loc[reg["split"] == "test", "sid"].astype(int))
        self.train_sids = dev_sids
        self.eval_sids = test_sids
        w = words
        subjs = sorted(w["subject"].unique())
        smap = {s: i for i, s in enumerate(subjs)}
        subj_all = w["subject"].map(smap).to_numpy()
        is_tr = w["sid"].isin(dev_sids).to_numpy()

        ok = np.ones(len(w), bool)
        for nm in spec:
            ok &= signal_ok(nm, w, arrays)

        self.wo = w[ok].reset_index(drop=True)
        self.tr = is_tr[ok]
        self.subj = subj_all[ok].astype(np.int64)
        self.n_subj = len(subjs)
        self.sid = self.wo["sid"].to_numpy(np.int64)
        self.pos = self.wo["word_pos"].to_numpy(np.int64)
        rec_codes, _ = pd.factorize(self.wo["rec"], sort=False)
        self.rec_id = rec_codes.astype(np.int64)
        self.n_rec = int(self.rec_id.max()) + 1

        rows = w["row"].to_numpy()[ok]
        tr = self.tr

        # Build comprehensive 40-feature oculomotor + saccade + screen-coord + position + pupil design matrix
        nuis = self.wo[list(NUISANCE)].to_numpy(float)
        nuis = np.where(np.isfinite(nuis), nuis, np.nanmean(nuis[tr], 0))
        rich = rich_terms(self.wo)
        rich = np.where(np.isfinite(rich), rich, 0.0)
        pupil = self.wo["meanPupilSize"].to_numpy(float)
        pupil = np.where(np.isfinite(pupil) & (pupil > 0), np.log(np.clip(pupil, 1.0, None)), np.nan)
        pm = float(np.nanmean(pupil[tr]))
        pupil = np.where(np.isfinite(pupil), pupil, pm)[:, None]
        C_raw = np.hstack([nuis, rich, pupil])
        C_z = subject_zscore(C_raw.astype(np.float32), self.subj, tr).astype(np.float64)
        C_all = np.hstack([C_z, np.ones((len(C_z), 1), np.float64)])
        self.n_nuis_cols = C_all.shape[1] - 1
        self.r2 = {}

        def make_y(nm, k, p):
            Z = subject_zscore(signal_matrix(nm, rows, arrays), self.subj, tr).astype(np.float64)
            Zr = np.empty_like(Z)
            eye = 1e-2 * np.eye(C_all.shape[1], dtype=np.float64)
            eye[-1, -1] = 0.0
            for u in range(self.n_subj):
                mu = self.subj == u
                mtr = mu & tr
                Cu_tr, Zu_tr = C_all[mtr], Z[mtr]
                B = np.linalg.solve(Cu_tr.T @ Cu_tr + eye, Cu_tr.T @ Zu_tr)
                Zr[mu] = Z[mu] - C_all[mu] @ B
            r2 = 1.0 - ((Zr[tr]) ** 2).sum() / ((Z[tr] - Z[tr].mean(0)) ** 2).sum()
            self.r2[nm] = float(r2)
            del Z
            Ztr = Zr[tr]
            zm = Ztr.mean(0)
            V = gpu_pca(Ztr - zm, k)
            del Ztr
            Y = np.empty((len(Zr), k), np.float32)
            zm32 = zm.astype(np.float32)
            for b in range(0, len(Zr), 50000):
                Y[b:b + 50000] = (Zr[b:b + 50000].astype(np.float32) - zm32) @ V
            del Zr
            sd = Y[tr].std(0) + 1e-9
            if p == 0.0:
                return (Y / (sd.mean() + 1e-9)).astype(np.float32)
            return (Y / (sd ** p) / (sd ** (1.0 - p)).mean()).astype(np.float32)

        self.blocks = {}
        parts = []
        off = 0
        for nm, (k, ps) in spec.items():
            yk = make_y(nm, k, ps)
            self.blocks[nm] = (off, off + yk.shape[1])
            off += yk.shape[1]
            parts.append(yk)
        self.Y = np.concatenate(parts, axis=1)

        self.pools = make_pools(reg)
        self.n_words = dict(zip(reg["sid"].astype(int), reg["n_words"].astype(int)))
        ev_all = w[~is_tr]
        meta = ev_all.groupby("rec").agg(sid=("sid", "first"), subject=("subject", "first"),
                                         file=("file", "first"), sent_idx=("sent_idx", "first"))
        self.meta = meta
        self.near = {}
        for _, grp in meta.groupby("file"):
            grp = grp.sort_values("sent_idx")
            for rec, r in grp.iterrows():
                c = grp[grp["sid"] != r["sid"]]
                self.near[rec] = (c["sent_idx"] - r["sent_idx"]).abs().idxmin() if len(c) else None
        ev_ok = self.wo[~self.tr]
        self.ev_rows = {rec: np.asarray(ix) for rec, ix in ev_ok.groupby("rec").groups.items()}
        self.tr_rows = {rec: np.asarray(ix) for rec, ix in self.wo[self.tr].groupby("rec").groups.items()}


# ---------------------------------------------------------------------------- 2. Text feature family builders
def build_text_variant(reg, t, hid12, train_sids, mode: str):
    """Build pure-text tensor [N_sent, L_max, d] for controlled feature-family ablations."""
    feat = TextFeaturizer(t, hid12, sorted(train_sids), n_pcs=0, families=("surface",), quadratic=True)
    tr = t["sid"].isin(train_sids).to_numpy()
    surf = feat.X.copy()  # 13 cols: cur(4), prev(3), next(2), is_first, is_last, cur_sq(2)
    ctx_raw = t[["surp", "ent"]].to_numpy(float)
    ctx = (ctx_raw - ctx_raw[tr].mean(0)) / (ctx_raw[tr].std(0) + 1e-9)

    if mode == "full":
        U = np.concatenate([surf, ctx], axis=1)
    elif mode == "surface_only":
        U = surf
    elif mode == "context_raw":
        U = ctx
    elif mode == "context_orth":
        # Linearly orthogonalise surp & ent against ALL 13 surface/orthographic/boundary features on train sids!
        X_design = np.hstack([surf, np.ones((len(surf), 1), float)])
        B = np.linalg.lstsq(X_design[tr], ctx[tr], rcond=None)[0]
        ctx_orth = ctx - X_design @ B
        ctx_orth = (ctx_orth - ctx_orth[tr].mean(0)) / (ctx_orth[tr].std(0) + 1e-9)
        U = ctx_orth
    elif mode == "nopos":
        # Drop is_first and is_last (keep 11 surface + 2 context = 13 cols)
        keep = [i for i, nm in enumerate(feat.names) if nm not in ("is_first", "is_last")]
        U = np.concatenate([surf[:, keep], ctx], axis=1)
    else:
        raise ValueError(mode)

    U = U.astype(np.float32)
    tsid = t["sid"].to_numpy()
    n_s = int(tsid.max()) + 1
    start = np.searchsorted(tsid, np.arange(n_s))
    nw = np.bincount(tsid, minlength=n_s)
    L = int(nw.max())
    X = np.zeros((n_s, L, U.shape[1]), np.float32)
    for s in range(n_s):
        X[s, :nw[s]] = U[start[s]:start[s] + nw[s]]
    return X, nw


# ---------------------------------------------------------------------------- 3. Edge-padded, linearly detrended S3
class ResEncEdgePad(ResEnc):
    """Same ResEnc but replicates each sentence's actual first/last word instead of zero-padding."""

    def _window_lens(self, U, lens):
        B, L, D = U.shape
        r = self.win // 2
        U_rep = U.clone()
        pos_idx = torch.arange(L, device=U.device)[None, :]
        last_idx = (lens - 1).clamp(min=0)
        last_val = U[torch.arange(B, device=U.device), last_idx]  # [B, D]
        pad_mask = pos_idx >= lens[:, None]
        U_rep[pad_mask] = last_val.unsqueeze(1).expand(B, L, D)[pad_mask]
        left = U_rep[:, :1, :].expand(B, r, D)
        right = last_val.unsqueeze(1).expand(B, r, D)
        Up = torch.cat([left, U_rep, right], dim=1)
        return torch.cat([Up[:, k:k + L] for k in range(self.win)], dim=-1)

    def phi(self, U, lens):
        h = self.in_proj(self._window_lens(U, lens))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_proj(h)


def rec_detrend_np(X: np.ndarray, pos: np.ndarray, rec_ids: np.ndarray, n_rec: int) -> np.ndarray:
    """Within each recording, project out [1, pos] (both constant offset AND linear reading-progress slope)."""
    out = np.empty_like(X, dtype=np.float64)
    # Vectorized per-recording 2x2 linear detrend
    cnt = np.bincount(rec_ids, minlength=n_rec).astype(np.float64)
    p = pos.astype(np.float64)
    p_sum = np.bincount(rec_ids, weights=p, minlength=n_rec)
    p_bar = p_sum / np.maximum(cnt, 1.0)
    dp = p - p_bar[rec_ids]
    dp2 = np.bincount(rec_ids, weights=dp * dp, minlength=n_rec)

    x_sum = np.zeros((n_rec, X.shape[1]), np.float64)
    np.add.at(x_sum, rec_ids, X)
    x_bar = x_sum / np.maximum(cnt[:, None], 1.0)
    dx = X - x_bar[rec_ids]

    px_sum = np.zeros((n_rec, X.shape[1]), np.float64)
    np.add.at(px_sum, rec_ids, dp[:, None] * dx)
    slope = np.where(dp2[:, None] > 1e-8, px_sum / np.maximum(dp2[:, None], 1e-8), 0.0)
    out = dx - dp[:, None] * slope[rec_ids]
    return out


def wsc_detrend(TC, pos, A):
    """Word-centred AND linearly detrended match score (cancels both recording offset and linear position slope)."""
    if len(pos) < 3:
        return wsc(TC, pos, A)
    p = pos.astype(np.float64)
    dp = p - p.mean()
    dA = A - A.mean(0)
    den = float(np.dot(dp, dp))
    if den > 1e-8:
        slope = (dp[:, None] * dA).sum(0) / den
        dA = dA - dp[:, None] * slope[None, :]
    return np.einsum("kmd,md->k", TC[:, pos], dA)


def train_res_edge_detrend(F: Fold4, X_text, nw, seed=0):
    """Train ResEncEdgePad (no is_first/is_last, edge-replicate pad) + detrended Stage 2 & Stage 3."""
    # Reuse corr_lw_precision imported from trace_core
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_eeg = F.Y.shape[1]
    X_g = torch.from_numpy(X_text).to(DEV)
    lens_g = torch.from_numpy(nw.astype(np.int64)).to(DEV)
    enc = ResEncEdgePad(X_text.shape[2], d_eeg, d_phi=64, hidden=256, win=3, n_blocks=3, drop=0.20, ln_phi=False).to(DEV)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())
    tr_idx = np.flatnonzero(F.tr)
    is_val = np.isin(F.sid[tr_idx], list(val_s))
    fit_i, val_i = tr_idx[~is_val], tr_idx[is_val]
    Yg = torch.from_numpy(F.Y).to(DEV)
    sg, pg = torch.from_numpy(F.sid).to(DEV), torch.from_numpy(F.pos).to(DEV)
    vi = torch.from_numpy(val_i).to(DEV)

    def run_loop(step_batches, val_loss, params, lr, max_ep=40, pat=3):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        best, bad, state, extra = np.inf, 0, None, None
        enc_ids = {id(q) for q in enc.parameters()}
        ext_p = [p for p in params if id(p) not in enc_ids]
        for ep in range(max_ep):
            enc.train()
            for batch in step_batches():
                opt.zero_grad()
                batch().backward()
                opt.step()
            enc.eval()
            with torch.no_grad():
                v = float(val_loss())
            if v < best - 1e-5:
                best, bad = v, 0
                state = {k: x.detach().clone() for k, x in enc.state_dict().items()}
                extra = [p.detach().clone() for p in ext_p]
            else:
                bad += 1
            if bad >= pat:
                break
        enc.load_state_dict(state)
        for p, v in zip(ext_p, extra):
            p.data.copy_(v)
        return best, ep + 1

    mse = lambda ix: ((enc(X_g, lens_g)[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()
    run_loop(lambda: [lambda b=b: mse(perm[b:b + 4096])
                      for perm in [torch.from_numpy(rng.permutation(fit_i)).to(DEV)]
                      for b in range(0, len(perm), 4096)],
             lambda: mse(vi), list(enc.parameters()), lr=1e-3, pat=3)

    enc.eval()
    with torch.no_grad():
        pred0 = enc(X_g, lens_g)[sg[tr_idx], pg[tr_idx]].cpu().numpy()
    res0 = rec_detrend_np((F.Y[tr_idx] - pred0).astype(np.float64), F.pos[tr_idx], F.rec_id[tr_idx], F.n_rec)
    P0, _ = corr_lw_precision(res0)

    recs = []
    for rec, ix in F.tr_rows.items():
        q = int(F.sid[ix[0]])
        cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids], dtype=np.int64)
        if len(cands) < 2:
            continue
        recs.append((q in val_s, ix, cands, int(np.flatnonzero(cands == q)[0]), int(nw[q])))
    R_n, K_max, L_max = len(recs), max(len(r[2]) for r in recs), X_text.shape[1]
    Ev = np.zeros((R_n, L_max, d_eeg), np.float32)
    CA = np.zeros((R_n, K_max), np.int64)
    MA = np.zeros((R_n, K_max), bool)
    for i, (_, ix, cands, _, _) in enumerate(recs):
        a = F.Y[ix].astype(np.float64) @ P0
        p = F.pos[ix].astype(np.float64)
        dA = a - a.mean(0)
        if len(p) >= 3:
            dp = p - p.mean()
            den = float(np.dot(dp, dp))
            if den > 1e-8:
                dA = dA - dp[:, None] * ((dp[:, None] * dA).sum(0) / den)[None, :]
        Ev[i, F.pos[ix]] = dA
        CA[i, :len(cands)] = cands
        MA[i, :len(cands)] = True
    EvA = torch.from_numpy(Ev).to(DEV)
    CA_g, MA_g = torch.from_numpy(CA).to(DEV), torch.from_numpy(MA).to(DEV)
    TA_g = torch.tensor([r[3] for r in recs], device=DEV)
    LA_g = torch.tensor([r[4] for r in recs], device=DEV)
    NA = np.array([len(r[1]) for r in recs])
    is_v = np.array([r[0] for r in recs])
    tr_ids = np.flatnonzero(~is_v)
    chunks = lambda ids: [c for c in np.split(ids, np.searchsorted(np.cumsum(NA[ids]),
                          np.arange(4096, NA[ids].sum(), 4096))) if len(c)]
    va_chunks = chunks(np.flatnonzero(is_v))
    logtau = torch.zeros((), device=DEV, requires_grad=True)

    def ce_base(idx, out=None):
        idx_t = torch.as_tensor(idx, device=DEV)
        Lb, Kb = int(LA_g[idx_t].max()), int(MA_g[idx_t].sum(1).max())
        out = (enc(X_g, lens_g) if out is None else out)[:, :Lb]
        z = torch.einsum("bkld,bld->bk", out[CA_g[idx_t, :Kb]], EvA[idx_t, :Lb]) * torch.exp(logtau).clamp(max=50.0)
        return nnF.cross_entropy(z.masked_fill(~MA_g[idx_t, :Kb], -1e9), TA_g[idx_t])

    def con_step(c):
        out = enc(X_g, lens_g)
        ix = torch.from_numpy(rng.choice(fit_i, 4096, replace=False)).to(DEV)
        return ce_base(c, out) + ((out[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()

    run_loop(lambda: [lambda c=c: con_step(c) for c in chunks(rng.permutation(tr_ids))],
             lambda: sum(ce_base(c) * len(c) for c in va_chunks) / sum(len(c) for c in va_chunks),
             list(enc.parameters()) + [logtau], lr=1e-3, pat=3)

    enc.eval()
    with torch.no_grad():
        H = enc.phi(X_g, lens_g).double().cpu().numpy()
    W0 = enc.readout.weight.detach().double().cpu().numpy().T
    b0 = enc.readout.bias.detach().double().cpu().numpy()
    return H, W0, b0


def score_detrend_stream(F, H, nw, W0, D, P_u, meta, by_group):
    """Exact same scoring & controls as score_test_stream, using wsc_detrend."""
    from e2t.decode import _seed
    W_u = W0[None] + D
    A_all = np.zeros((len(F.wo), W0.shape[0]), np.float64)
    for u in range(F.n_subj):
        m = (~F.tr) & (F.subj == u)
        if m.any():
            A_all[m] = F.Y[m].astype(np.float64) @ P_u[u] @ W_u[u].T

    def obs(rec):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        return F.pos[ix], A_all[ix]

    out = {}
    for rec, mt in meta.iterrows():
        q = int(mt["sid"])
        pool = F.pools[q]
        TC = H[pool, : int(nw[q])]
        n_t = TC.shape[1]
        pt, At = obs(rec)
        d = {"sid": q, "pool": pool, "subject": mt["subject"]}
        d["real"] = wsc_detrend(TC, pt, At)
        ctrl = {}
        if F.near.get(rec) is not None:
            ctrl["near"] = F.near[rec]
        cands = [r for r in by_group[(mt["subject"], mt["stratum"], mt["n_words"])] if meta.loc[r, "sid"] != q]
        if cands:
            ctrl["donor"] = cands[np.random.default_rng(_seed(rec)).integers(len(cands))]
        for src, crec in ctrl.items():
            pc, Ac = obs(crec)
            keep = pc < n_t
            pc, Ac = pc[keep], Ac[keep]
            d[f"{src}_sid"] = int(meta.loc[crec, "sid"])
            d[src] = wsc_detrend(TC, pc, Ac)
            both = np.intersect1d(pt, pc)
            it = np.array([np.flatnonzero(pt == b)[0] for b in both], int)
            ic = np.array([np.flatnonzero(pc == b)[0] for b in both], int)
            d[f"{src}:real_a"] = wsc_detrend(TC, both, At[it])
            d[f"{src}:ctrl_a"] = wsc_detrend(TC, both, Ac[ic])
            if len(pc) and len(pt):
                j = np.abs(pt[:, None] - pc[None, :]).argmin(1)
                d[f"{src}:ctrl_b"] = wsc_detrend(TC, pt, Ac[j])
            else:
                d[f"{src}:ctrl_b"] = np.zeros(len(pool))
        out[rec] = d
    return out


# ---------------------------------------------------------------------------- 4. Equal-input dual-tower contrastive baseline
class DualTowerWordContrastive(nn.Module):
    """Standard end-to-end dual-tower word-centred contrastive model on identical Joint-576 + 15-d text inputs."""

    def __init__(self, d_text, d_eeg, n_subj, d_emb=64, hidden=256, drop=0.20):
        super().__init__()
        self.text_enc = ResEnc(d_text, d_emb, d_phi=d_emb, hidden=hidden, win=3, n_blocks=3, drop=drop, ln_phi=False)
        self.subj_emb = nn.Embedding(n_subj, 32)
        self.eeg_in = nn.Sequential(nn.Linear(d_eeg + 32, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
        self.eeg_blk = nn.Sequential(
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
            nn.Linear(hidden, hidden), nn.Dropout(drop),
        )
        self.eeg_out = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, d_emb))
        self.logtau = nn.Parameter(torch.zeros(()))

    def encode_text(self, U, lens):
        return self.text_enc.phi(U, lens)

    def encode_eeg(self, Y, subj):
        h = self.eeg_in(torch.cat([Y, self.subj_emb(subj)], dim=-1))
        h = h + self.eeg_blk(h)
        return self.eeg_out(h)


def train_and_score_dual_tower(F: Fold4, X_text, nw, meta, by_group, seed=0):
    from e2t.decode import _seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_eeg = F.Y.shape[1]
    X_g = torch.from_numpy(X_text).to(DEV)
    lens_g = torch.from_numpy(nw.astype(np.int64)).to(DEV)
    Yg = torch.from_numpy(F.Y).to(DEV)
    subjg = torch.from_numpy(F.subj).to(DEV)

    model = DualTowerWordContrastive(X_text.shape[2], d_eeg, F.n_subj).to(DEV)
    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())

    recs = []
    for rec, ix in F.tr_rows.items():
        q = int(F.sid[ix[0]])
        cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids], dtype=np.int64)
        if len(cands) < 2:
            continue
        recs.append((q in val_s, ix, F.pos[ix], cands, int(np.flatnonzero(cands == q)[0]), int(nw[q])))

    tr_recs = [r for r in recs if not r[0]]
    va_recs = [r for r in recs if r[0]]

    def batch_loss(rec_batch):
        H_txt = model.encode_text(X_g, lens_g)
        cat_ix = np.concatenate([r[1] for r in rec_batch])
        ix_t = torch.from_numpy(cat_ix).to(DEV)
        E_cat = model.encode_eeg(Yg[ix_t], subjg[ix_t])
        losses = []
        off = 0
        tau = torch.exp(model.logtau).clamp(max=50.0)
        for _, ix, pos, cands, ti, _ in rec_batch:
            n = len(ix)
            e = E_cat[off:off + n]
            off += n
            ec = e - e.mean(0, keepdim=True)
            tc = H_txt[torch.as_tensor(cands, device=DEV)][:, torch.as_tensor(pos, device=DEV)]
            z = torch.einsum("kmd,md->k", tc, ec) * tau
            losses.append(nnF.cross_entropy(z[None], torch.tensor([ti], device=DEV)))
        return torch.stack(losses).mean()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, bad, best_state = np.inf, 0, None
    for ep in range(30):
        model.train()
        order = rng.permutation(len(tr_recs))
        for b in range(0, len(order), 64):
            opt.zero_grad()
            loss = batch_loss([tr_recs[i] for i in order[b:b + 64]])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = float(np.mean([float(batch_loss(va_recs[b:b + 128])) for b in range(0, len(va_recs), 128)]))
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= 4:
            break
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        H = model.encode_text(X_g, lens_g).double().cpu().numpy()
        A_all = np.zeros((len(F.wo), 64), np.float64)
        ev_idx = np.flatnonzero(~F.tr)
        for b in range(0, len(ev_idx), 8192):
            sl = ev_idx[b:b + 8192]
            sl_t = torch.from_numpy(sl).to(DEV)
            A_all[sl] = model.encode_eeg(Yg[sl_t], subjg[sl_t]).double().cpu().numpy()

    def obs(rec):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        return F.pos[ix], A_all[ix]

    out = {}
    for rec, mt in meta.iterrows():
        q = int(mt["sid"])
        pool = F.pools[q]
        TC = H[pool, : int(nw[q])]
        n_t = TC.shape[1]
        pt, At = obs(rec)
        d = {"sid": q, "pool": pool, "subject": mt["subject"]}
        d["real"] = wsc(TC, pt, At)
        ctrl = {}
        if F.near.get(rec) is not None:
            ctrl["near"] = F.near[rec]
        cands = [r for r in by_group[(mt["subject"], mt["stratum"], mt["n_words"])] if meta.loc[r, "sid"] != q]
        if cands:
            ctrl["donor"] = cands[np.random.default_rng(_seed(rec)).integers(len(cands))]
        for src, crec in ctrl.items():
            pc, Ac = obs(crec)
            keep = pc < n_t
            pc, Ac = pc[keep], Ac[keep]
            d[f"{src}_sid"] = int(meta.loc[crec, "sid"])
            d[src] = wsc(TC, pc, Ac)
            both = np.intersect1d(pt, pc)
            it = np.array([np.flatnonzero(pt == b)[0] for b in both], int)
            ic = np.array([np.flatnonzero(pc == b)[0] for b in both], int)
            d[f"{src}:real_a"] = wsc(TC, both, At[it])
            d[f"{src}:ctrl_a"] = wsc(TC, both, Ac[ic])
            if len(pc) and len(pt):
                j = np.abs(pt[:, None] - pc[None, :]).argmin(1)
                d[f"{src}:ctrl_b"] = wsc(TC, pt, Ac[j])
            else:
                d[f"{src}:ctrl_b"] = np.zeros(len(pool))
        out[rec] = d
    return out


# ---------------------------------------------------------------------------- 5. Helper to convert score dict -> rows
def scores_to_rows(mname, sc, stratum):
    rows = []
    for rec, d in sc.items():
        q, pool = d["sid"], d["pool"]
        if len(pool) < 2:
            continue
        r = {"method": mname, "rec": rec, "sid": q, "subject": d["subject"], "stratum": stratum[q]}
        r["real"], r["top1"] = nra(d["real"], pool, q)
        for src in ("near", "donor"):
            if src not in d:
                continue
            drop = d[f"{src}_sid"] if src == "donor" else None
            cs = d[f"{src}_sid"]
            r[src] = nra(d[src], pool, q, drop=drop)[0]
            r[f"real@{src}"] = nra(d["real"], pool, q, drop=drop)[0]
            r[f"{src}:real_drop"] = nra(d["real"], pool, q, drop=cs)[0]
            for nm in ("real_a", "ctrl_a", "ctrl_b"):
                r[f"{src}:{nm}"] = nra(d[f"{src}:{nm}"], pool, q, drop=cs)[0]
        rows.append(r)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    words = pd.read_pickle(S / "data/prepared/words.pkl")
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    stratum = dict(zip(reg["sid"], reg["stratum"]))
    n_words = dict(zip(reg["sid"], reg["n_words"]))

    reg2 = reg.copy()
    reg2.loc[reg2["split"] == "test", "fold"] = 99
    reg2["split"] = "dev"

    print("1) Building raw Joint Fold4 and full-oculomotor-residualised FullOculoFold...", flush=True)
    F_raw = Fold4(99, "joint", JOINT_SPEC, 0.0, words, arrays, reg2, rec_pca=False)
    F_ocu = FullOculoFold(JOINT_SPEC, words, arrays, reg)
    print(f"   FullOculoFold ({F_ocu.n_nuis_cols} per-subject oculomotor/pos cols) R2={F_ocu.r2} ({time.time()-t0:.1f}s)", flush=True)

    meta = F_raw.meta.copy()
    meta["stratum"] = meta["sid"].map(stratum)
    meta["n_words"] = meta["sid"].map(n_words)
    by_group = {k: g.index.to_numpy() for k, g in meta.groupby(["subject", "stratum", "n_words"])}

    X_full, nw = build_text_variant(reg, t, hid12, F_raw.train_sids, "full")
    X_surf, _ = build_text_variant(reg, t, hid12, F_raw.train_sids, "surface_only")
    X_ctx_raw, _ = build_text_variant(reg, t, hid12, F_raw.train_sids, "context_raw")
    X_ctx_orth, _ = build_text_variant(reg, t, hid12, F_raw.train_sids, "context_orth")
    X_nopos, _ = build_text_variant(reg, t, hid12, F_raw.train_sids, "nopos")

    all_rows = []
    def run_trace_arm(name, F, X_in):
        t1 = time.time()
        H, W0, b0, _ = train_res(F, X_in, nw, win=3, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
        D, P_u, _ = fit_ridge_eb_gpu(F, H, W0, b0, F.tr, block_lams=JOINT_LAMS)
        sc = score_test_stream(F, H, nw, W0, D, P_u, meta, by_group, tag="joint")
        rows = scores_to_rows(name, sc, stratum)
        all_rows.extend(rows)
        df_r = pd.DataFrame(rows)
        print(f"  [{name:24s}] real={df_r.groupby('sid')['real'].mean().mean():.4f} "
              f"near={df_r.groupby('sid')['near'].mean().mean():.4f} "
              f"ctrl_b={df_r.groupby('sid')['near:ctrl_b'].mean().mean():.4f} "
              f"({time.time()-t1:.1f}s)", flush=True)

    run_trace_arm("S0_base", F_raw, X_full)
    run_trace_arm("S1_full_oculomotor", F_ocu, X_full)
    run_trace_arm("S2a_surface_only", F_raw, X_surf)
    run_trace_arm("S2b_context_raw", F_raw, X_ctx_raw)
    run_trace_arm("S2c_context_orth", F_raw, X_ctx_orth)
    run_trace_arm("S2d_pure_ctx_x_pure_eeg", F_ocu, X_ctx_orth)

    # S3: Vulnerability 2 fix — nopos + edge pad + within-recording linear detrending
    t1 = time.time()
    H3, W3, b3 = train_res_edge_detrend(F_raw, X_nopos, nw, seed=0)
    # Fit Ridge + EB P_u on linearly detrended Phi & R
    Phi3 = H3[F_raw.sid, F_raw.pos]
    Y64 = F_raw.Y.astype(np.float64)
    R3 = Y64 - (Phi3 @ W3 + b3)
    d_phi, d_eeg = W3.shape
    lam_vec = np.full(d_eeg, 300.0, np.float64)
    for nm, (a, b) in F_raw.blocks.items():
        if nm in JOINT_LAMS:
            lam_vec[a:b] = float(JOINT_LAMS[nm])
    Phi3_d = rec_detrend_np(Phi3, F_raw.pos, F_raw.rec_id, F_raw.n_rec)
    R3_d = rec_detrend_np(R3, F_raw.pos, F_raw.rec_id, F_raw.n_rec)
    D3 = np.zeros((F_raw.n_subj, d_phi, d_eeg), np.float64)
    for u in range(F_raw.n_subj):
        r = F_raw.tr & (F_raw.subj == u)
        G = Phi3_d[r].T @ Phi3_d[r]
        RHS = Phi3_d[r].T @ R3_d[r]
        for lv in np.unique(lam_vec):
            cols = np.flatnonzero(lam_vec == lv)
            D3[u][:, cols] = np.linalg.solve(G + lv * np.eye(d_phi), RHS[:, cols])
    from sklearn.covariance import ledoit_wolf_shrinkage
    resid3 = R3[F_raw.tr].copy()
    sub_m = F_raw.subj[F_raw.tr]
    phi_m = Phi3[F_raw.tr]
    for u in range(F_raw.n_subj):
        mu = sub_m == u
        if mu.any():
            resid3[mu] -= phi_m[mu] @ D3[u]
    resid3 = rec_detrend_np(resid3, F_raw.pos[F_raw.tr], F_raw.rec_id[F_raw.tr], F_raw.n_rec)
    sd0 = resid3.std(0) + 1e-12
    Rn = resid3 / sd0
    corr0 = (Rn.T @ Rn) / len(resid3)
    sh0 = float(ledoit_wolf_shrinkage(Rn[:: max(1, len(Rn) // 50000)], assume_centered=True))
    C0_reg = (1.0 - sh0) * corr0 + sh0 * np.eye(d_eeg)
    c_stack = np.empty((F_raw.n_subj, d_eeg, d_eeg), np.float64)
    inv_sd = np.empty((F_raw.n_subj, d_eeg), np.float64)
    for u in range(F_raw.n_subj):
        ru = resid3[sub_m == u]
        nu = len(ru)
        sdu_e = ru.std(0) + 1e-12
        beta, alpha = nu / (nu + 2000.0), nu / (nu + 20000.0)
        inv_sd[u] = 1.0 / ((1.0 - beta) * sd0 + beta * sdu_e)
        rnu = ru / sdu_e
        c_stack[u] = (1.0 - alpha) * C0_reg + alpha * ((rnu.T @ rnu) / max(nu, 1))
    with torch.no_grad():
        P_c = torch.linalg.inv(torch.from_numpy(c_stack).to(DEV)).cpu().numpy()
    P3_u = (P_c * inv_sd[:, :, None]) * inv_sd[:, None, :]
    sc3 = score_detrend_stream(F_raw, H3, nw, W3, D3, P3_u, meta, by_group)
    rows3 = scores_to_rows("S3_nopos_detrend", sc3, stratum)
    all_rows.extend(rows3)
    df3 = pd.DataFrame(rows3)
    print(f"  [{'S3_nopos_detrend':24s}] real={df3.groupby('sid')['real'].mean().mean():.4f} "
          f"near={df3.groupby('sid')['near'].mean().mean():.4f} "
          f"ctrl_b={df3.groupby('sid')['near:ctrl_b'].mean().mean():.4f} ({time.time()-t1:.1f}s)", flush=True)

    # S4: Equal-input dual-tower contrastive baseline
    t1 = time.time()
    sc4 = train_and_score_dual_tower(F_raw, X_full, nw, meta, by_group, seed=0)
    rows4 = scores_to_rows("S4_reverse_contrastive", sc4, stratum)
    all_rows.extend(rows4)
    df4 = pd.DataFrame(rows4)
    print(f"  [{'S4_reverse_contrastive':24s}] real={df4.groupby('sid')['real'].mean().mean():.4f} "
          f"near={df4.groupby('sid')['near'].mean().mean():.4f} "
          f"ctrl_b={df4.groupby('sid')['near:ctrl_b'].mean().mean():.4f} ({time.time()-t1:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows)
    df.to_pickle(OUT / "per_recording.pkl")

    sents = sorted(df["sid"].unique())
    reader = lambda r: r.split(":")[0].split("_")[0] + "_" + r.split(":")[0].split("_")[-1]
    cb = Crossed(sents, sorted(df["rec"].map(reader).unique()))
    piv = {m: g.reset_index(drop=True) for m, g in df.groupby("method")}
    Xm = lambda m, c: cb.matrix(piv[m], c)

    methods = [
        "S0_base", "S1_full_oculomotor", "S2a_surface_only", "S2b_context_raw",
        "S2c_context_orth", "S2d_pure_ctx_x_pure_eeg", "S3_nopos_detrend", "S4_reverse_contrastive",
    ]
    res = {
        "minutes": round((time.time() - t0) / 60.0, 2),
        "oculomotor_n_cols": F_ocu.n_nuis_cols,
        "oculomotor_r2": F_ocu.r2,
        "arms": {},
    }
    for m in methods:
        res["arms"][m] = {
            "real": cb.stat([(1, Xm(m, "real"))]),
            "near": cb.stat([(1, Xm(m, "near"))]),
            "real_minus_near": cb.stat([(1, Xm(m, "real@near")), (-1, Xm(m, "near"))]),
            "near_ctrl_b": cb.stat([(1, Xm(m, "near:ctrl_b"))]),
            "donor_ctrl_b": cb.stat([(1, Xm(m, "donor:ctrl_b"))]),
            "mask_b_near": cb.stat([(1, Xm(m, "near:real_drop")), (-1, Xm(m, "near:ctrl_b"))]),
            "mask_b_donor": cb.stat([(1, Xm(m, "donor:real_drop")), (-1, Xm(m, "donor:ctrl_b"))]),
            "mask_a_near": cb.stat([(1, Xm(m, "near:real_a")), (-1, Xm(m, "near:ctrl_a"))]),
            "top1": float(piv[m].groupby("sid")["top1"].mean().mean()),
        }
    for m in methods[1:]:
        res[f"diff:{m}-S0_base"] = cb.stat([(1, Xm(m, "real")), (-1, Xm("S0_base", "real"))])

    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("\n==================== METHODOLOGICAL STRESS-TEST SUMMARY ====================", flush=True)
    for m in methods:
        a = res["arms"][m]
        print(
            f"  {m:24s} | Real={a['real']['est']:.4f} [{a['real']['ci_crossed'][0]:.3f},{a['real']['ci_crossed'][1]:.3f}] "
            f"| Near={a['near']['est']:.4f} | R-N={a['real_minus_near']['est']:+.4f} "
            f"| ctrl_b={a['near_ctrl_b']['est']:.4f} | MaskB={a['mask_b_near']['est']:+.4f} | Top1={100*a['top1']:.1f}%",
            flush=True,
        )
    print(f"Done in {res['minutes']:.2f} min -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
