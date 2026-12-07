"""Round-4 dev-only breakthroughs on top of Round-3 TRACE-AH (strictly excludes locked test set).

Tests 4 mathematically grounded, zero-shortcut hypotheses on Fold 0:
  A. Within-recording centring alignment across the entire pipeline:
       - Within-recording centred residuals for Ledoit-Wolf precision P
       - Within-recording centred Ridge D_u
       - Within-recording centred MSE loss in Stage 1 & Stage 2
       - Within-recording centred PCA basis V (removes between-sentence drift from PC selection!)
  B. Hierarchical subject precision P_u (shrunk per-subject variance & correlation toward population C_0)
     + Block-specific closed-form ridge lambdas (lam_frp, lam_bt, lam_bf) + Empirical-Bayes variance-weighted ridge
  C. Joint modality dimensions, band_diff (TRT - FFD), capacity (d_phi, win, drop, p_frp, alpha_mse)
  D. Diverse shortcut-free text encoders (MLP, ResMLP, Multi-scale 1D-CNN, BiGRU-64, lightweight Transformer)
     + Multi-seed + multi-arch + full-coverage upgraded Band/FRP fusion on Fold 0.

All models preserve exact linear-in-centred-EEG scoring:
  S(c) = sum_{i in F} phi_i(c)^T (W_0 + D_u) P_u (y_{u,i} - ybar_u)
guaranteeing exact cancellation of recording offsets and near ~= 0.500.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as nnF
from sklearn.covariance import ledoit_wolf_shrinkage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studyA/scripts"), str(ROOT / "scripts"), str(ROOT)]
from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore  # noqa: E402
from opt_trace import build_text_inputs, load_dev  # noqa: E402
from opt_ah3 import corr_lw_precision, fuse_weighted  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "dev_opt_ah4"
DEV = torch.device("cuda:0")


# ------------------------------------------------------------------------------------ fast recording centring
def rec_center_np(X: np.ndarray, rec_ids: np.ndarray, n_rec: int) -> np.ndarray:
    """Subtract within-recording mean from X [N, D] using vectorized bincount/add.at."""
    cnt = np.bincount(rec_ids, minlength=n_rec).astype(np.float64)
    sums = np.zeros((n_rec, X.shape[1]), np.float64)
    np.add.at(sums, rec_ids, X)
    means = sums / np.maximum(cnt[:, None], 1.0)
    return X - means[rec_ids]


def signal_matrix_v4(name, rows, arrays):
    if name == "band_diff":
        xt = np.log(np.clip(arrays["band_trt"][rows].astype(np.float32), 1e-4, None))
        xf = np.log(np.clip(arrays["band_ffd"][rows].astype(np.float32), 1e-4, None))
        return xt - xf
    return signal_matrix(name, rows, arrays)


def signal_ok_v4(name, words, arrays):
    if name == "band_diff":
        return signal_ok("band", words, arrays) & signal_ok("band_ffd", words, arrays)
    return signal_ok(name, words, arrays)


class Fold4:
    """Dev-only fold data with optional within-recording centred PCA basis and block metadata."""

    def __init__(self, fold, signal, spec, p_scale, words, arrays, reg, rec_pca=False):
        dev = reg[reg["split"] == "dev"]
        self.eval_sids = set(dev.loc[dev["fold"] == fold, "sid"].astype(int))
        self.train_sids = set(dev["sid"].astype(int)) - self.eval_sids
        assert not (self.train_sids & self.eval_sids)
        w = words
        subjs = sorted(w["subject"].unique())
        smap = {s: i for i, s in enumerate(subjs)}
        subj_all = w["subject"].map(smap).to_numpy()
        is_tr = w["sid"].isin(self.train_sids).to_numpy()

        if signal == "joint":
            ok = np.ones(len(w), bool)
            for nm in spec:
                ok &= signal_ok_v4(nm, w, arrays)
        else:
            ok = signal_ok_v4(signal, w, arrays)

        self.wo = w[ok].reset_index(drop=True)
        self.tr = is_tr[ok]
        self.subj = subj_all[ok].astype(np.int64)
        self.n_subj = len(subjs)
        self.sid = self.wo["sid"].to_numpy(np.int64)
        self.pos = self.wo["word_pos"].to_numpy(np.int64)

        # Integer recording IDs for fast vectorized within-recording centring
        rec_codes, _ = pd.factorize(self.wo["rec"], sort=False)
        self.rec_id = rec_codes.astype(np.int64)
        self.n_rec = int(self.rec_id.max()) + 1

        rows = w["row"].to_numpy()[ok]
        tr = self.tr
        tr_rec_codes, _ = pd.factorize(self.wo.loc[tr, "rec"], sort=False)
        tr_rec_id = tr_rec_codes.astype(np.int64)
        n_tr_rec = int(tr_rec_id.max()) + 1

        def make_y(Z, k, p):
            if k is None or k >= Z.shape[1]:
                Y = Z.astype(np.float32)
            else:
                Ztr = Z[tr].astype(np.float64)
                if rec_pca:
                    # Compute PCA basis strictly on within-recording centred training EEG!
                    Zfit = rec_center_np(Ztr, tr_rec_id, n_tr_rec)
                    zm = Ztr.mean(0)
                    _, _, vt = np.linalg.svd(Zfit[:: max(1, len(Zfit) // 30000)], full_matrices=False)
                    del Zfit
                else:
                    zm = Ztr.mean(0)
                    _, _, vt = np.linalg.svd(Ztr[:: max(1, len(Ztr) // 30000)] - zm, full_matrices=False)
                del Ztr
                V = vt[:k].T.astype(np.float32)
                Y = np.empty((len(Z), k), np.float32)
                zm32 = zm.astype(np.float32)
                for b in range(0, len(Z), 50000):
                    Y[b:b + 50000] = (Z[b:b + 50000] - zm32) @ V
            # Scale using training std (within-rec std if rec_pca else raw std)
            if rec_pca:
                sd = rec_center_np(Y[tr].astype(np.float64), tr_rec_id, n_tr_rec).std(0).astype(np.float32) + 1e-9
            else:
                sd = Y[tr].std(0) + 1e-9
            if p == 0.0:
                return (Y / (sd.mean() + 1e-9)).astype(np.float32)
            return (Y / (sd ** p) / (sd ** (1 - p)).mean()).astype(np.float32)

        self.blocks = {}
        if signal == "joint":
            parts = []
            off = 0
            for nm, (k, ps) in spec.items():
                Z = subject_zscore(signal_matrix_v4(nm, rows, arrays), self.subj, tr)
                yk = make_y(Z, k, ps)
                self.blocks[nm] = (off, off + yk.shape[1])
                off += yk.shape[1]
                parts.append(yk)
                del Z
            self.Y = np.concatenate(parts, axis=1)
        else:
            Z = subject_zscore(signal_matrix_v4(signal, rows, arrays), self.subj, tr)
            self.Y = make_y(Z, spec, p_scale)
            self.blocks[signal] = (0, self.Y.shape[1])
            del Z

        self.pools = make_pools(reg)
        self.n_words = dict(zip(reg["sid"].astype(int), reg["n_words"].astype(int)))

        ev_all = w[~is_tr]
        meta = ev_all.groupby("rec").agg(sid=("sid", "first"), subject=("subject", "first"),
                                         file=("file", "first"), sent_idx=("sent_idx", "first"))
        meta["subj_id"] = meta["subject"].map(smap).astype(int)
        self.meta = meta
        self.near = {}
        for _, g in meta.groupby("file"):
            g = g.sort_values("sent_idx")
            for rec, r in g.iterrows():
                c = g[g["sid"] != r["sid"]]
                self.near[rec] = (c["sent_idx"] - r["sent_idx"]).abs().idxmin() if len(c) else None

        ev_ok = self.wo[~self.tr]
        self.ev_rows = {rec: np.asarray(ix) for rec, ix in ev_ok.groupby("rec").groups.items()}
        self.tr_rows = {rec: np.asarray(ix) for rec, ix in self.wo[self.tr].groupby("rec").groups.items()}


import pandas as pd  # noqa: E402


# ------------------------------------------------------------------------------------ encoders
class Enc4(nn.Module):
    def __init__(self, d_in, d_eeg, d_phi=64, hidden=256, win=3, kind="mlp", drop=0.1):
        super().__init__()
        self.win, self.kind = win, kind
        if kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(win * d_in, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, d_phi),
            )
        elif kind == "resmlp":
            self.in_proj = nn.Sequential(nn.Linear(win * d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
            self.blk1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
                                      nn.Linear(hidden, hidden), nn.Dropout(drop))
            self.blk2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
                                      nn.Linear(hidden, hidden), nn.Dropout(drop))
            self.out_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, d_phi))
        elif kind == "cnn":
            # Multi-scale local 1D-CNN (k=3 + k=5) with residual & LayerNorm
            self.in_proj = nn.Linear(d_in, hidden)
            self.c3 = nn.Conv1d(hidden, hidden // 2, kernel_size=3, padding=1)
            self.c5 = nn.Conv1d(hidden, hidden // 2, kernel_size=5, padding=2)
            self.ln1 = nn.LayerNorm(hidden)
            self.ffn = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop),
                                     nn.Linear(hidden, hidden), nn.Dropout(drop))
            self.ln2 = nn.LayerNorm(hidden)
            self.c3b = nn.Conv1d(hidden, hidden, kernel_size=3, padding=1)
            self.drop = nn.Dropout(drop)
            self.out_proj = nn.Linear(hidden, d_phi)
        elif kind == "gru":
            self.gru = nn.GRU(d_in, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
            self.net = nn.Sequential(nn.LayerNorm(hidden), nn.Dropout(drop), nn.Linear(hidden, d_phi))
        elif kind == "transformer":
            # Lightweight 2-layer Transformer with local window conv stem + sinusoidal pos
            self.stem = nn.Sequential(nn.Linear(win * d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop))
            layer = nn.TransformerEncoderLayer(
                d_model=hidden, nhead=4, dim_feedforward=hidden * 2,
                dropout=drop, activation="gelu", batch_first=True, norm_first=True,
            )
            self.tr = nn.TransformerEncoder(layer, num_layers=2)
            self.out_proj = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, d_phi))
        else:
            raise ValueError(kind)
        self.readout = nn.Linear(d_phi, d_eeg)

    def _window(self, U):
        B, L, D = U.shape
        r = self.win // 2
        pad = torch.zeros(B, r, D, device=U.device, dtype=U.dtype)
        Up = torch.cat([pad, U, pad], dim=1)
        return torch.cat([Up[:, k:k + L] for k in range(self.win)], dim=-1)

    def phi(self, U, lens):
        mask = (torch.arange(U.shape[1], device=U.device)[None] < lens[:, None]).float()
        if self.kind == "mlp":
            return self.net(self._window(U))
        if self.kind == "resmlp":
            h = self.in_proj(self._window(U))
            h = h + self.blk1(h)
            h = h + self.blk2(h)
            return self.out_proj(h)
        if self.kind == "cnn":
            h = self.in_proj(U) * mask[..., None]
            ht = h.transpose(1, 2)
            c = torch.cat([self.c3(ht), self.c5(ht)], dim=1).transpose(1, 2)
            h = self.ln1(h + self.drop(nnF.gelu(c))) * mask[..., None]
            h = self.ln2(h + self.ffn(h)) * mask[..., None]
            c2 = self.c3b(h.transpose(1, 2)).transpose(1, 2)
            h = h + self.drop(nnF.gelu(c2))
            return self.out_proj(h)
        if self.kind == "gru":
            pk = nn.utils.rnn.pack_padded_sequence(U, lens.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=U.shape[1])
            return self.net(h)
        if self.kind == "transformer":
            B, L, _ = U.shape
            h = self.stem(self._window(U))
            # Sinusoidal positional encoding
            pos = torch.arange(L, device=U.device, dtype=U.dtype)[:, None]
            div = torch.exp(torch.arange(0, h.shape[-1], 2, device=U.device, dtype=U.dtype) * (-math.log(10000.0) / h.shape[-1]))
            pe = torch.zeros(L, h.shape[-1], device=U.device, dtype=U.dtype)
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            h = h + 0.1 * pe[None]
            pad_mask = torch.arange(L, device=U.device)[None] >= lens[:, None]
            h = self.tr(h, src_key_padding_mask=pad_mask)
            return self.out_proj(h)

    def forward(self, U, lens):
        return self.readout(self.phi(U, lens))


# ------------------------------------------------------------------------------------ hierarchical Ridge + Precision P_u
def fit_ridge_v4(F: Fold4, H, W0, b0, mask, *, lam=300.0, block_lams=None,
                 rec_ridge=False, rec_P=False, sub_var_beta=0.0, sub_corr_alpha=0.0,
                 eb_var_ridge=False):
    """Fit subject readout D_u and pooled or hierarchical subject precision P_u.

    Returns D [n_subj, d_phi, d_eeg], P_u [n_subj, d_eeg, d_eeg] (or [d_eeg, d_eeg] if pooled), info dict.
    """
    Phi = H[F.sid, F.pos]
    Y64 = F.Y.astype(np.float64)
    R = Y64 - (Phi @ W0 + b0)
    d_phi, d_eeg = W0.shape

    # Per-column ridge lambda vector [d_eeg]
    lam_vec = np.full(d_eeg, float(lam), np.float64)
    if block_lams is not None:
        for nm, (a, b) in F.blocks.items():
            if nm in block_lams:
                lam_vec[a:b] = float(block_lams[nm])

    # Optionally pre-centre Phi and R within each recording!
    if rec_ridge:
        Phi_fit = rec_center_np(Phi, F.rec_id, F.n_rec)
        R_fit = rec_center_np(R, F.rec_id, F.n_rec)
    else:
        Phi_fit, R_fit = Phi, R

    D = np.zeros((F.n_subj, d_phi, d_eeg), np.float64)
    C = np.zeros((F.n_subj, d_eeg), np.float64)

    # First pass (or only pass) ridge solve
    unique_lams = np.unique(lam_vec)
    for u in range(F.n_subj):
        r = mask & (F.subj == u)
        if rec_ridge:
            Pc, Rc = Phi_fit[r], R_fit[r]
        else:
            pm, rm = Phi_fit[r].mean(0), R_fit[r].mean(0)
            Pc, Rc = Phi_fit[r] - pm, R_fit[r] - rm
        G = Pc.T @ Pc
        RHS = Pc.T @ Rc
        if not eb_var_ridge and len(unique_lams) <= 4:
            for lv in unique_lams:
                cols = np.flatnonzero(lam_vec == lv)
                D[u][:, cols] = np.linalg.solve(G + lv * np.eye(d_phi), RHS[:, cols])
        else:
            # Eigendecomposition of G [d_phi x d_phi] allows arbitrary per-column lambda in O(d_phi^2 d_eeg)!
            eigvals, Q = np.linalg.eigh(G)
            eigvals = np.maximum(eigvals, 0.0)
            QtR = Q.T @ RHS                                          # [d_phi, d_eeg]
            if eb_var_ridge:
                # Estimate per-subject per-column residual variance from baseline R_fit[r]
                su2 = R_fit[r].var(0) + 1e-6
                su2 = su2 / (su2.mean() + 1e-9)
                lv_col = lam_vec * su2
            else:
                lv_col = lam_vec
            D[u] = Q @ (QtR / (eigvals[:, None] + lv_col[None, :]))
        if not rec_ridge:
            C[u] = rm - pm @ D[u]

    # Compute residuals on mask
    resid = R[mask].copy()
    sub_m = F.subj[mask]
    phi_m = Phi[mask]
    for u in range(F.n_subj):
        mu = sub_m == u
        if mu.any():
            resid[mu] = resid[mu] - phi_m[mu] @ D[u] - C[u]
    if rec_P:
        rec_m = F.rec_id[mask]
        resid = rec_center_np(resid, rec_m, F.n_rec)
    else:
        resid = resid - resid.mean(0)

    # Pooled correlation-LW precision
    n, D_dim = resid.shape
    sd0 = resid.std(0) + 1e-12
    Rn = resid / sd0
    corr0 = (Rn.T @ Rn) / n
    sh0 = float(ledoit_wolf_shrinkage(Rn[:: max(1, n // 50000)], assume_centered=True))
    C0_reg = (1.0 - sh0) * corr0 + sh0 * np.eye(D_dim)

    if sub_var_beta == 0.0 and sub_corr_alpha == 0.0:
        P_corr0 = np.linalg.inv(C0_reg)
        inv_sd0 = 1.0 / sd0
        P_pool = (P_corr0 * inv_sd0[:, None]) * inv_sd0[None, :]
        return D, P_pool, {"sh0": round(sh0, 4)}

    # Hierarchical subject precision P_u!
    P_u = np.empty((F.n_subj, D_dim, D_dim), np.float64)
    P_corr0 = np.linalg.inv(C0_reg) if sub_corr_alpha == 0.0 else None
    for u in range(F.n_subj):
        mu = sub_m == u
        ru = resid[mu]
        sdu_emp = ru.std(0) + 1e-12
        # Shrink log-std or std toward sd0
        sdu = (1.0 - sub_var_beta) * sd0 + sub_var_beta * sdu_emp
        inv_sdu = 1.0 / sdu
        if sub_corr_alpha == 0.0:
            P_u[u] = (P_corr0 * inv_sdu[:, None]) * inv_sdu[None, :]
        else:
            rnu = ru / sdu_emp
            cu = (rnu.T @ rnu) / max(len(ru), 1)
            c_hier = (1.0 - sub_corr_alpha) * C0_reg + sub_corr_alpha * cu
            P_cu = np.linalg.inv(c_hier)
            P_u[u] = (P_cu * inv_sdu[:, None]) * inv_sdu[None, :]
    return D, P_u, {"sh0": round(sh0, 4)}


def score_v4(F: Fold4, H, nw, W0, D, P):
    """Score evaluation recordings using pooled P [D, D] or subject-specific P_u [n_subj, D, D]."""
    d_phi = W0.shape[0]
    W_u = W0[None] + D
    A_all = np.zeros((len(F.wo), d_phi), np.float64)
    is_per_subj = (P.ndim == 3)
    for u in range(F.n_subj):
        m = (~F.tr) & (F.subj == u)
        if m.any():
            Pu = P[u] if is_per_subj else P
            A_all[m] = F.Y[m].astype(np.float64) @ Pu @ W_u[u].T

    def ev(rec, n_max=None):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        p = F.pos[ix]
        if n_max is not None:
            ix, p = ix[p < n_max], p[p < n_max]
        a = A_all[ix]
        return p, (a - a.mean(0)) if len(ix) else a

    res, nras, nears = [], [], []
    for rec, m in F.meta.iterrows():
        q = int(m["sid"])
        pool = F.pools[q]
        if len(pool) < 2:
            continue
        TC = H[pool, :nw[q]]
        ti = int(np.flatnonzero(pool == q)[0])
        p, a = ev(rec)
        sr = np.einsum("kmd,md->k", TC[:, p], a) if len(p) else np.zeros(len(pool))
        rk = 1 + np.sum(sr > sr[ti]) + (np.sum(sr == sr[ti]) - 1) / 2
        nras.append((len(pool) - rk) / (len(pool) - 1))
        item = {"rec": rec, "subject": m["subject"], "sid": q, "pool": pool, "true_idx": ti, "real": sr}
        nb = F.near.get(rec)
        if nb is not None:
            pn, an = ev(nb, n_max=F.n_words[q])
            sn = np.einsum("kmd,md->k", TC[:, pn], an) if len(pn) else np.zeros(len(pool))
            rkn = 1 + np.sum(sn > sn[ti]) + (np.sum(sn == sn[ti]) - 1) / 2
            nears.append((len(pool) - rkn) / (len(pool) - 1))
            item["near"] = sn
        res.append(item)
    return res, float(np.mean(nras)), float(np.mean(nears))


# ------------------------------------------------------------------------------------ encoder training
def train_enc_v4(F: Fold4, X_text, nw, *, d_phi=64, hidden=256, win=3, kind="mlp", drop=0.1,
                 alpha_mse=1.0, con_lr=1e-3, rec_mse=False, rec_P0=False, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_eeg = F.Y.shape[1]
    X_g = torch.from_numpy(X_text).to(DEV)
    lens_g = torch.from_numpy(nw.astype(np.int64)).to(DEV)
    enc = Enc4(X_text.shape[2], d_eeg, d_phi=d_phi, hidden=hidden, win=win, kind=kind, drop=drop).to(DEV)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())
    tr_idx = np.flatnonzero(F.tr)
    is_val = np.isin(F.sid[tr_idx], list(val_s))
    fit_i, val_i = tr_idx[~is_val], tr_idx[is_val]
    Yg = torch.from_numpy(F.Y).to(DEV)
    sg, pg = torch.from_numpy(F.sid).to(DEV), torch.from_numpy(F.pos).to(DEV)
    vi = torch.from_numpy(val_i).to(DEV)

    # Pre-group training recordings for fast within-recording centred MSE if rec_mse=True
    if rec_mse:
        Y_tr_c = rec_center_np(F.Y.astype(np.float64), F.rec_id, F.n_rec).astype(np.float32)
        Yg_c = torch.from_numpy(Y_tr_c).to(DEV)
        # Map each recording to its word indices for mini-batching by recording
        fit_rec_ix, val_rec_ix = [], []
        for rec, ix in F.tr_rows.items():
            if len(ix) < 2:
                continue
            q = int(F.sid[ix[0]])
            (val_rec_ix if q in val_s else fit_rec_ix).append(ix)

        def pack_rec_batches(rec_list, max_words=4096):
            order = rng.permutation(len(rec_list))
            batches, cur, cur_n = [], [], 0
            for k in order:
                ix = rec_list[k]
                if cur and cur_n + len(ix) > max_words:
                    batches.append(cur)
                    cur, cur_n = [], 0
                cur.append(ix)
                cur_n += len(ix)
            if cur:
                batches.append(cur)
            out = []
            for b in batches:
                cat = np.concatenate(b)
                gid = np.concatenate([np.full(len(ix), j, np.int64) for j, ix in enumerate(b)])
                cnt = np.array([len(ix) for ix in b], np.float32)
                out.append((torch.from_numpy(cat).to(DEV), torch.from_numpy(gid).to(DEV),
                            torch.from_numpy(cnt).to(DEV), len(b)))
            return out

        va_rec_batches = pack_rec_batches(val_rec_ix, max_words=8192)

        def rec_mse_loss(batch_tuple, out=None):
            ix_t, gid_t, cnt_t, B = batch_tuple
            pred = (enc(X_g, lens_g) if out is None else out)[sg[ix_t], pg[ix_t]]
            sums = torch.zeros((B, d_eeg), device=DEV, dtype=pred.dtype)
            sums.index_add_(0, gid_t, pred)
            means = sums / cnt_t[:, None]
            pred_c = pred - means[gid_t]
            return ((pred_c - Yg_c[ix_t]) ** 2).mean()

    def run_loop(step_batches, val_loss, params, lr, max_ep=40, patience=3):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        best, bad, state, extra = np.inf, 0, None, None
        enc_ids = {id(q) for q in enc.parameters()}
        ext_p = [p for p in params if id(p) not in enc_ids]
        for ep in range(max_ep):
            enc.train()
            for batch in step_batches():
                opt.zero_grad()
                loss = batch()
                loss.backward()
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
            if bad >= patience:
                break
        enc.load_state_dict(state)
        for p, v in zip(ext_p, extra):
            p.data.copy_(v)
        return best, ep + 1

    t0 = time.time()
    if rec_mse:
        run_loop(lambda: [lambda b=b: rec_mse_loss(b) for b in pack_rec_batches(fit_rec_ix)],
                 lambda: sum(rec_mse_loss(b) * len(b[0]) for b in va_rec_batches) / sum(len(b[0]) for b in va_rec_batches),
                 list(enc.parameters()), lr=1e-3)
    else:
        mse = lambda ix: ((enc(X_g, lens_g)[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()
        run_loop(lambda: [lambda b=b: mse(perm[b:b + 4096])
                          for perm in [torch.from_numpy(rng.permutation(fit_i)).to(DEV)]
                          for b in range(0, len(perm), 4096)],
                 lambda: mse(vi), list(enc.parameters()), lr=1e-3)

    enc.eval()
    with torch.no_grad():
        pred0 = enc(X_g, lens_g)[sg[tr_idx], pg[tr_idx]].cpu().numpy()
    res0 = (F.Y[tr_idx] - pred0).astype(np.float64)
    if rec_P0:
        res0 = rec_center_np(res0, F.rec_id[tr_idx], F.n_rec)
    P0, sh0 = corr_lw_precision(res0)

    # Contrastive stage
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
        Ev[i, F.pos[ix]] = a - a.mean(0)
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

    if rec_mse:
        fit_rec_pool = fit_rec_ix

    def con_step(c):
        out = enc(X_g, lens_g)
        loss = ce_base(c, out)
        if alpha_mse > 0:
            if rec_mse:
                sel = [fit_rec_pool[j] for j in rng.choice(len(fit_rec_pool), min(256, len(fit_rec_pool)), replace=False)]
                cat = np.concatenate(sel)
                gid = np.concatenate([np.full(len(ix), j, np.int64) for j, ix in enumerate(sel)])
                cnt = np.array([len(ix) for ix in sel], np.float32)
                bt = (torch.from_numpy(cat).to(DEV), torch.from_numpy(gid).to(DEV), torch.from_numpy(cnt).to(DEV), len(sel))
                loss = loss + alpha_mse * rec_mse_loss(bt, out=out)
            else:
                ix = torch.from_numpy(rng.choice(fit_i, 4096, replace=False)).to(DEV)
                loss = loss + alpha_mse * ((out[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()
        return loss

    vce, epc = run_loop(lambda: [lambda c=c: con_step(c) for c in chunks(rng.permutation(tr_ids))],
                        lambda: sum(ce_base(c) * len(c) for c in va_chunks) / sum(len(c) for c in va_chunks),
                        list(enc.parameters()) + [logtau], lr=con_lr)
    enc.eval()
    with torch.no_grad():
        H = enc.phi(X_g, lens_g).double().cpu().numpy()
    W0 = enc.readout.weight.detach().double().cpu().numpy().T
    b0 = enc.readout.bias.detach().double().cpu().numpy()
    return H, W0, b0, {"sec": round(time.time() - t0, 1), "sh0": round(sh0, 4), "val_ce": round(vce, 4), "ep": epc}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words, arrays, reg, t, hid12, hid20 = load_dev()
    fcache = {}

    def gfold(sig, spec, p=0.0, rec_pca=False):
        key = (sig, str(spec), p, rec_pca)
        if key not in fcache:
            fcache[key] = Fold4(0, sig, spec, p, words, arrays, reg, rec_pca=rec_pca)
        return fcache[key]

    spec0 = {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}
    F_raw = gfold("joint", spec0, 0.0, rec_pca=False)
    X, nw = build_text_inputs(reg, t, hid12, hid20, F_raw.train_sids, rich=False)
    all_out = {}

    # ============================================================ A: Within-recording centring alignment
    print("\n=== A: Within-Recording Centring Alignment (J_384_128_64_p64, lam=300, seed=0) ===", flush=True)
    # Train standard encoder once on F_raw
    H_raw, W0_raw, b0_raw, inf_raw = train_enc_v4(F_raw, X, nw, d_phi=64, hidden=256, rec_mse=False, rec_P0=False, seed=0)
    for tag, rr, rp in (("A0_ref", False, False), ("A1_rec_P", False, True), ("A2_rec_ridge_P", True, True)):
        D, P, pinf = fit_ridge_v4(F_raw, H_raw, W0_raw, b0_raw, F_raw.tr, lam=300.0, rec_ridge=rr, rec_P=rp)
        _, nra, near = score_v4(F_raw, H_raw, nw, W0_raw, D, P)
        all_out[tag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "sh": pinf["sh0"]}
        print(f"  {tag:18s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} | sh={pinf['sh0']:.4f}", flush=True)

    # A3: rec_mse + rec_P0 on F_raw
    H_a3, W0_a3, b0_a3, inf_a3 = train_enc_v4(F_raw, X, nw, d_phi=64, hidden=256, rec_mse=True, rec_P0=True, seed=0)
    D, P, pinf = fit_ridge_v4(F_raw, H_a3, W0_a3, b0_a3, F_raw.tr, lam=300.0, rec_ridge=True, rec_P=True)
    _, nra, near = score_v4(F_raw, H_a3, nw, W0_a3, D, P)
    all_out["A3_rec_mse_ridge_P"] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "train": inf_a3, "sh": pinf["sh0"]}
    print(f"  {'A3_rec_mse_ridge_P':18s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} | sh={pinf['sh0']:.4f} ({inf_a3['sec']}s)", flush=True)

    # A4 & A5: Within-recording centred PCA!
    F_rpca = gfold("joint", spec0, 0.0, rec_pca=True)
    H_a4, W0_a4, b0_a4, inf_a4 = train_enc_v4(F_rpca, X, nw, d_phi=64, hidden=256, rec_mse=False, rec_P0=True, seed=0)
    D, P, pinf = fit_ridge_v4(F_rpca, H_a4, W0_a4, b0_a4, F_rpca.tr, lam=300.0, rec_ridge=True, rec_P=True)
    _, nra, near = score_v4(F_rpca, H_a4, nw, W0_a4, D, P)
    all_out["A4_rec_pca_ridge_P"] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "train": inf_a4, "sh": pinf["sh0"]}
    print(f"  {'A4_rec_pca_ridge_P':18s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} | sh={pinf['sh0']:.4f} ({inf_a4['sec']}s)", flush=True)

    H_a5, W0_a5, b0_a5, inf_a5 = train_enc_v4(F_rpca, X, nw, d_phi=64, hidden=256, rec_mse=True, rec_P0=True, seed=0)
    D, P, pinf = fit_ridge_v4(F_rpca, H_a5, W0_a5, b0_a5, F_rpca.tr, lam=300.0, rec_ridge=True, rec_P=True)
    _, nra, near = score_v4(F_rpca, H_a5, nw, W0_a5, D, P)
    all_out["A5_rec_all"] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "train": inf_a5, "sh": pinf["sh0"]}
    print(f"  {'A5_rec_all':18s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} | sh={pinf['sh0']:.4f} ({inf_a5['sec']}s)", flush=True)

    # Also test rec-alignment on standalone BAND and FRP!
    for s_tag, sig, k, p, lam in (("band64", "band", 64, 1.0, 300.0), ("band128", "band", 128, 1.0, 300.0), ("frp384", "frp", 384, 0.5, 100.0)):
        Fs = gfold(sig, k, p, rec_pca=True)
        Hs, W0s, b0s, infs = train_enc_v4(Fs, X, nw, d_phi=64, hidden=256, rec_mse=True, rec_P0=True, seed=0)
        Ds, Ps, pinfs = fit_ridge_v4(Fs, Hs, W0s, b0s, Fs.tr, lam=lam, rec_ridge=True, rec_P=True)
        _, nra, near = score_v4(Fs, Hs, nw, W0s, Ds, Ps)
        all_out[f"A_single_{s_tag}_rec_all"] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "sh": pinfs["sh0"]}
        print(f"  single {s_tag:8s} rec_all: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} | sh={pinfs['sh0']:.4f}", flush=True)

    # Pick winning A setup for Block B!
    a_cands = [
        ("A0_ref", F_raw, H_raw, W0_raw, b0_raw, False, False, False, False),
        ("A1_rec_P", F_raw, H_raw, W0_raw, b0_raw, False, False, False, True),
        ("A2_rec_ridge_P", F_raw, H_raw, W0_raw, b0_raw, False, False, True, True),
        ("A3_rec_mse_ridge_P", F_raw, H_a3, W0_a3, b0_a3, False, True, True, True),
        ("A4_rec_pca_ridge_P", F_rpca, H_a4, W0_a4, b0_a4, True, False, True, True),
        ("A5_rec_all", F_rpca, H_a5, W0_a5, b0_a5, True, True, True, True),
    ]
    best_a = max(a_cands, key=lambda c: all_out[c[0]]["nra"])
    a_name, F_best, H_best, W0_best, b0_best, use_rpca, use_rmse, use_rridge, use_rP = best_a
    print(f"  >>> Best Block A: {a_name} (NRA={all_out[a_name]['nra']:.5f})", flush=True)

    # ============================================================ B: Block-lambda + Hierarchical Subject Precision P_u
    print("\n=== B: Block-Specific Ridge Lambda + Hierarchical Subject Precision P_u ===", flush=True)
    b_out = {}
    for ltag, blam, eb in (
        ("lam_100", {"frp": 100, "band": 100, "band_ffd": 100}, False),
        ("lam_200", {"frp": 200, "band": 200, "band_ffd": 200}, False),
        ("lam_300", {"frp": 300, "band": 300, "band_ffd": 300}, False),
        ("lam_500", {"frp": 500, "band": 500, "band_ffd": 500}, False),
        ("lam_150_300_300", {"frp": 150, "band": 300, "band_ffd": 300}, False),
        ("lam_200_500_500", {"frp": 200, "band": 500, "band_ffd": 500}, False),
        ("lam_300_600_600", {"frp": 300, "band": 600, "band_ffd": 600}, False),
        ("lam_300_eb", {"frp": 300, "band": 300, "band_ffd": 300}, True),
    ):
        D, P, _ = fit_ridge_v4(F_best, H_best, W0_best, b0_best, F_best.tr,
                               block_lams=blam, rec_ridge=use_rridge, rec_P=use_rP, eb_var_ridge=eb)
        _, nra, near = score_v4(F_best, H_best, nw, W0_best, D, P)
        b_out[ltag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5)}
        print(f"  {ltag:20s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

    best_ltag = max(b_out, key=lambda k: b_out[k]["nra"])
    lmap = {
        "lam_100": ({"frp": 100, "band": 100, "band_ffd": 100}, False),
        "lam_200": ({"frp": 200, "band": 200, "band_ffd": 200}, False),
        "lam_300": ({"frp": 300, "band": 300, "band_ffd": 300}, False),
        "lam_500": ({"frp": 500, "band": 500, "band_ffd": 500}, False),
        "lam_150_300_300": ({"frp": 150, "band": 300, "band_ffd": 300}, False),
        "lam_200_500_500": ({"frp": 200, "band": 500, "band_ffd": 500}, False),
        "lam_300_600_600": ({"frp": 300, "band": 600, "band_ffd": 600}, False),
        "lam_300_eb": ({"frp": 300, "band": 300, "band_ffd": 300}, True),
    }
    best_blam, best_eb = lmap[best_ltag]
    print(f"  >>> Best Ridge: {best_ltag} ({b_out[best_ltag]['nra']:.5f})", flush=True)

    p_out = {}
    for ptag, beta, alpha in (
        ("P_pool", 0.0, 0.0),
        ("P_var025", 0.25, 0.0),
        ("P_var050", 0.50, 0.0),
        ("P_var075", 0.75, 0.0),
        ("P_var100", 1.00, 0.0),
        ("P_v075_c010", 0.75, 0.10),
        ("P_v075_c020", 0.75, 0.20),
        ("P_v075_c035", 0.75, 0.35),
        ("P_v100_c020", 1.00, 0.20),
        ("P_v100_c035", 1.00, 0.35),
        ("P_v100_c050", 1.00, 0.50),
    ):
        D, P, _ = fit_ridge_v4(F_best, H_best, W0_best, b0_best, F_best.tr,
                               block_lams=best_blam, rec_ridge=use_rridge, rec_P=use_rP,
                               sub_var_beta=beta, sub_corr_alpha=alpha, eb_var_ridge=best_eb)
        _, nra, near = score_v4(F_best, H_best, nw, W0_best, D, P)
        p_out[ptag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5)}
        print(f"  {ptag:16s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)
    all_out["B_ridge"] = b_out
    all_out["B_prec"] = p_out

    pmap = {
        "P_pool": (0.0, 0.0), "P_var025": (0.25, 0.0), "P_var050": (0.50, 0.0),
        "P_var075": (0.75, 0.0), "P_var100": (1.00, 0.0),
        "P_v075_c010": (0.75, 0.10), "P_v075_c020": (0.75, 0.20), "P_v075_c035": (0.75, 0.35),
        "P_v100_c020": (1.00, 0.20), "P_v100_c035": (1.00, 0.35), "P_v100_c050": (1.00, 0.50),
    }
    best_ptag = max(p_out, key=lambda k: p_out[k]["nra"])
    best_beta, best_alpha = pmap[best_ptag]
    print(f"  >>> Best Precision: {best_ptag} (beta={best_beta}, alpha={best_alpha}, NRA={p_out[best_ptag]['nra']:.5f})", flush=True)

    # ============================================================ C: Modality dims, band_diff, capacity sweep
    print("\n=== C: Modality Dims, band_diff & Capacity Sweep (using best A+B) ===", flush=True)
    c_out = {}
    c_specs = [
        ("dim_384_128_128", {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (128, 1.0)}, 64, 256, 3, 0.10, 1.0),
        ("dim_384_192_96", {"frp": (384, 0.5), "band": (192, 1.0), "band_ffd": (96, 1.0)}, 64, 256, 3, 0.10, 1.0),
        ("dim_320_128_64", {"frp": (320, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 64, 256, 3, 0.10, 1.0),
        ("dim_448_128_96", {"frp": (448, 0.5), "band": (128, 1.0), "band_ffd": (96, 1.0)}, 64, 256, 3, 0.10, 1.0),
        ("dim_384_128_64_diff64", {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0), "band_diff": (64, 1.0)}, 64, 256, 3, 0.10, 1.0),
        ("pfrp_04", {"frp": (384, 0.4), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 64, 256, 3, 0.10, 1.0),
        ("pfrp_06", {"frp": (384, 0.6), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 64, 256, 3, 0.10, 1.0),
        ("dphi_48", spec0, 48, 256, 3, 0.10, 1.0),
        ("dphi_96", spec0, 96, 256, 3, 0.10, 1.0),
        ("hid_384_d015", spec0, 64, 384, 3, 0.15, 1.0),
        ("drop_020", spec0, 64, 256, 3, 0.20, 1.0),
        ("amse_05", spec0, 64, 256, 3, 0.10, 0.5),
        ("amse_20", spec0, 64, 256, 3, 0.10, 2.0),
        ("win_5", spec0, 64, 256, 5, 0.15, 1.0),
    ]
    for tag, sp, d_phi, hid, win, drop, amse in c_specs:
        Fc = gfold("joint", sp, 0.0, rec_pca=use_rpca)
        Hc, W0c, b0c, infc = train_enc_v4(Fc, X, nw, d_phi=d_phi, hidden=hid, win=win, kind="mlp",
                                          drop=drop, alpha_mse=amse, rec_mse=use_rmse, rec_P0=use_rP, seed=0)
        blam_c = {**best_blam, "band_diff": best_blam.get("band_ffd", 300)}
        Dc, Pc, _ = fit_ridge_v4(Fc, Hc, W0c, b0c, Fc.tr, block_lams=blam_c,
                                 rec_ridge=use_rridge, rec_P=use_rP,
                                 sub_var_beta=best_beta, sub_corr_alpha=best_alpha, eb_var_ridge=best_eb)
        _, nra, near = score_v4(Fc, Hc, nw, W0c, Dc, Pc)
        c_out[tag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "sec": infc["sec"]}
        print(f"  {tag:24s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} ({infc['sec']}s)", flush=True)
    all_out["C_sweep"] = c_out

    # ============================================================ D: Diverse shortcut-free encoders + Multi-seed Ensemble
    print("\n=== D: Diverse Text Encoders + Multi-seed Ensemble (Fold 0) ===", flush=True)
    # Pick best joint spec from C (default spec0 if none beat p_out[best_ptag])
    best_dim_tag = max(["dim_384_128_128", "dim_384_192_96", "dim_320_128_64", "dim_448_128_96", "dim_384_128_64_diff64"],
                       key=lambda k: c_out[k]["nra"])
    dim_map = {t_: sp for t_, sp, *_ in c_specs[:5]}
    if c_out[best_dim_tag]["nra"] > p_out[best_ptag]["nra"] + 0.0005:
        win_spec = dim_map[best_dim_tag]
        print(f"  Using upgraded joint spec: {best_dim_tag} ({c_out[best_dim_tag]['nra']:.5f})", flush=True)
    else:
        win_spec = spec0
        print(f"  Keeping spec0: {spec0}", flush=True)
    F_win = gfold("joint", win_spec, 0.0, rec_pca=use_rpca)
    blam_win = {**best_blam, "band_diff": best_blam.get("band_ffd", 300)}

    d_arch = {}
    arch_res = {}
    for atag, kind, win, hid, drop in (
        ("mlp_w3", "mlp", 3, 256, 0.10),
        ("resmlp_w3", "resmlp", 3, 256, 0.15),
        ("resmlp_w5", "resmlp", 5, 256, 0.15),
        ("cnn_ms", "cnn", 3, 256, 0.15),
        ("gru_64", "gru", 3, 256, 0.20),
        ("trans_2L", "transformer", 3, 128, 0.20),
    ):
        Ha, W0a, b0a, infa = train_enc_v4(F_win, X, nw, d_phi=64, hidden=hid, win=win, kind=kind,
                                          drop=drop, rec_mse=use_rmse, rec_P0=use_rP, seed=0)
        Da, Pa, _ = fit_ridge_v4(F_win, Ha, W0a, b0a, F_win.tr, block_lams=blam_win,
                                 rec_ridge=use_rridge, rec_P=use_rP,
                                 sub_var_beta=best_beta, sub_corr_alpha=best_alpha, eb_var_ridge=best_eb)
        ra, nra, near = score_v4(F_win, Ha, nw, W0a, Da, Pa)
        d_arch[atag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "sec": infa["sec"]}
        arch_res[atag] = ra
        print(f"  arch {atag:12s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} ({infa['sec']}s)", flush=True)
    all_out["D_archs"] = d_arch

    # Multi-seed ensemble: 5 seeds MLP + 5 seeds ResMLP + 3 seeds CNN + 3 seeds BiGRU + upgraded standalone Band & FRP!
    ens = {}
    ens["mlp_s0"] = arch_res["mlp_w3"]
    ens["resmlp_s0"] = arch_res["resmlp_w3"]
    ens["cnn_s0"] = arch_res["cnn_ms"]
    ens["gru_s0"] = arch_res["gru_64"]
    for s in range(1, 5):
        Hs, W0s, b0s, _ = train_enc_v4(F_win, X, nw, d_phi=64, hidden=256, win=3, kind="mlp",
                                       drop=0.10, rec_mse=use_rmse, rec_P0=use_rP, seed=s)
        Ds, Ps, _ = fit_ridge_v4(F_win, Hs, W0s, b0s, F_win.tr, block_lams=blam_win,
                                 rec_ridge=use_rridge, rec_P=use_rP,
                                 sub_var_beta=best_beta, sub_corr_alpha=best_alpha, eb_var_ridge=best_eb)
        ens[f"mlp_s{s}"], nra, near = score_v4(F_win, Hs, nw, W0s, Ds, Ps)
        print(f"  mlp seed {s}:    NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)
    for s in range(1, 5):
        Hs, W0s, b0s, _ = train_enc_v4(F_win, X, nw, d_phi=64, hidden=256, win=3, kind="resmlp",
                                       drop=0.15, rec_mse=use_rmse, rec_P0=use_rP, seed=s)
        Ds, Ps, _ = fit_ridge_v4(F_win, Hs, W0s, b0s, F_win.tr, block_lams=blam_win,
                                 rec_ridge=use_rridge, rec_P=use_rP,
                                 sub_var_beta=best_beta, sub_corr_alpha=best_alpha, eb_var_ridge=best_eb)
        ens[f"resmlp_s{s}"], nra, near = score_v4(F_win, Hs, nw, W0s, Ds, Ps)
        print(f"  resmlp seed {s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)
    for s in range(1, 3):
        Hs, W0s, b0s, _ = train_enc_v4(F_win, X, nw, d_phi=64, hidden=256, win=3, kind="cnn",
                                       drop=0.15, rec_mse=use_rmse, rec_P0=use_rP, seed=s)
        Ds, Ps, _ = fit_ridge_v4(F_win, Hs, W0s, b0s, F_win.tr, block_lams=blam_win,
                                 rec_ridge=use_rridge, rec_P=use_rP,
                                 sub_var_beta=best_beta, sub_corr_alpha=best_alpha, eb_var_ridge=best_eb)
        ens[f"cnn_s{s}"], nra, near = score_v4(F_win, Hs, nw, W0s, Ds, Ps)
        print(f"  cnn seed {s}:    NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

    # Full-coverage upgraded Band (rec_pca + A+B) and standalone FRP (3 seeds each)
    F_band = gfold("band", 128, 1.0, rec_pca=use_rpca)
    F_frp = gfold("frp", 384, 0.5, rec_pca=use_rpca)
    band_res, frp_res = {}, {}
    for s in range(3):
        Hb, W0b, b0b, _ = train_enc_v4(F_band, X, nw, d_phi=64, hidden=256, kind="mlp",
                                       rec_mse=use_rmse, rec_P0=use_rP, seed=s)
        Db, Pb, _ = fit_ridge_v4(F_band, Hb, W0b, b0b, F_band.tr, lam=300.0,
                                 rec_ridge=use_rridge, rec_P=use_rP,
                                 sub_var_beta=best_beta, sub_corr_alpha=best_alpha)
        band_res[f"band_s{s}"], nra, near = score_v4(F_band, Hb, nw, W0b, Db, Pb)
        print(f"  band128 s{s}:    NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

        Hf, W0f, b0f, _ = train_enc_v4(F_frp, X, nw, d_phi=64, hidden=256, kind="mlp",
                                       rec_mse=use_rmse, rec_P0=use_rP, seed=s)
        Df, Pf, _ = fit_ridge_v4(F_frp, Hf, W0f, b0f, F_frp.tr, lam=150.0,
                                 rec_ridge=use_rridge, rec_P=use_rP,
                                 sub_var_beta=best_beta, sub_corr_alpha=best_alpha)
        frp_res[f"frp_s{s}"], nra, near = score_v4(F_frp, Hf, nw, W0f, Df, Pf)
        print(f"  frp384 s{s}:     NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

    # Evaluate clean fusions
    mlp5 = {k: v for k, v in ens.items() if k.startswith("mlp_")}
    res5 = {k: v for k, v in ens.items() if k.startswith("resmlp_")}
    j_all = {k: v for k, v in ens.items() if not k.startswith("gru_")}
    fusions = {
        "J_5mlp": (mlp5, None),
        "J_5resmlp": (res5, None),
        "J_5mlp+5resmlp": ({**mlp5, **res5}, None),
        "J_5mlp+5resmlp+3cnn": (j_all, None),
        "J_all+gru+trans": ({**ens, "trans_s0": arch_res["trans_2L"]}, None),
        "J_ens + 3band128": (
            {**j_all, **band_res},
            {**{k: 1.0 / len(j_all) for k in j_all}, **{k: 0.35 / len(band_res) for k in band_res}},
        ),
        "J_ens + 3band128 + 3frp384": (
            {**j_all, **band_res, **frp_res},
            {**{k: 1.0 / len(j_all) for k in j_all},
             **{k: 0.35 / len(band_res) for k in band_res},
             **{k: 0.20 / len(frp_res) for k in frp_res}},
        ),
    }
    all_out["D_fusions"] = {}
    for fname, (sdict, wdict) in fusions.items():
        fnra, fnear = fuse_weighted(sdict, wdict)
        all_out["D_fusions"][fname] = {"nra": round(fnra, 5), "near": round(fnear, 5), "r_minus_n": round(fnra - fnear, 5)}
        print(f"  --> FUSE [{fname:28s}]: NRA={fnra:.5f} | near={fnear:.5f} | R-N={fnra - fnear:+.5f}", flush=True)

    (OUT / "fold0_results.json").write_text(json.dumps(all_out, indent=2))
    print("\n=== ROUND 4 DONE ===", flush=True)


if __name__ == "__main__":
    main()
