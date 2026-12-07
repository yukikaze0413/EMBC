"""Path-1 Dev-Only Probe: 100% Eye-Tracking-Free, Unsegmented Sentence EEG Decoding with Zero Shortcuts.

Uses ONLY the raw unsegmented sentence-level 128 Hz EEG in studyA/data/glim/{eeg.npy, meta.pkl}
(zero eye tracking, zero word segmentation), strictly restricted to split == 'dev' (Fold 0 eval,
Folds 1-4 train).

Tests whether our zero-shortcut within-recording centring + ResMLP + closed-form subject adaptation
(D_u, P_u) can extract genuine sentence-specific neural signal (R - N > 0, Near ~= 0.500, Perm ~= 0.500)
from completely unsegmented raw sentence EEG:

  E0_diag_nocenter : Fixed 32-bin 7-band power WITHOUT within-recording centring (reproduces slow-drift Near shortcut!)
  E1_grid32_band   : Fixed 32-bin 7-band log-power WITH within-recording centring (zero eye tracking, zero offset leak)
  E2_grid32_char   : Same 32-bin centred EEG, candidate text mapped along character-length proportional progress [0, 1]
  E3_grid32_joint  : Fixed 32-bin [7-band log-power + slow 1-15Hz ERP + band-temporal-diff] WITH within-rec centring
  E4_unifL_band    : Uniform L-slice (dividing [0, T] into L equal time slices, zero eye tracking) 7-band power + ResMLP
  E5_unifL_joint   : Uniform L-slice [7-band power + slow ERP] + ResMLP + 5-seed ensemble
  E6_fuse_noeye    : Multi-view eye-tracker-free fusion (E1 + E2 + E3 + E5)

All models evaluate Real NRA, Near (temporal neighbour recording), and Perm (within-recording
time-bin permutation) on the exact same length-matched pools as TRACE and GLIM.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal as sig
import torch
import torch.nn as nn
import torch.nn.functional as nnF
from sklearn.covariance import ledoit_wolf_shrinkage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studyA/scripts"), str(ROOT / "scripts"), str(ROOT)]
from e2t.decode import make_pools, subject_zscore  # noqa: E402
from e2t.features import text_feature_table  # noqa: E402
from opt_trace import build_text_inputs  # noqa: E402
from opt_ah3 import corr_lw_precision, fuse_weighted  # noqa: E402
from opt_ah4 import rec_center_np  # noqa: E402
from opt_ah5 import ResEnc  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "dev_opt_noeye"
DEV = torch.device("cuda:0")
FS = 128.0
BANDS = [(1.0, 4.0), (4.0, 8.0), (8.0, 10.5), (10.5, 13.0), (13.0, 20.0), (20.0, 30.0), (30.0, 48.0)]
M_GRID = 32


def extract_grid32_features(eeg_mm, meta_dev, cache_path: Path):
    """Extract eye-tracker-free fixed M=32 uniform relative-time bin features for all dev recordings.

    For each recording [T, 104] at 128 Hz:
      1. Compute 7-band instantaneous log-power via FFT bandpass + analytic Hilbert envelope (on GPU in batches!)
      2. Compute slow-wave (0.5-15 Hz) time-domain trajectory
      3. Pool (mean) into M=32 equal proportional time bins spanning [0, T].
    Returns:
      B32: [N_rec, 32, 7*104=728] float32 (7-band log-power)
      E32: [N_rec, 32, 2*104=208] float32 (slow-wave mean & RMS per bin)
    """
    if cache_path.exists():
        d = np.load(cache_path)
        return d["B32"], d["E32"]

    t0 = time.time()
    n_rec = len(meta_dev)
    idx_arr = meta_dev["eeg_index"].to_numpy()
    len_arr = meta_dev["eeg_len"].to_numpy()

    B32 = np.zeros((n_rec, M_GRID, len(BANDS) * 104), np.float32)
    E32 = np.zeros((n_rec, M_GRID, 2 * 104), np.float32)

    # Precompute FFT frequency masks for N_FFT = 1280 at 128 Hz
    n_fft = 1280
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / FS)
    band_masks = torch.tensor(
        np.stack([(freqs >= lo) & (freqs < hi) for lo, hi in BANDS], axis=0),
        dtype=torch.float32, device=DEV,
    )                                                                # [7, 641]
    slow_mask = torch.tensor(((freqs >= 0.5) & (freqs <= 15.0)), dtype=torch.float32, device=DEV)

    # Analytic signal multiplier on rfft -> full fft? Simpler & exact: FFT bandpass -> real squared smoothed power!
    # Or exact analytic signal on full FFT (1280 pts) so Hilbert envelope has zero phase ripple!
    freqs_full = np.fft.fftfreq(n_fft, d=1.0 / FS)
    # Analytic signal: keep positive freqs x2, DC/Nyquist x1, negative freqs x0
    h_mult = np.zeros(n_fft, np.float32)
    h_mult[0] = 1.0
    h_mult[1:n_fft // 2] = 2.0
    h_mult[n_fft // 2] = 1.0
    h_t = torch.from_numpy(h_mult).to(DEV)
    b_full = torch.tensor(
        np.stack([((np.abs(freqs_full) >= lo) & (np.abs(freqs_full) < hi)) for lo, hi in BANDS], axis=0),
        dtype=torch.float32, device=DEV,
    )                                                                # [7, 1280]
    s_full = torch.tensor(((np.abs(freqs_full) >= 0.5) & (np.abs(freqs_full) <= 15.0)), dtype=torch.float32, device=DEV)

    bs = 128
    with torch.no_grad():
        for start in range(0, n_rec, bs):
            end = min(n_rec, start + bs)
            cur_idx = idx_arr[start:end]
            cur_len = len_arr[start:end]
            xb = np.array(eeg_mm[cur_idx], dtype=np.float32)         # [B, 1280, 104]
            # Demean valid segment per channel before FFT to avoid step discontinuity at padding!
            for i, L in enumerate(cur_len):
                L = int(L)
                xb[i, :L] -= xb[i, :L].mean(0, keepdims=True)
                xb[i, L:] = 0.0
            xt = torch.from_numpy(xb).to(DEV)                        # [B, 1280, 104]
            Xf = torch.fft.fft(xt, dim=1)                            # [B, 1280, 104] complex

            # Slow wave (0.5-15 Hz real signal)
            xslow = torch.fft.ifft(Xf * s_full[None, :, None], dim=1).real  # [B, 1280, 104]

            # 7-band analytic envelope power [B, 7, 1280, 104]
            bp_all = []
            for bi in range(len(BANDS)):
                # Analytic signal for band bi
                xa = torch.fft.ifft(Xf * (b_full[bi] * h_t)[None, :, None], dim=1)
                pwr = (xa.real ** 2 + xa.imag ** 2)                  # [B, 1280, 104]
                bp_all.append(pwr)
            bp_t = torch.stack(bp_all, dim=1)                        # [B, 7, 1280, 104]

            # Pool each recording's valid [0:L] into M=32 uniform proportional bins!
            for i, L in enumerate(cur_len):
                L = int(L)
                edges = np.linspace(0, L, M_GRID + 1)
                b_out = torch.empty((M_GRID, len(BANDS), 104), device=DEV)
                e_out = torch.empty((M_GRID, 2, 104), device=DEV)
                for m in range(M_GRID):
                    a = int(np.floor(edges[m]))
                    b = max(a + 1, int(np.ceil(edges[m + 1])))
                    b = min(b, L)
                    a = min(a, b - 1)
                    b_out[m] = torch.log(bp_t[i, :, a:b].mean(dim=1).clamp_min(1e-6))
                    seg = xslow[i, a:b]
                    e_out[m, 0] = seg.mean(dim=0)
                    e_out[m, 1] = torch.log((seg ** 2).mean(dim=0).clamp_min(1e-6))
                B32[start + i] = b_out.reshape(M_GRID, -1).cpu().numpy()
                E32[start + i] = e_out.reshape(M_GRID, -1).cpu().numpy()

    np.savez(cache_path, B32=B32, E32=E32)
    print(f"Extracted M=32 eye-tracker-free features for {n_rec} dev recs in {time.time() - t0:.1f}s -> {cache_path}", flush=True)
    return B32, E32


def map_text_to_grid32(X_word, nw, reg, mode="uniform"):
    """Interpolate pure-text word features [N_sent, L_max, 15] onto fixed M=32 relative-time grid [N_sent, 32, 15].

    mode='uniform': words equally spaced across [0, 1]
    mode='char'   : word intervals proportional to (2 + word_char_len) — 100% pure text, zero eye tracking!
    """
    n_s, _, d = X_word.shape
    Xg = np.zeros((n_s, M_GRID, d), np.float32)
    grid_t = (np.arange(M_GRID) + 0.5) / M_GRID                      # bin centers in (0, 1)
    words_list = [json.loads(w) for w in reg["words_json"]]
    for s in range(n_s):
        L = int(nw[s])
        if L == 0:
            continue
        if mode == "uniform":
            centers = (np.arange(L) + 0.5) / L
        elif mode == "char":
            lens = np.array([2.0 + len(w) for w in words_list[s]], np.float64)
            cdf = np.cumsum(lens) / lens.sum()
            starts = np.r_[0.0, cdf[:-1]]
            centers = 0.5 * (starts + cdf)
        else:
            raise ValueError(mode)
        # Linear interpolation of each feature dimension along [0, 1]
        for k in range(d):
            Xg[s, :, k] = np.interp(grid_t, centers, X_word[s, :L, k])
    return Xg


class GridFold:
    """Dev-only Fold 0 for fixed M=32 unsegmented EEG grid."""

    def __init__(self, fold, meta_dev, Y_parts, specs, reg, rec_pca=True):
        dev_reg = reg[reg["split"] == "dev"]
        self.eval_sids = set(dev_reg.loc[dev_reg["fold"] == fold, "sid"].astype(int))
        self.train_sids = set(dev_reg["sid"].astype(int)) - self.eval_sids
        assert not (self.train_sids & self.eval_sids)

        self.meta = meta_dev.reset_index(drop=True)
        n_rec = len(self.meta)
        subjs = sorted(self.meta["subject"].unique())
        smap = {s: i for i, s in enumerate(subjs)}
        self.n_subj = len(subjs)
        self.rec_subj = self.meta["subject"].map(smap).to_numpy(np.int64)
        self.rec_sid = self.meta["sid"].to_numpy(np.int64)
        self.rec_tr = self.meta["sid"].isin(self.train_sids).to_numpy()

        # Flatten [N_rec, M=32, D] -> [N_rec*32, D] for unified subject_zscore, PCA, Ridge, P_u!
        self.rec_id = np.repeat(np.arange(n_rec, dtype=np.int64), M_GRID)
        self.n_rec = n_rec
        self.subj = np.repeat(self.rec_subj, M_GRID)
        self.sid = np.repeat(self.rec_sid, M_GRID)
        self.pos = np.tile(np.arange(M_GRID, dtype=np.int64), n_rec)
        self.tr = np.repeat(self.rec_tr, M_GRID)

        tr_rec_id = self.rec_id[self.tr]
        tr_rec_codes, _ = pd.factorize(tr_rec_id, sort=False)
        n_tr_rec = int(tr_rec_codes.max()) + 1

        blocks = {}
        parts = []
        off = 0
        for nm, (k, ps) in specs.items():
            raw = Y_parts[nm].reshape(n_rec * M_GRID, -1)
            Z = subject_zscore(raw, self.subj, self.tr)
            Ztr = Z[self.tr].astype(np.float64)
            zm = Ztr.mean(0)
            Zfit = rec_center_np(Ztr, tr_rec_codes, n_tr_rec) if rec_pca else (Ztr - zm)
            _, _, vt = np.linalg.svd(Zfit[:: max(1, len(Zfit) // 30000)], full_matrices=False)
            del Ztr, Zfit
            V = vt[:k].T.astype(np.float32)
            Y = (Z - zm.astype(np.float32)) @ V
            del Z
            sd = (rec_center_np(Y[self.tr].astype(np.float64), tr_rec_codes, n_tr_rec).std(0).astype(np.float32)
                  if rec_pca else Y[self.tr].std(0)) + 1e-9
            if ps == 0.0:
                Y = (Y / (sd.mean() + 1e-9)).astype(np.float32)
            else:
                Y = (Y / (sd ** ps) / (sd ** (1.0 - ps)).mean()).astype(np.float32)
            blocks[nm] = (off, off + Y.shape[1])
            off += Y.shape[1]
            parts.append(Y)
        self.Y = np.concatenate(parts, axis=1)
        self.blocks = blocks
        self.pools = make_pools(reg)

        # Build eval meta & temporal neighbour map strictly inside eval recs
        ev_df = self.meta[~self.rec_tr].copy()
        ev_df["orig_idx"] = np.flatnonzero(~self.rec_tr)
        self.ev_df = ev_df
        self.near = {}
        for _, g in ev_df.groupby("file"):
            g = g.sort_values("sent_idx")
            for idx, r in g.iterrows():
                c = g[g["sid"] != r["sid"]]
                self.near[int(r["orig_idx"])] = int(c.loc[(c["sent_idx"] - r["sent_idx"]).abs().idxmin(), "orig_idx"]) if len(c) else None

        self.tr_rec_indices = np.flatnonzero(self.rec_tr)


def train_grid_enc(F: GridFold, X_grid, *, d_phi=64, hidden=256, win=3, n_blocks=3, drop=0.20,
                   alpha_mse=1.0, rec_mse=True, center_ev=True, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_eeg = F.Y.shape[1]
    X_g = torch.from_numpy(X_grid).to(DEV)
    lens_g = torch.full((X_grid.shape[0],), M_GRID, dtype=torch.int64, device=DEV)
    enc = ResEnc(X_grid.shape[2], d_eeg, d_phi=d_phi, hidden=hidden, win=win, n_blocks=n_blocks, drop=drop).to(DEV)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())
    tr_recs = F.tr_rec_indices
    is_v_rec = np.isin(F.rec_sid[tr_recs], list(val_s))
    fit_recs, val_recs = tr_recs[~is_v_rec], tr_recs[is_v_rec]

    Y3 = F.Y.reshape(F.n_rec, M_GRID, d_eeg)
    Y3_t = torch.from_numpy(Y3).to(DEV)
    if rec_mse:
        Y3_c = Y3_t - Y3_t.mean(dim=1, keepdim=True)
    sid_rec_t = torch.from_numpy(F.rec_sid).to(DEV)

    def mse_recs(r_ids, out=None):
        rt = torch.as_tensor(r_ids, device=DEV)
        pred = (enc(X_g, lens_g) if out is None else out)[sid_rec_t[rt]]  # [B, 32, D]
        if rec_mse:
            return (((pred - pred.mean(dim=1, keepdim=True)) - Y3_c[rt]) ** 2).mean()
        return ((pred - Y3_t[rt]) ** 2).mean()

    def run_loop(step_batches, val_loss, params, lr, max_ep=40, pat=3):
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
            if bad >= pat:
                break
        enc.load_state_dict(state)
        for p, v in zip(ext_p, extra):
            p.data.copy_(v)
        return best, ep + 1

    t0 = time.time()
    run_loop(lambda: [lambda b=b: mse_recs(perm[b:b + 256])
                      for perm in [rng.permutation(fit_recs)]
                      for b in range(0, len(perm), 256)],
             lambda: mse_recs(val_recs), list(enc.parameters()), lr=1e-3, pat=3)

    enc.eval()
    with torch.no_grad():
        pred_all = enc(X_g, lens_g)[sid_rec_t[tr_recs]].cpu().numpy()   # [N_tr_rec, 32, D]
    res0 = (Y3[tr_recs] - pred_all).astype(np.float64)
    if center_ev:
        res0 = res0 - res0.mean(axis=1, keepdims=True)
    P0, sh0 = corr_lw_precision(res0.reshape(-1, d_eeg))

    # Build contrastive batches
    recs = []
    for r in tr_recs:
        q = int(F.rec_sid[r])
        cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids], dtype=np.int64)
        if len(cands) < 2:
            continue
        recs.append((q in val_s, int(r), cands, int(np.flatnonzero(cands == q)[0])))
    R_n, K_max = len(recs), max(len(r[2]) for r in recs)
    Ev = np.zeros((R_n, M_GRID, d_eeg), np.float32)
    CA = np.zeros((R_n, K_max), np.int64)
    MA = np.zeros((R_n, K_max), bool)
    for i, (_, r_id, cands, _) in enumerate(recs):
        a = Y3[r_id].astype(np.float64) @ P0
        Ev[i] = (a - a.mean(0)) if center_ev else a
        CA[i, :len(cands)] = cands
        MA[i, :len(cands)] = True
    EvA = torch.from_numpy(Ev).to(DEV)
    CA_g, MA_g = torch.from_numpy(CA).to(DEV), torch.from_numpy(MA).to(DEV)
    TA_g = torch.tensor([r[3] for r in recs], device=DEV)
    is_v = np.array([r[0] for r in recs])
    tr_ids = np.flatnonzero(~is_v)
    va_ids = np.flatnonzero(is_v)
    logtau = torch.zeros((), device=DEV, requires_grad=True)

    def ce_batch(idx, out=None):
        it = torch.as_tensor(idx, device=DEV)
        Kb = int(MA_g[it].sum(1).max())
        out = enc(X_g, lens_g) if out is None else out
        z = torch.einsum("bkmd,bmd->bk", out[CA_g[it, :Kb]], EvA[it]) * torch.exp(logtau).clamp(max=50.0)
        return nnF.cross_entropy(z.masked_fill(~MA_g[it, :Kb], -1e9), TA_g[it])

    def con_step(idx):
        out = enc(X_g, lens_g)
        loss = ce_batch(idx, out)
        if alpha_mse > 0:
            sel = rng.choice(fit_recs, min(256, len(fit_recs)), replace=False)
            loss = loss + alpha_mse * mse_recs(sel, out=out)
        return loss

    vce, epc = run_loop(
        lambda: [lambda b=b: con_step(perm[b:b + 128])
                 for perm in [rng.permutation(tr_ids)]
                 for b in range(0, len(perm), 128)],
        lambda: sum(ce_batch(va_ids[b:b + 256]) * len(va_ids[b:b + 256]) for b in range(0, len(va_ids), 256)) / len(va_ids),
        list(enc.parameters()) + [logtau], lr=1e-3, pat=3,
    )
    enc.eval()
    with torch.no_grad():
        H = enc.phi(X_g, lens_g).double().cpu().numpy()
    W0 = enc.readout.weight.detach().double().cpu().numpy().T
    b0 = enc.readout.bias.detach().double().cpu().numpy()
    return H, W0, b0, {"sec": round(time.time() - t0, 1), "sh0": round(sh0, 4), "val_ce": round(vce, 4), "ep": epc}


def fit_and_score_grid(F: GridFold, H, W0, b0, *, lam=400.0, center_mode=True, n0_var=2000.0, n0_corr=20000.0, seed=0):
    """Within-recording centred closed-form Ridge D_u + EB P_u + word/bin-centred scoring (Real, Near, Perm)."""
    d_phi, d_eeg = W0.shape
    Y3 = F.Y.reshape(F.n_rec, M_GRID, d_eeg).astype(np.float64)
    Phi3 = H[F.rec_sid]                                              # [N_rec, 32, d_phi]
    R3 = Y3 - (Phi3 @ W0 + b0)

    if center_mode:
        Phi_c = Phi3 - Phi3.mean(axis=1, keepdims=True)
        R_c = R3 - R3.mean(axis=1, keepdims=True)
    else:
        Phi_c = Phi3
        R_c = R3

    D = np.zeros((F.n_subj, d_phi, d_eeg), np.float64)
    C = np.zeros((F.n_subj, d_eeg), np.float64)
    eye = lam * np.eye(d_phi)
    for u in range(F.n_subj):
        m = F.rec_tr & (F.rec_subj == u)
        Pc = Phi_c[m].reshape(-1, d_phi)
        Rc = R_c[m].reshape(-1, d_eeg)
        if not center_mode:
            pm, rm = Pc.mean(0), Rc.mean(0)
            Pc, Rc = Pc - pm, Rc - rm
        D[u] = np.linalg.solve(Pc.T @ Pc + eye, Pc.T @ Rc)
        if not center_mode:
            C[u] = rm - pm @ D[u]

    # Residuals on train recs
    tr_m = F.rec_tr
    resid = R3[tr_m].copy()
    sub_tr = F.rec_subj[tr_m]
    phi_tr = Phi3[tr_m]
    for u in range(F.n_subj):
        mu = sub_tr == u
        if mu.any():
            resid[mu] = resid[mu] - phi_tr[mu] @ D[u] - C[u]
    if center_mode:
        resid = resid - resid.mean(axis=1, keepdims=True)
    res_flat = resid.reshape(-1, d_eeg)
    sub_flat = np.repeat(sub_tr, M_GRID)

    n, D_dim = res_flat.shape
    sd0 = res_flat.std(0) + 1e-12
    Rn = res_flat / sd0
    corr0 = (Rn.T @ Rn) / n
    sh0 = float(ledoit_wolf_shrinkage(Rn[:: max(1, n // 50000)], assume_centered=True))
    C0_reg = (1.0 - sh0) * corr0 + sh0 * np.eye(D_dim)

    c_stack = np.empty((F.n_subj, D_dim, D_dim), np.float64)
    inv_sd_stack = np.empty((F.n_subj, D_dim), np.float64)
    for u in range(F.n_subj):
        ru = res_flat[sub_flat == u]
        nu = len(ru)
        sdu_emp = ru.std(0) + 1e-12
        beta = nu / (nu + n0_var)
        alpha = nu / (nu + n0_corr)
        sdu = (1.0 - beta) * sd0 + beta * sdu_emp
        inv_sd_stack[u] = 1.0 / sdu
        rnu = ru / sdu_emp
        cu = (rnu.T @ rnu) / max(nu, 1)
        c_stack[u] = (1.0 - alpha) * C0_reg + alpha * cu
    with torch.no_grad():
        P_c = torch.linalg.inv(torch.from_numpy(c_stack).to(DEV)).cpu().numpy()
    P_u = (P_c * inv_sd_stack[:, :, None]) * inv_sd_stack[:, None, :]

    # Score eval recs
    W_u = W0[None] + D
    A3 = np.zeros((F.n_rec, M_GRID, d_phi), np.float64)
    for u in range(F.n_subj):
        m = (~F.rec_tr) & (F.rec_subj == u)
        if m.any():
            A3[m] = Y3[m] @ P_u[u] @ W_u[u].T

    rng = np.random.default_rng(seed)
    res, nras, nears, perms = [], [], [], []
    for _, row in F.ev_df.iterrows():
        r_idx = int(row["orig_idx"])
        q = int(row["sid"])
        pool = F.pools[q]
        if len(pool) < 2:
            continue
        TC = H[pool]                                                 # [K, 32, d_phi]
        ti = int(np.flatnonzero(pool == q)[0])
        a = A3[r_idx]
        ac = (a - a.mean(0)) if center_mode else a
        sr = np.einsum("kmd,md->k", TC, ac)
        rk = 1 + np.sum(sr > sr[ti]) + (np.sum(sr == sr[ti]) - 1) / 2
        nras.append((len(pool) - rk) / (len(pool) - 1))

        # Within-recording time-bin permutation control
        ap = ac[rng.permutation(M_GRID)]
        sp = np.einsum("kmd,md->k", TC, ap)
        rkp = 1 + np.sum(sp > sp[ti]) + (np.sum(sp == sp[ti]) - 1) / 2
        perms.append((len(pool) - rkp) / (len(pool) - 1))

        item = {"rec": row["rec"], "subject": row["subject"], "sid": q, "pool": pool, "true_idx": ti,
                "real": sr.astype(np.float32), "perm": sp.astype(np.float32)}
        nb = F.near.get(r_idx)
        if nb is not None:
            an = A3[nb]
            anc = (an - an.mean(0)) if center_mode else an
            sn = np.einsum("kmd,md->k", TC, anc)
            rkn = 1 + np.sum(sn > sn[ti]) + (np.sum(sn == sn[ti]) - 1) / 2
            nears.append((len(pool) - rkn) / (len(pool) - 1))
            item["near"] = sn.astype(np.float32)
        res.append(item)
    return res, float(np.mean(nras)), float(np.mean(nears)), float(np.mean(perms))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # Load ONLY dev split of raw unsegmented GLIM EEG!
    meta_all = pd.read_pickle(S / "data/glim/meta.pkl")
    meta_dev = meta_all[meta_all["split"] == "dev"].reset_index(drop=True)  # LOCKED TEST EXCLUDED!
    eeg_mm = np.load(S / "data/glim/eeg.npy", mmap_mode="r")
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)

    B32, E32 = extract_grid32_features(eeg_mm, meta_dev, OUT / "dev_grid32_feats.npz")
    Y_parts = {"band7": B32, "slow": E32}

    # Build text grids (strictly fit on fold-0 train_sids)
    dev_reg = reg[reg["split"] == "dev"]
    train_sids = set(dev_reg.loc[dev_reg["fold"] != 0, "sid"].astype(int))
    X_word, nw = build_text_inputs(reg, t, hid12, hid20, train_sids, rich=False)
    X_unif = map_text_to_grid32(X_word, nw, reg, mode="uniform")
    X_char = map_text_to_grid32(X_word, nw, reg, mode="char")

    all_out = {}
    saved = {}

    # E0: Diagnostic WITHOUT centring (demonstrates slow-drift Near shortcut on unsegmented EEG!)
    print("\n=== E0: Unsegmented EEG WITHOUT Centring (Shortcut Diagnostic) ===", flush=True)
    F_nc = GridFold(0, meta_dev, Y_parts, {"band7": (128, 1.0)}, reg, rec_pca=False)
    H, W0, b0, inf = train_grid_enc(F_nc, X_unif, rec_mse=False, center_ev=False, seed=0)
    res, nra, near, perm = fit_and_score_grid(F_nc, H, W0, b0, lam=300.0, center_mode=False)
    all_out["E0_no_center"] = {"nra": round(nra, 5), "near": round(near, 5), "perm": round(perm, 5), "r_minus_n": round(nra - near, 5), "train": inf}
    print(f"  E0_no_center      : Real={nra:.5f} | Near={near:.5f} | Perm={perm:.5f} | R-N={nra - near:+.5f} ({inf['sec']}s)", flush=True)

    # E1: Uniform 32-bin 7-band WITH within-recording centring (ZERO eye tracking, ZERO shortcut!)
    print("\n=== E1-E3: Eye-Tracker-Free Zero-Shortcut Grid-32 Models (Fold 0) ===", flush=True)
    F_b = GridFold(0, meta_dev, Y_parts, {"band7": (128, 1.0)}, reg, rec_pca=True)
    for tag, Xg, lam in (("E1_band128_unif", X_unif, 300.0), ("E2_band128_char", X_char, 300.0)):
        H, W0, b0, inf = train_grid_enc(F_b, Xg, rec_mse=True, center_ev=True, seed=0)
        res, nra, near, perm = fit_and_score_grid(F_b, H, W0, b0, lam=lam, center_mode=True)
        all_out[tag] = {"nra": round(nra, 5), "near": round(near, 5), "perm": round(perm, 5), "r_minus_n": round(nra - near, 5), "train": inf}
        saved[tag] = res
        print(f"  {tag:18s}: Real={nra:.5f} | Near={near:.5f} | Perm={perm:.5f} | R-N={nra - near:+.5f} ({inf['sec']}s)", flush=True)

    # E3: Joint [7-band (128) + slow ERP/RMS (96)] WITH within-recording centring
    F_j = GridFold(0, meta_dev, Y_parts, {"band7": (128, 1.0), "slow": (96, 0.5)}, reg, rec_pca=True)
    for tag, Xg, win in (
        ("E3_joint_unif_w3", X_unif, 3),
        ("E3_joint_char_w3", X_char, 3),
        ("E3_joint_char_w5", X_char, 5),
    ):
        H, W0, b0, inf = train_grid_enc(F_j, Xg, win=win, rec_mse=True, center_ev=True, seed=0)
        for lam in (150.0, 300.0, 600.0):
            res, nra, near, perm = fit_and_score_grid(F_j, H, W0, b0, lam=lam, center_mode=True)
            key = f"{tag}_l{int(lam)}"
            all_out[key] = {"nra": round(nra, 5), "near": round(near, 5), "perm": round(perm, 5), "r_minus_n": round(nra - near, 5)}
            if lam == 300.0:
                saved[tag] = res
            print(f"  {key:24s}: Real={nra:.5f} | Near={near:.5f} | Perm={perm:.5f} | R-N={nra - near:+.5f}", flush=True)

    # E4: Check 5-seed ensemble of best char-proportional eye-tracker-free joint model
    print("\n=== E4: 5-Seed Eye-Tracker-Free Zero-Shortcut Ensemble (Fold 0) ===", flush=True)
    ens_res = {}
    for s in range(5):
        H, W0, b0, inf = train_grid_enc(F_j, X_char, win=3, rec_mse=True, center_ev=True, seed=s)
        res, nra, near, perm = fit_and_score_grid(F_j, H, W0, b0, lam=300.0, center_mode=True, seed=s)
        ens_res[f"char_w3_s{s}"] = res
        print(f"  char_w3 s{s}: Real={nra:.5f} | Near={near:.5f} | Perm={perm:.5f} | R-N={nra - near:+.5f}", flush=True)
    for s in range(3):
        H, W0, b0, inf = train_grid_enc(F_j, X_unif, win=5, rec_mse=True, center_ev=True, seed=s)
        res, nra, near, perm = fit_and_score_grid(F_j, H, W0, b0, lam=300.0, center_mode=True, seed=10 + s)
        ens_res[f"unif_w5_s{s}"] = res
        print(f"  unif_w5 s{s}: Real={nra:.5f} | Near={near:.5f} | Perm={perm:.5f} | R-N={nra - near:+.5f}", flush=True)

    fnra, fnear = fuse_weighted(ens_res, None)
    all_out["E4_noeye_ens8"] = {"nra": round(fnra, 5), "near": round(fnear, 5), "r_minus_n": round(fnra - fnear, 5)}
    print(f"\n  --> FUSE [NoEye 8-model Zero-Shortcut]: Real={fnra:.5f} | Near={fnear:.5f} | R-N={fnra - fnear:+.5f}", flush=True)

    (OUT / "fold0_noeye_results.json").write_text(json.dumps(all_out, indent=2))
    print("\n=== NO-EYE PATH 1 PROBE DONE ===", flush=True)


if __name__ == "__main__":
    main()
