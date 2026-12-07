"""Round-5 focused refinement on Fold 0 (strictly dev-only, zero test access).

Builds on Round 4's massive ResMLP + Within-Recording Ridge/P + Hierarchical P_u breakthrough
(single-seed ResMLP hit 0.6321, 5-seed ResMLP hit 0.6433, fusion hit 0.6486 with near=0.502!).

Tests:
  A. ResMLP architecture & regularization refinement (dropout, weight_decay, LayerNorm on phi,
     n_blocks, hidden, d_phi, con_lr, win=3 vs win=5, multi-scale win=3+5)
  B. Ridge lambda & adaptive sample-size Empirical-Bayes P_u (n_u / (n_u + n_0), LOSO-ready!)
     evaluated specifically on the ResMLP bottleneck
  C. Upgraded standalone full-coverage Band64 (rec_all + ResMLP + P_u) & FRP384 (ResMLP + P_u)
  D. Clean, compact, paper-friendly ensemble comparison on Fold 0 before 5-fold CV.
"""
from __future__ import annotations

import json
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
from opt_trace import build_text_inputs, load_dev  # noqa: E402
from opt_ah3 import corr_lw_precision, fuse_weighted  # noqa: E402
from opt_ah4 import Fold4, rec_center_np, score_v4  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "dev_opt_ah5"
DEV = torch.device("cuda:0")


class ResEnc(nn.Module):
    def __init__(self, d_in, d_eeg, d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.15, ln_phi=False):
        super().__init__()
        self.win = win
        self.in_proj = nn.Sequential(
            nn.Linear(win * d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, hidden), nn.Dropout(drop),
            )
            for _ in range(n_blocks)
        ])
        out_layers = [nn.LayerNorm(hidden), nn.Linear(hidden, d_phi)]
        if ln_phi:
            out_layers.append(nn.LayerNorm(d_phi))
        self.out_proj = nn.Sequential(*out_layers)
        self.readout = nn.Linear(d_phi, d_eeg)

    def _window(self, U):
        B, L, D = U.shape
        r = self.win // 2
        pad = torch.zeros(B, r, D, device=U.device, dtype=U.dtype)
        Up = torch.cat([pad, U, pad], dim=1)
        return torch.cat([Up[:, k:k + L] for k in range(self.win)], dim=-1)

    def phi(self, U, lens):
        h = self.in_proj(self._window(U))
        for blk in self.blocks:
            h = h + blk(h)
        return self.out_proj(h)

    def forward(self, U, lens):
        return self.readout(self.phi(U, lens))


def train_res(F: Fold4, X_text, nw, *, d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.15,
              ln_phi=False, wd=1e-4, alpha_mse=1.0, con_lr=1e-3, patience=3,
              rec_mse=False, rec_P0=True, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_eeg = F.Y.shape[1]
    X_g = torch.from_numpy(X_text).to(DEV)
    lens_g = torch.from_numpy(nw.astype(np.int64)).to(DEV)
    enc = ResEnc(X_text.shape[2], d_eeg, d_phi=d_phi, hidden=hidden, win=win,
                 n_blocks=n_blocks, drop=drop, ln_phi=ln_phi).to(DEV)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())
    tr_idx = np.flatnonzero(F.tr)
    is_val = np.isin(F.sid[tr_idx], list(val_s))
    fit_i, val_i = tr_idx[~is_val], tr_idx[is_val]
    Yg = torch.from_numpy(F.Y).to(DEV)
    sg, pg = torch.from_numpy(F.sid).to(DEV), torch.from_numpy(F.pos).to(DEV)
    vi = torch.from_numpy(val_i).to(DEV)

    if rec_mse:
        Y_tr_c = rec_center_np(F.Y.astype(np.float64), F.rec_id, F.n_rec).astype(np.float32)
        Yg_c = torch.from_numpy(Y_tr_c).to(DEV)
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
            return (((pred - means[gid_t]) - Yg_c[ix_t]) ** 2).mean()

    def run_loop(step_batches, val_loss, params, lr, max_ep=40, pat=3):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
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
    if rec_mse:
        run_loop(lambda: [lambda b=b: rec_mse_loss(b) for b in pack_rec_batches(fit_rec_ix)],
                 lambda: sum(rec_mse_loss(b) * len(b[0]) for b in va_rec_batches) / sum(len(b[0]) for b in va_rec_batches),
                 list(enc.parameters()), lr=1e-3, pat=3)
    else:
        mse = lambda ix: ((enc(X_g, lens_g)[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()
        run_loop(lambda: [lambda b=b: mse(perm[b:b + 4096])
                          for perm in [torch.from_numpy(rng.permutation(fit_i)).to(DEV)]
                          for b in range(0, len(perm), 4096)],
                 lambda: mse(vi), list(enc.parameters()), lr=1e-3, pat=3)

    enc.eval()
    with torch.no_grad():
        pred0 = enc(X_g, lens_g)[sg[tr_idx], pg[tr_idx]].cpu().numpy()
    res0 = (F.Y[tr_idx] - pred0).astype(np.float64)
    if rec_P0:
        res0 = rec_center_np(res0, F.rec_id[tr_idx], F.n_rec)
    P0, sh0 = corr_lw_precision(res0)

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

    def con_step(c):
        out = enc(X_g, lens_g)
        loss = ce_base(c, out)
        if alpha_mse > 0:
            if rec_mse:
                sel = [fit_rec_ix[j] for j in rng.choice(len(fit_rec_ix), min(256, len(fit_rec_ix)), replace=False)]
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
                        list(enc.parameters()) + [logtau], lr=con_lr, pat=patience)
    enc.eval()
    with torch.no_grad():
        H = enc.phi(X_g, lens_g).double().cpu().numpy()
    W0 = enc.readout.weight.detach().double().cpu().numpy().T
    b0 = enc.readout.bias.detach().double().cpu().numpy()
    return H, W0, b0, {"sec": round(time.time() - t0, 1), "sh0": round(sh0, 4), "val_ce": round(vce, 4), "ep": epc}


def fit_ridge_eb(F: Fold4, H, W0, b0, mask, *, block_lams, sub_var_beta=0.75, sub_corr_alpha=0.20,
                 n0_var=None, n0_corr=None):
    """Within-recording centred Ridge D_u + Hierarchical Subject Precision P_u.
    If n0_var / n0_corr are set, uses adaptive Empirical-Bayes shrinkage n_u / (n_u + n0),
    which naturally reduces to pooled P_0 at n_u = 0 (unseen LOSO readers!)."""
    Phi = H[F.sid, F.pos]
    Y64 = F.Y.astype(np.float64)
    R = Y64 - (Phi @ W0 + b0)
    d_phi, d_eeg = W0.shape

    lam_vec = np.full(d_eeg, 300.0, np.float64)
    for nm, (a, b) in F.blocks.items():
        if nm in block_lams:
            lam_vec[a:b] = float(block_lams[nm])

    Phi_c = rec_center_np(Phi, F.rec_id, F.n_rec)
    R_c = rec_center_np(R, F.rec_id, F.n_rec)

    D = np.zeros((F.n_subj, d_phi, d_eeg), np.float64)
    unique_lams = np.unique(lam_vec)
    for u in range(F.n_subj):
        r = mask & (F.subj == u)
        Pc, Rc = Phi_c[r], R_c[r]
        G = Pc.T @ Pc
        RHS = Pc.T @ Rc
        for lv in unique_lams:
            cols = np.flatnonzero(lam_vec == lv)
            D[u][:, cols] = np.linalg.solve(G + lv * np.eye(d_phi), RHS[:, cols])

    resid = R[mask].copy()
    sub_m = F.subj[mask]
    phi_m = Phi[mask]
    for u in range(F.n_subj):
        mu = sub_m == u
        if mu.any():
            resid[mu] = resid[mu] - phi_m[mu] @ D[u]
    resid = rec_center_np(resid, F.rec_id[mask], F.n_rec)

    n, D_dim = resid.shape
    sd0 = resid.std(0) + 1e-12
    Rn = resid / sd0
    corr0 = (Rn.T @ Rn) / n
    sh0 = float(ledoit_wolf_shrinkage(Rn[:: max(1, n // 50000)], assume_centered=True))
    C0_reg = (1.0 - sh0) * corr0 + sh0 * np.eye(D_dim)

    P_u = np.empty((F.n_subj, D_dim, D_dim), np.float64)
    for u in range(F.n_subj):
        mu = sub_m == u
        ru = resid[mu]
        nu = len(ru)
        sdu_emp = ru.std(0) + 1e-12
        beta = (nu / (nu + n0_var)) if n0_var is not None else sub_var_beta
        alpha = (nu / (nu + n0_corr)) if n0_corr is not None else sub_corr_alpha
        sdu = (1.0 - beta) * sd0 + beta * sdu_emp
        inv_sdu = 1.0 / sdu
        rnu = ru / sdu_emp
        cu = (rnu.T @ rnu) / max(nu, 1)
        c_hier = (1.0 - alpha) * C0_reg + alpha * cu
        P_cu = np.linalg.inv(c_hier)
        P_u[u] = (P_cu * inv_sdu[:, None]) * inv_sdu[None, :]
    return D, P_u, {"sh0": round(sh0, 4)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words, arrays, reg, t, hid12, hid20 = load_dev()
    spec0 = {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}
    F_j = Fold4(0, "joint", spec0, 0.0, words, arrays, reg, rec_pca=False)
    X, nw = build_text_inputs(reg, t, hid12, hid20, F_j.train_sids, rich=False)
    blam0 = {"frp": 150, "band": 300, "band_ffd": 300}
    all_out = {}

    # ============================================================ A: ResMLP refinement
    print("\n=== A: ResMLP Refinement (Fold 0, seed=0) ===", flush=True)
    a_cfgs = [
        ("res_base_d015", dict(d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.15, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_lnphi", dict(d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.15, ln_phi=True, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_d020", dict(d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_d025", dict(d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.25, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_wd1e3", dict(d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-3, con_lr=1e-3, patience=3)),
        ("res_wd1e2", dict(d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-2, con_lr=1e-3, patience=3)),
        ("res_1blk", dict(d_phi=64, hidden=256, win=3, n_blocks=1, drop=0.15, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_3blk", dict(d_phi=64, hidden=256, win=3, n_blocks=3, drop=0.20, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_hid384", dict(d_phi=64, hidden=384, win=3, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_dphi96", dict(d_phi=96, hidden=256, win=3, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_lr5e4", dict(d_phi=64, hidden=256, win=3, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-4, con_lr=5e-4, patience=4)),
        ("res_w5_d020", dict(d_phi=64, hidden=256, win=5, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-4, con_lr=1e-3, patience=3)),
        ("res_w5_wd1e3", dict(d_phi=64, hidden=256, win=5, n_blocks=2, drop=0.20, ln_phi=False, wd=1e-3, con_lr=1e-3, patience=3)),
    ]
    a_out = {}
    cached_best = None
    for tag, kw in a_cfgs:
        H, W0, b0, inf = train_res(F_j, X, nw, seed=0, **kw)
        D, P, _ = fit_ridge_eb(F_j, H, W0, b0, F_j.tr, block_lams=blam0)
        _, nra, near = score_v4(F_j, H, nw, W0, D, P)
        a_out[tag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "train": inf}
        print(f"  {tag:16s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f} ({inf['sec']}s ep={inf['ep']})", flush=True)
        if cached_best is None or nra > cached_best[0]:
            cached_best = (nra, tag, kw, H, W0, b0)
    all_out["A_resmlp"] = a_out
    _, best_tag, best_kw, H_b, W0_b, b0_b = cached_best
    print(f"  >>> Best ResMLP: {best_tag} ({cached_best[0]:.5f})", flush=True)

    # ============================================================ B: Ridge & Adaptive EB P_u on ResMLP
    print("\n=== B: Ridge Lambda & Adaptive EB P_u (LOSO-compatible) on Best ResMLP ===", flush=True)
    b_out = {}
    for ltag, blam in (
        ("lam_100_200", {"frp": 100, "band": 200, "band_ffd": 200}),
        ("lam_150_300", {"frp": 150, "band": 300, "band_ffd": 300}),
        ("lam_250_400", {"frp": 250, "band": 400, "band_ffd": 400}),
        ("lam_300_500", {"frp": 300, "band": 500, "band_ffd": 500}),
        ("lam_400_600", {"frp": 400, "band": 600, "band_ffd": 600}),
        ("lam_500_800", {"frp": 500, "band": 800, "band_ffd": 800}),
    ):
        D, P, _ = fit_ridge_eb(F_j, H_b, W0_b, b0_b, F_j.tr, block_lams=blam)
        _, nra, near = score_v4(F_j, H_b, nw, W0_b, D, P)
        b_out[ltag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5)}
        print(f"  {ltag:16s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

    best_l = max(b_out, key=lambda k: b_out[k]["nra"])
    blam_map = {
        "lam_100_200": {"frp": 100, "band": 200, "band_ffd": 200},
        "lam_150_300": {"frp": 150, "band": 300, "band_ffd": 300},
        "lam_250_400": {"frp": 250, "band": 400, "band_ffd": 400},
        "lam_300_500": {"frp": 300, "band": 500, "band_ffd": 500},
        "lam_400_600": {"frp": 400, "band": 600, "band_ffd": 600},
        "lam_500_800": {"frp": 500, "band": 800, "band_ffd": 800},
    }
    win_blam = blam_map[best_l]

    p_out = {}
    for ptag, kw_p in (
        ("fix_b075_a020", dict(sub_var_beta=0.75, sub_corr_alpha=0.20)),
        ("fix_b075_a025", dict(sub_var_beta=0.75, sub_corr_alpha=0.25)),
        ("fix_b075_a030", dict(sub_var_beta=0.75, sub_corr_alpha=0.30)),
        ("eb_nv2000_nc20000", dict(n0_var=2000.0, n0_corr=20000.0)),
        ("eb_nv2000_nc15000", dict(n0_var=2000.0, n0_corr=15000.0)),
        ("eb_nv1500_nc25000", dict(n0_var=1500.0, n0_corr=25000.0)),
    ):
        D, P, _ = fit_ridge_eb(F_j, H_b, W0_b, b0_b, F_j.tr, block_lams=win_blam, **kw_p)
        _, nra, near = score_v4(F_j, H_b, nw, W0_b, D, P)
        p_out[ptag] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5)}
        print(f"  {ptag:20s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)
    all_out["B_ridge"] = b_out
    all_out["B_prec"] = p_out
    best_p_tag = max(p_out, key=lambda k: p_out[k]["nra"])
    pmap = {
        "fix_b075_a020": dict(sub_var_beta=0.75, sub_corr_alpha=0.20),
        "fix_b075_a025": dict(sub_var_beta=0.75, sub_corr_alpha=0.25),
        "fix_b075_a030": dict(sub_var_beta=0.75, sub_corr_alpha=0.30),
        "eb_nv2000_nc20000": dict(n0_var=2000.0, n0_corr=20000.0),
        "eb_nv2000_nc15000": dict(n0_var=2000.0, n0_corr=15000.0),
        "eb_nv1500_nc25000": dict(n0_var=1500.0, n0_corr=25000.0),
    }
    win_pkw = pmap[best_p_tag]
    print(f"  >>> Best Ridge+P: {best_l} + {best_p_tag} ({p_out[best_p_tag]['nra']:.5f})", flush=True)

    # ============================================================ C: Standalone full-coverage Band64 (rec_all) + FRP384 with ResMLP
    print("\n=== C: Upgraded Standalone Band64 (rec_all + ResMLP) & FRP384 (ResMLP) ===", flush=True)
    F_band = Fold4(0, "band", 64, 1.0, words, arrays, reg, rec_pca=True)
    F_frp = Fold4(0, "frp", 384, 0.5, words, arrays, reg, rec_pca=False)

    # Use clean w3 config (without win override)
    w3_kw = {k: v for k, v in best_kw.items() if k != "win"}
    w3_kw["win"] = 3
    w5_kw = {**w3_kw, "win": 5}

    band_res, frp_res = {}, {}
    for s in range(3):
        Hb, W0b, b0b, _ = train_res(F_band, X, nw, rec_mse=True, rec_P0=True, seed=s, **w3_kw)
        Db, Pb, _ = fit_ridge_eb(F_band, Hb, W0b, b0b, F_band.tr, block_lams={"band": 300}, **win_pkw)
        band_res[f"band_s{s}"], nra, near = score_v4(F_band, Hb, nw, W0b, Db, Pb)
        print(f"  band64_rec_all res s{s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

        Hf, W0f, b0f, _ = train_res(F_frp, X, nw, rec_mse=False, rec_P0=True, seed=s, **w3_kw)
        Df, Pf, _ = fit_ridge_eb(F_frp, Hf, W0f, b0f, F_frp.tr, block_lams={"frp": 150}, **win_pkw)
        frp_res[f"frp_s{s}"], nra, near = score_v4(F_frp, Hf, nw, W0f, Df, Pf)
        print(f"  frp384 res s{s}:        NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

    # ============================================================ D: Clean Compact Multi-Scale ResMLP Ensemble
    print("\n=== D: Clean Compact Multi-Scale ResMLP Ensemble (5×w3 + 5×w5 + 3×band64 + 3×frp384) ===", flush=True)
    w3_res, w5_res = {}, {}
    for s in range(5):
        H3, W3, b3, _ = train_res(F_j, X, nw, seed=s, **w3_kw)
        D3, P3, _ = fit_ridge_eb(F_j, H3, W3, b3, F_j.tr, block_lams=win_blam, **win_pkw)
        w3_res[f"w3_s{s}"], nra, near = score_v4(F_j, H3, nw, W3, D3, P3)
        print(f"  J_res_w3 s{s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

        H5, W5, b5, _ = train_res(F_j, X, nw, seed=s, **w5_kw)
        D5, P5, _ = fit_ridge_eb(F_j, H5, W5, b5, F_j.tr, block_lams=win_blam, **win_pkw)
        w5_res[f"w5_s{s}"], nra, near = score_v4(F_j, H5, nw, W5, D5, P5)
        print(f"  J_res_w5 s{s}: NRA={nra:.5f} | near={near:.5f} | R-N={nra - near:+.5f}", flush=True)

    j10 = {**w3_res, **w5_res}
    fusions = {
        "3x_band64_rec_all": (band_res, None),
        "3x_frp384_res": (frp_res, None),
        "5x_J_w3": (w3_res, None),
        "5x_J_w5": (w5_res, None),
        "10x_J_w3+w5": (j10, None),
        "10x_J + 3x_band64": (
            {**j10, **band_res},
            {**{k: 1.0 / 10 for k in j10}, **{k: 0.35 / 3 for k in band_res}},
        ),
        "10x_J + 3x_band64 + 3x_frp384": (
            {**j10, **band_res, **frp_res},
            {**{k: 1.0 / 10 for k in j10}, **{k: 0.35 / 3 for k in band_res}, **{k: 0.20 / 3 for k in frp_res}},
        ),
    }
    all_out["D_fusions"] = {}
    for fname, (sdict, wdict) in fusions.items():
        fnra, fnear = fuse_weighted(sdict, wdict)
        all_out["D_fusions"][fname] = {"nra": round(fnra, 5), "near": round(fnear, 5), "r_minus_n": round(fnra - fnear, 5)}
        print(f"  --> FUSE [{fname:30s}]: NRA={fnra:.5f} | near={fnear:.5f} | R-N={fnra - fnear:+.5f}", flush=True)

    (OUT / "fold0_results.json").write_text(json.dumps(all_out, indent=2))
    print("\n=== ROUND 5 DONE ===", flush=True)


if __name__ == "__main__":
    main()
