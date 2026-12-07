"""Round-3 dev-only breakthroughs on top of TRACE-AH (strictly excludes locked test set).

Builds on Round-2 winners:
  - FRP k=384 p=0.5 jumped to 0.5882 (R-N +0.0890 vs baseline +0.0775)
  - BAND k=64 p=1.0 lam=300 jumped to 0.5585 (R-N +0.0578)
  - Joint [FRP + band_trt + band_ffd] hit 0.6016 ALONE (already beating baseline AH fused 0.5979!)

Tests 5 surgical upgrades on Fold 0 (all strictly preserving word-centred zero-shortcut guarantees):
  A. Scale-invariant correlation-LW & diagonal-target covariance shrinkage P = ((1-a)*emp + a*diag(emp))^-1
  B. Properly-scaled Joint models (FRP p=0.5 + Band p=1.0 + Band_FFD p=1.0; sweep dims & d_phi & BiGRU)
  C. Expanded-negative contrastive loss (same-pool + cross-length valid sentences + shuffled-word hard negatives)
  D. Convex contrastive fine-tuning of subject readout D_u (phi & P frozen, honest early-stopping on val_s)
  E. Multi-view (joint + frp + band + band_ffd) + Multi-arch (MLP + BiGRU) + Multi-seed fusion on Fold 0
"""
from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as nnF
from sklearn.covariance import ledoit_wolf_shrinkage

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studyA/scripts"), str(ROOT / "scripts"), str(ROOT)]
from opt_trace import build_text_inputs, load_dev  # noqa: E402
from opt_ah2 import Enc2, Fold2, score_fast  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "dev_opt_ah3"
DEV = torch.device("cuda:0")


# ------------------------------------------------------------------------------------ precision estimators
def corr_lw_precision(R, alpha_override=None):
    """Scale-invariant Ledoit-Wolf shrinkage on the correlation matrix (shrinks toward diag(emp), NOT mu*I)."""
    R = R - R.mean(0)
    n, D = R.shape
    sd = R.std(0) + 1e-12
    Rn = R / sd
    corr = (Rn.T @ Rn) / n
    if alpha_override is None:
        sh = float(ledoit_wolf_shrinkage(Rn[:: max(1, n // 50000)], assume_centered=True))
    else:
        sh = float(alpha_override)
    C_reg = (1.0 - sh) * corr + sh * np.eye(D)
    P_corr = np.linalg.inv(C_reg)
    inv_sd = 1.0 / sd
    P = (P_corr * inv_sd[:, None]) * inv_sd[None, :]
    return P, sh


def fit_ridge_corr(F: Fold2, H, W0, b0, mask, lam=100.0, alpha_override=None):
    Phi = H[F.sid, F.pos]
    R = F.Y.astype(np.float64) - (Phi @ W0 + b0)
    d_phi, d_eeg = W0.shape
    D = np.zeros((F.n_subj, d_phi, d_eeg), np.float64)
    C = np.zeros((F.n_subj, d_eeg), np.float64)
    if lam is not None:
        eye = lam * np.eye(d_phi)
        for u in range(F.n_subj):
            r = mask & (F.subj == u)
            pm, rm = Phi[r].mean(0), R[r].mean(0)
            Pc, Rc = Phi[r] - pm, R[r] - rm
            D[u] = np.linalg.solve(Pc.T @ Pc + eye, Pc.T @ Rc)
            C[u] = rm - pm @ D[u]
    resid = R[mask].copy()
    sub_m = F.subj[mask]
    phi_m = Phi[mask]
    for u in range(F.n_subj):
        mu = sub_m == u
        if mu.any():
            resid[mu] = resid[mu] - phi_m[mu] @ D[u] - C[u]
    P, sh = corr_lw_precision(resid, alpha_override=alpha_override)
    return D, C, P, sh


# ------------------------------------------------------------------------------------ encoder training
def train_enc(F: Fold2, X_text, nw, *, d_phi=64, hidden=256, kind="mlp", drop=0.1,
              alpha_mse=1.0, con_lr=1e-3, extra_negs=0, hard_shuf=0, seed=0):
    """Train shared encoder (Stage 1 MSE + Stage 2 Contrastive+MSE with scale-invariant corr-LW P).
    Optionally expands contrastive negatives with cross-length valid training sentences and/or
    within-sentence shuffled-word hard negatives."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_eeg = F.Y.shape[1]
    X_g = torch.from_numpy(X_text).to(DEV)
    lens_g = torch.from_numpy(nw.astype(np.int64)).to(DEV)
    enc = Enc2(X_text.shape[2], d_eeg, d_phi=d_phi, hidden=hidden, win=3, kind=kind, drop=drop).to(DEV)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())
    tr_idx = np.flatnonzero(F.tr)
    is_val = np.isin(F.sid[tr_idx], list(val_s))
    fit_i, val_i = tr_idx[~is_val], tr_idx[is_val]
    Yg = torch.from_numpy(F.Y).to(DEV)
    sg, pg = torch.from_numpy(F.sid).to(DEV), torch.from_numpy(F.pos).to(DEV)
    vi = torch.from_numpy(val_i).to(DEV)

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

    # Stage 1: MSE
    t0 = time.time()
    mse = lambda ix: ((enc(X_g, lens_g)[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()
    run_loop(lambda: [lambda b=b: mse(perm[b:b + 4096])
                      for perm in [torch.from_numpy(rng.permutation(fit_i)).to(DEV)]
                      for b in range(0, len(perm), 4096)],
             lambda: mse(vi), list(enc.parameters()), lr=1e-3)

    # Scale-invariant correlation-LW precision on Stage-1 residuals
    enc.eval()
    with torch.no_grad():
        pred0 = enc(X_g, lens_g)[sg[tr_idx], pg[tr_idx]].cpu().numpy()
    P0, sh0 = corr_lw_precision((F.Y[tr_idx] - pred0).astype(np.float64))

    # Build contrastive recording list
    tr_sids_arr = np.array(sorted(F.train_sids), dtype=np.int64)
    tr_sids_len = nw[tr_sids_arr]
    recs = []
    for rec, ix in F.tr_rows.items():
        q = int(F.sid[ix[0]])
        cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids], dtype=np.int64)
        if len(cands) < 2:
            continue
        recs.append((q in val_s, ix, cands, int(np.flatnonzero(cands == q)[0]), int(nw[q]), q))
    R_n, K_max, L_max = len(recs), max(len(r[2]) for r in recs), X_text.shape[1]
    Ev = np.zeros((R_n, L_max, d_eeg), np.float32)
    CA = np.zeros((R_n, K_max), np.int64)
    MA = np.zeros((R_n, K_max), bool)
    for i, (_, ix, cands, _, _, _) in enumerate(recs):
        a = F.Y[ix].astype(np.float64) @ P0
        Ev[i, F.pos[ix]] = a - a.mean(0)
        CA[i, :len(cands)] = cands
        MA[i, :len(cands)] = True
    EvA = torch.from_numpy(Ev).to(DEV)
    CA_g, MA_g = torch.from_numpy(CA).to(DEV), torch.from_numpy(MA).to(DEV)
    TA_g = torch.tensor([r[3] for r in recs], device=DEV)
    LA_g = torch.tensor([r[4] for r in recs], device=DEV)
    QA_g = torch.tensor([r[5] for r in recs], device=DEV)
    NA = np.array([len(r[1]) for r in recs])
    is_v = np.array([r[0] for r in recs])
    tr_ids = np.flatnonzero(~is_v)
    chunks = lambda ids: [c for c in np.split(ids, np.searchsorted(np.cumsum(NA[ids]),
                          np.arange(4096, NA[ids].sum(), 4096))) if len(c)]
    va_chunks = chunks(np.flatnonzero(is_v))
    logtau = torch.zeros((), device=DEV, requires_grad=True)

    # Pre-index valid cross-length training sentences for fast negative sampling
    by_minlen = {l: tr_sids_arr[tr_sids_len >= l] for l in range(1, L_max + 1)}

    def ce_base(idx, out=None, use_extra=False):
        idx_t = torch.as_tensor(idx, device=DEV)
        Lb, Kb = int(LA_g[idx_t].max()), int(MA_g[idx_t].sum(1).max())
        out = (enc(X_g, lens_g) if out is None else out)[:, :Lb]
        z = torch.einsum("bkld,bld->bk", out[CA_g[idx_t, :Kb]], EvA[idx_t, :Lb])
        z = z.masked_fill(~MA_g[idx_t, :Kb], -1e9)
        parts = [z]
        if use_extra and extra_negs > 0:
            # Sample cross-length training sentences (length >= Lb) as extra negatives!
            pool_x = by_minlen.get(Lb, tr_sids_arr)
            if len(pool_x) >= extra_negs:
                negs = torch.from_numpy(rng.choice(pool_x, size=(len(idx), extra_negs), replace=True)).to(DEV)
                # Mask out accidental hit of true sentence
                same_q = (negs == QA_g[idx_t, None])
                zx = torch.einsum("bkld,bld->bk", out[negs], EvA[idx_t, :Lb])
                parts.append(zx.masked_fill(same_q, -1e9))
        if use_extra and hard_shuf > 0:
            # Shuffled-word hard negatives of the SAME target sentence (pure word-order discrimination!)
            q_out = out[QA_g[idx_t]]                                # [B, Lb, D]
            B = len(idx)
            zs = []
            for _ in range(hard_shuf):
                # random cyclic/permuted word positions within each sentence's true length
                perm_idx = torch.stack([
                    torch.cat([torch.randperm(int(LA_g[i]), device=DEV),
                               torch.arange(int(LA_g[i]), Lb, device=DEV)])
                    for i in idx_t
                ])                                                  # [B, Lb]
                shuf = q_out.gather(1, perm_idx[:, :, None].expand(-1, -1, d_eeg))
                zs.append(torch.einsum("bld,bld->b", shuf, EvA[idx_t, :Lb]))
            parts.append(torch.stack(zs, dim=1))
        logits = torch.cat(parts, dim=1) * torch.exp(logtau).clamp(max=50.0)
        return nnF.cross_entropy(logits, TA_g[idx_t])

    def con_step(c):
        out = enc(X_g, lens_g)
        loss = ce_base(c, out, use_extra=True)
        if alpha_mse > 0:
            ix = torch.from_numpy(rng.choice(fit_i, 4096, replace=False)).to(DEV)
            loss = loss + alpha_mse * ((out[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()
        return loss

    vce, epc = run_loop(lambda: [lambda c=c: con_step(c) for c in chunks(rng.permutation(tr_ids))],
                        lambda: sum(ce_base(c, use_extra=False) * len(c) for c in va_chunks) / sum(len(c) for c in va_chunks),
                        list(enc.parameters()) + [logtau], lr=con_lr)
    enc.eval()
    with torch.no_grad():
        H = enc.phi(X_g, lens_g).double().cpu().numpy()
    W0 = enc.readout.weight.detach().double().cpu().numpy().T
    b0 = enc.readout.bias.detach().double().cpu().numpy()
    return H, W0, b0, val_s, {"sec": round(time.time() - t0, 1), "sh0": round(sh0, 4), "val_ce": round(vce, 4), "ep": epc}


# ------------------------------------------------------------------------------------ convex contrastive D_u
def tune_contrastive_D(F: Fold2, H, nw, W0, b0, D_init, P, val_s, *,
                       lam_anchor=5e-3, beta_mse=0.5, lr=2e-3, max_ep=30, patience=4, seed=0):
    """Convex contrastive fine-tuning of subject readout D_u with phi (H) and P FROZEN!
    Early-stopped strictly on val_s (10% of train sentences). Preserves exact linear word-centred scoring."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_phi, d_eeg = W0.shape
    H_g = torch.from_numpy(H.astype(np.float32)).to(DEV)
    W0_g = torch.from_numpy(W0.astype(np.float32)).to(DEV)
    b0_g = torch.from_numpy(b0.astype(np.float32)).to(DEV)
    D_ref = torch.from_numpy(D_init.astype(np.float32)).to(DEV)
    D_param = nn.Parameter(D_ref.clone())
    logtau = torch.zeros((), device=DEV, requires_grad=True)

    # Precompute EvA [R, L, d_eeg] = centred(Y P) on train recordings
    recs = []
    for rec, ix in F.tr_rows.items():
        q = int(F.sid[ix[0]])
        cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids], dtype=np.int64)
        if len(cands) < 2:
            continue
        recs.append((q in val_s, ix, cands, int(np.flatnonzero(cands == q)[0]), int(F.subj[ix[0]]), int(nw[q])))
    R_n, K_max, L_max = len(recs), max(len(r[2]) for r in recs), H.shape[1]
    Ev = np.zeros((R_n, L_max, d_eeg), np.float32)
    CA = np.zeros((R_n, K_max), np.int64)
    MA = np.zeros((R_n, K_max), bool)
    for i, (_, ix, cands, _, _, _) in enumerate(recs):
        a = F.Y[ix].astype(np.float64) @ P
        Ev[i, F.pos[ix]] = a - a.mean(0)
        CA[i, :len(cands)] = cands
        MA[i, :len(cands)] = True
    EvA = torch.from_numpy(Ev).to(DEV)
    CA_g, MA_g = torch.from_numpy(CA).to(DEV), torch.from_numpy(MA).to(DEV)
    TA_g = torch.tensor([r[3] for r in recs], device=DEV)
    UA_g = torch.tensor([r[4] for r in recs], device=DEV)
    LA_g = torch.tensor([r[5] for r in recs], device=DEV)
    NA = np.array([len(r[1]) for r in recs])
    is_v = np.array([r[0] for r in recs])
    tr_ids = np.flatnonzero(~is_v)
    chunks = lambda ids: [c for c in np.split(ids, np.searchsorted(np.cumsum(NA[ids]),
                          np.arange(4096, NA[ids].sum(), 4096))) if len(c)]
    va_chunks = chunks(np.flatnonzero(is_v))

    tr_idx = np.flatnonzero(F.tr)
    fit_i = tr_idx[~np.isin(F.sid[tr_idx], list(val_s))]
    Yg = torch.from_numpy(F.Y).to(DEV)
    sg, pg, ug = torch.from_numpy(F.sid).to(DEV), torch.from_numpy(F.pos).to(DEV), torch.from_numpy(F.subj).to(DEV)

    def ce(idx):
        idx_t = torch.as_tensor(idx, device=DEV)
        Lb, Kb = int(LA_g[idx_t].max()), int(MA_g[idx_t].sum(1).max())
        Wu = W0_g[None] + D_param[UA_g[idx_t]]                      # [B, d_phi, d_eeg]
        Ev_phi = torch.einsum("bld,bjd->blj", EvA[idx_t, :Lb], Wu)
        z = torch.einsum("bklj,blj->bk", H_g[CA_g[idx_t, :Kb], :Lb], Ev_phi) * torch.exp(logtau).clamp(max=50.0)
        return nnF.cross_entropy(z.masked_fill(~MA_g[idx_t, :Kb], -1e9), TA_g[idx_t])

    opt = torch.optim.AdamW([D_param, logtau], lr=lr, weight_decay=0.0)
    # Measure initial val_ce (just fitting tau on D_init first? No, compare vs ep 0!)
    best, bad, best_D = np.inf, 0, D_init.copy()
    for ep in range(max_ep):
        for c in chunks(rng.permutation(tr_ids)):
            opt.zero_grad()
            loss = ce(c)
            if beta_mse > 0:
                ix = torch.from_numpy(rng.choice(fit_i, 4096, replace=False)).to(DEV)
                ph = H_g[sg[ix], pg[ix]]
                pred = ph @ W0_g + b0_g + torch.einsum("nj,njd->nd", ph, D_param[ug[ix]])
                loss = loss + beta_mse * ((pred - Yg[ix]) ** 2).mean()
            if lam_anchor > 0:
                loss = loss + lam_anchor * ((D_param - D_ref) ** 2).sum() / F.n_subj
            loss.backward()
            opt.step()
        with torch.no_grad():
            v = float(sum(ce(c) * len(c) for c in va_chunks) / sum(len(c) for c in va_chunks))
        if v < best - 1e-4:
            best, bad, best_D = v, 0, D_param.detach().double().cpu().numpy()
        else:
            bad += 1
        if bad >= patience:
            break
    return best_D, {"val_ce": round(best, 5), "ep": ep + 1}


def fuse_weighted(sig_res, weights=None):
    by = {}
    sigs = list(sig_res.keys())
    for s in sigs:
        for r in sig_res[s]:
            d = by.setdefault(r["rec"], {"sid": r["sid"], "pool": r["pool"], "true_idx": r["true_idx"],
                                         "real": {}, "near": {}})
            d["real"][s] = r["real"]
            if "near" in r:
                d["near"][s] = r["near"]
    sds = {s: float(np.std(np.concatenate([d["real"][s] for d in by.values() if s in d["real"]]))) + 1e-9
           for s in sigs}
    if weights is None:
        weights = {s: 1.0 for s in sigs}
    nras, nears = [], []
    for d in by.values():
        ti = d["true_idx"]
        comb = sum(weights[s] * d["real"][s] / sds[s] for s in sigs if s in d["real"])
        rk = 1 + np.sum(comb > comb[ti]) + (np.sum(comb == comb[ti]) - 1) / 2
        nras.append((len(comb) - rk) / (len(comb) - 1))
        if all(s in d["near"] for s in sigs if s in d["real"]):
            cn = sum(weights[s] * d["near"][s] / sds[s] for s in sigs if s in d["near"])
            rkn = 1 + np.sum(cn > cn[ti]) + (np.sum(cn == cn[ti]) - 1) / 2
            nears.append((len(cn) - rkn) / (len(cn) - 1))
    return float(np.mean(nras)), float(np.mean(nears))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words, arrays, reg, t, hid12, hid20 = load_dev()
    fcache = {}
    def gfold(sig, k, p):
        key = (sig, str(k), p)
        if key not in fcache:
            fcache[key] = Fold2(0, sig, k, p, words, arrays, reg)
        return fcache[key]

    F_ref = gfold("frp", 384, 0.5)
    X, nw = build_text_inputs(reg, t, hid12, hid20, F_ref.train_sids, rich=False)
    all_out = {}

    # ---------------- A: Scale-invariant corr-LW & diagonal shrinkage sweep on FRP(384), Band(64/128), Band_FFD(64)
    print("\n=== A: Scale-invariant corr-LW & diagonal-shrinkage P ===", flush=True)
    saved_res = {}
    for tag, sig, k, p, lam in (
        ("frp384_p05", "frp", 384, 0.5, 100.0),
        ("frp512_p05", "frp", 512, 0.5, 100.0),
        ("band64_p10", "band", 64, 1.0, 300.0),
        ("band128_p10", "band", 128, 1.0, 100.0),
        ("band256_p10", "band", 256, 1.0, 100.0),
        ("bandffd64_p10", "band_ffd", 64, 1.0, 300.0),
    ):
        F = gfold(sig, k, p)
        H, W0, b0, val_s, inf = train_enc(F, X, nw, d_phi=64, hidden=256, seed=0)
        row = {"train": inf, "by_alpha": {}}
        best_n, best_r = -1.0, None
        for a in (None, 0.05, 0.15, 0.35, 0.7):
            D, C, P, sh = fit_ridge_corr(F, H, W0, b0, F.tr, lam=lam, alpha_override=a)
            res, nra, near = score_fast(F, H, nw, W0, D, P)
            key_a = "auto" if a is None else str(a)
            row["by_alpha"][key_a] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "sh": round(sh, 3)}
            if a is None:
                best_n, best_r = nra, res
        saved_res[tag] = best_r
        all_out[f"A_{tag}"] = row
        print(f"  {tag:15s}: {row['by_alpha']}", flush=True)

    # ---------------- B: Properly-scaled JOINT models (FRP p=0.5 + Band p=1.0 + Band_FFD p=1.0)
    print("\n=== B: Properly-scaled JOINT cross-modal models (corr-LW P) ===", flush=True)
    for tag, spec, d_phi, hid, kind, lams in (
        ("J_384_64_64_p128", {"frp": (384, 0.5), "band": (64, 1.0), "band_ffd": (64, 1.0)}, 128, 256, "mlp", (100.0, 300.0)),
        ("J_384_128_64_p128", {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 128, 256, "mlp", (100.0, 300.0)),
        ("J_512_128_64_p128", {"frp": (512, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 128, 384, "mlp", (100.0, 300.0)),
        ("J_384_128_64_p64", {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 64, 256, "mlp", (100.0, 300.0)),
        ("J_384_128_64_p192", {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 192, 384, "mlp", (100.0, 300.0)),
        ("J_384_128_64_gru", {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 128, 256, "gru", (100.0, 300.0)),
    ):
        F = gfold("joint", spec, 0.0)
        H, W0, b0, val_s, inf = train_enc(F, X, nw, d_phi=d_phi, hidden=hid, kind=kind, seed=0)
        row = {"train": inf, "by_lam": {}}
        for lam in lams:
            D, C, P, sh = fit_ridge_corr(F, H, W0, b0, F.tr, lam=lam)
            res, nra, near = score_fast(F, H, nw, W0, D, P)
            row["by_lam"][str(lam)] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "sh": round(sh, 3)}
            if lam == 100.0:
                saved_res[tag] = res
        all_out[f"B_{tag}"] = row
        print(f"  {tag:20s}: {row['by_lam']} ({inf['sec']}s)", flush=True)

    # ---------------- C: Expanded negatives (cross-length + shuffled-word hard negs) on J_384_128_64_p128
    print("\n=== C: Expanded negatives + hard shuffled-word negatives ===", flush=True)
    F_j = gfold("joint", {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}, 0.0)
    for tag, exn, hsh in (("exn64_h0", 64, 0), ("exn128_h4", 128, 4), ("exn0_h8", 0, 8)):
        H, W0, b0, val_s, inf = train_enc(F_j, X, nw, d_phi=128, hidden=256, extra_negs=exn, hard_shuf=hsh, seed=0)
        D, C, P, sh = fit_ridge_corr(F_j, H, W0, b0, F_j.tr, lam=100.0)
        res, nra, near = score_fast(F_j, H, nw, W0, D, P)
        all_out[f"C_{tag}"] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "train": inf}
        saved_res[f"C_{tag}"] = res
        print(f"  {tag:14s}: NRA={nra:.5f} near={near:.5f} R-N={nra - near:+.5f} ({inf['sec']}s)", flush=True)

    # ---------------- D: Convex Contrastive fine-tuning of subject readout D_u (phi & P frozen!)
    print("\n=== D: Convex Contrastive fine-tuning of D_u (on J_384_128_64_p128) ===", flush=True)
    H, W0, b0, val_s, inf = train_enc(F_j, X, nw, d_phi=128, hidden=256, seed=0)
    # Fit initial D_u STRICTLY on fit_mask (excluding val_s) for honest early stopping, then compare vs full-tr ridge!
    fit_mask = F_j.tr & (~np.isin(F_j.sid, list(val_s)))
    D_fit, _, P_fit, _ = fit_ridge_corr(F_j, H, W0, b0, fit_mask, lam=100.0)
    D_full, _, P_full, _ = fit_ridge_corr(F_j, H, W0, b0, F_j.tr, lam=100.0)
    _, nra_r, near_r = score_fast(F_j, H, nw, W0, D_full, P_full)
    print(f"  Ridge ref (full tr): NRA={nra_r:.5f} near={near_r:.5f} R-N={nra_r - near_r:+.5f}", flush=True)
    for tag, anc, bmse, lr_d in (("anc1e-2_m05", 1e-2, 0.5, 1e-3), ("anc1e-1_m05", 1e-1, 0.5, 1e-3), ("anc1e-2_m0", 1e-2, 0.0, 1e-3)):
        D_con, dinf = tune_contrastive_D(F_j, H, nw, W0, b0, D_fit, P_fit, val_s,
                                         lam_anchor=anc, beta_mse=bmse, lr=lr_d)
        res, nra, near = score_fast(F_j, H, nw, W0, D_con, P_fit)
        all_out[f"D_{tag}"] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "dinf": dinf}
        print(f"  {tag:14s}: NRA={nra:.5f} near={near:.5f} R-N={nra - near:+.5f} {dinf}", flush=True)

    # ---------------- E: Multi-seed + Multi-arch + Multi-signal Fusion on Fold 0!
    print("\n=== E: Multi-seed (5 seeds) + Multi-arch (MLP+BiGRU) + Band full-coverage fusion ===", flush=True)
    seed_res = {}
    for s in range(5):
        Hs, W0s, b0s, _, _ = train_enc(F_j, X, nw, d_phi=128, hidden=256, kind="mlp", seed=s)
        Ds, _, Ps, _ = fit_ridge_corr(F_j, Hs, W0s, b0s, F_j.tr, lam=100.0)
        rs, nra, near = score_fast(F_j, Hs, nw, W0s, Ds, Ps)
        seed_res[f"mlp_s{s}"] = rs
        print(f"  joint mlp seed {s}: NRA={nra:.5f} near={near:.5f} R-N={nra - near:+.5f}", flush=True)
    for s in range(3):
        Hs, W0s, b0s, _, _ = train_enc(F_j, X, nw, d_phi=128, hidden=256, kind="gru", seed=s)
        Ds, _, Ps, _ = fit_ridge_corr(F_j, Hs, W0s, b0s, F_j.tr, lam=100.0)
        rs, nra, near = score_fast(F_j, Hs, nw, W0s, Ds, Ps)
        seed_res[f"gru_s{s}"] = rs
        print(f"  joint gru seed {s}: NRA={nra:.5f} near={near:.5f} R-N={nra - near:+.5f}", flush=True)

    # Check fusions!
    fusions = {
        "frp384 + band64": ({"frp": saved_res["frp384_p05"], "band": saved_res["band64_p10"]}, {"frp": 1.0, "band": 0.6}),
        "J_mlp_s0 + band64": ({"j": seed_res["mlp_s0"], "band": saved_res["band64_p10"]}, {"j": 1.0, "band": 0.4}),
        "J_5mlp_ens": ({k: v for k, v in seed_res.items() if k.startswith("mlp_")}, None),
        "J_5mlp+3gru_ens": (seed_res, None),
        "J_5mlp+3gru + band64 + frp384": (
            {**seed_res, "band": saved_res["band64_p10"], "frp": saved_res["frp384_p05"]},
            {**{k: 1.0 / 8 for k in seed_res}, "band": 0.35, "frp": 0.25},
        ),
    }
    all_out["E_fusions"] = {}
    for fname, (sdict, wdict) in fusions.items():
        fnra, fnear = fuse_weighted(sdict, wdict)
        all_out["E_fusions"][fname] = {"nra": round(fnra, 5), "near": round(fnear, 5), "r_minus_n": round(fnra - fnear, 5)}
        print(f"  --> FUSE [{fname:30s}]: NRA={fnra:.5f} | near={fnear:.5f} | R-N={fnra - fnear:+.5f}", flush=True)

    (OUT / "fold0_results.json").write_text(json.dumps(all_out, indent=2))
    print("\n=== ROUND 3 DONE ===", flush=True)


if __name__ == "__main__":
    main()
