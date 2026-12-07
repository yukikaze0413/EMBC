"""Surgical dev-only upgrades on top of TRACE-AH (strictly excludes locked test set).

Fixes the val_s leakage in EM-AH (D_u now fit strictly on fit_i during early stopping!) and
tests each distinct hypothesis cleanly on fold 0 (in ~3 min total):
  H1: EEG PCA dim x scaling exponent p (Y / sd^p, p in {0.0, 0.5, 1.0}) + closed-form lam sweep
  H2: Clean EM-AH (subject-adaptive contrastive + MSE, strictly fit_i-only D_u for early stopping)
  H3: Rich low-dim pure-text ERP features & 5-word window & D_PHI=128 (isolated on standard AH!)
  H4: Joint multi-signal target [FRP + band_trt + band_ffd] (cross-modal Ledoit-Wolf precision P)
  H5: Time-resolved induced power from FRP (log(frp^2) in 6x100ms bins = 630 features, zero gaze!)
  H6: Multi-seed + multi-architecture (MLP + BiGRU) ensemble on top of best AH
"""
from __future__ import annotations

import argparse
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

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studyA/scripts"), str(ROOT / "scripts"), str(ROOT)]
import deep_encoder as de  # noqa: E402
from opt_trace import build_text_inputs, load_dev  # noqa: E402
from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "dev_opt_ah2"
DEV = torch.device("cuda:0")


def signal_matrix_ext(name, rows, arrays):
    if name == "frp_pow":
        # Time-resolved induced power from existing FRP [N, 105, 30] -> 6 windows of 100ms (5 bins each)
        x = arrays["frp"][rows].astype(np.float32)              # [N, 105, 30]
        p = (x.reshape(len(x), 105, 6, 5) ** 2).mean(-1)        # [N, 105, 6]
        return np.log(np.clip(p, 1e-4, None)).reshape(len(x), -1)
    return signal_matrix(name, rows, arrays)


def signal_ok_ext(name, words, arrays):
    return signal_ok("frp" if name == "frp_pow" else name, words, arrays)


class Fold2:
    """Dev-only fold data with configurable PCA dim and variance-scaling exponent p (Y / sd^p)."""

    def __init__(self, fold, signal, n_pcs, p_scale, words, arrays, reg):
        dev = reg[reg["split"] == "dev"]
        self.eval_sids = set(dev.loc[dev["fold"] == fold, "sid"].astype(int))
        self.train_sids = set(dev["sid"].astype(int)) - self.eval_sids
        assert not (self.train_sids & self.eval_sids)
        w = words
        subjs = sorted(w["subject"].unique())
        smap = {s: i for i, s in enumerate(subjs)}
        subj_all = w["subject"].map(smap).to_numpy()
        is_tr = w["sid"].isin(self.train_sids).to_numpy()

        def make_y(Z, tr, k, p):
            if k is None or k >= Z.shape[1]:
                Y = Z.astype(np.float32)
            else:
                Ztr = Z[tr].astype(np.float64)
                zm = Ztr.mean(0)
                _, _, vt = np.linalg.svd(Ztr[:: max(1, len(Ztr) // 30000)] - zm, full_matrices=False)
                del Ztr
                V = vt[:k].T.astype(np.float32)
                Y = np.empty((len(Z), k), np.float32)
                for b in range(0, len(Z), 50000):
                    Y[b:b + 50000] = (Z[b:b + 50000] - zm.astype(np.float32)) @ V
            sd = Y[tr].std(0) + 1e-9
            if p == 0.0:
                # Global RMS scale only (preserves relative PC variance!)
                return (Y / (sd.mean() + 1e-9)).astype(np.float32)
            return (Y / (sd ** p) / (sd ** (1 - p)).mean()).astype(np.float32)

        if signal == "joint":
            # n_pcs is dict {sig: (k, p)}
            ok = np.ones(len(w), bool)
            for nm in n_pcs:
                ok &= signal_ok_ext(nm, w, arrays)
            rows = w["row"].to_numpy()[ok]
            tr = is_tr[ok]
            parts = []
            for nm, (k, ps) in n_pcs.items():
                Z = subject_zscore(signal_matrix_ext(nm, rows, arrays), subj_all[ok], tr)
                parts.append(make_y(Z, tr, k, ps))
                del Z
            self.Y = np.concatenate(parts, axis=1)
        else:
            ok = signal_ok_ext(signal, w, arrays)
            rows = w["row"].to_numpy()[ok]
            tr = is_tr[ok]
            Z = subject_zscore(signal_matrix_ext(signal, rows, arrays), subj_all[ok], tr)
            self.Y = make_y(Z, tr, n_pcs, p_scale)
            del Z

        self.wo = w[ok].reset_index(drop=True)
        self.tr = is_tr[ok]
        self.subj = subj_all[ok].astype(np.int64)
        self.n_subj = len(subjs)
        self.sid = self.wo["sid"].to_numpy(np.int64)
        self.pos = self.wo["word_pos"].to_numpy(np.int64)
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


class Enc2(nn.Module):
    def __init__(self, d_in, d_eeg, d_phi=64, hidden=256, win=3, kind="mlp", drop=0.1):
        super().__init__()
        self.win, self.kind = win, kind
        if kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(win * d_in, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, d_phi),
            )
        elif kind == "gru":
            self.gru = nn.GRU(d_in, 128, batch_first=True, bidirectional=True)
            self.net = nn.Linear(256, d_phi)
        elif kind == "mlp_gru":
            self.gru = nn.GRU(d_in, 96, batch_first=True, bidirectional=True)
            self.net = nn.Sequential(
                nn.Linear(win * d_in + 192, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, d_phi),
            )
        self.readout = nn.Linear(d_phi, d_eeg)

    def phi(self, U, lens):
        if self.kind == "mlp":
            B, L, D = U.shape
            r = self.win // 2
            pad = torch.zeros(B, r, D, device=U.device, dtype=U.dtype)
            Up = torch.cat([pad, U, pad], dim=1)
            return self.net(torch.cat([Up[:, k:k + L] for k in range(self.win)], dim=-1))
        pk = nn.utils.rnn.pack_padded_sequence(U, lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=U.shape[1])
        if self.kind == "gru":
            return self.net(h)
        B, L, D = U.shape
        r = self.win // 2
        pad = torch.zeros(B, r, D, device=U.device, dtype=U.dtype)
        Up = torch.cat([pad, U, pad], dim=1)
        w = torch.cat([Up[:, k:k + L] for k in range(self.win)], dim=-1)
        return self.net(torch.cat([w, h], dim=-1))

    def forward(self, U, lens):
        return self.readout(self.phi(U, lens))


def fit_ridge_mask(F: Fold2, H, W0, b0, mask, lam=100.0):
    """Fit subject readout D_u, C_u and shared Ledoit-Wolf precision P STRICTLY on `mask` rows."""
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
    P, shrink = de.lw_precision(resid)
    return D, C, P, shrink


def score_fast(F: Fold2, H, nw, W0, D, P):
    d_phi = W0.shape[0]
    W_u = W0[None] + D
    A_all = np.zeros((len(F.wo), d_phi), np.float64)
    for u in range(F.n_subj):
        m = (~F.tr) & (F.subj == u)
        if m.any():
            A_all[m] = F.Y[m].astype(np.float64) @ P @ W_u[u].T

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


def train_and_eval(F: Fold2, X_text, nw, *, d_phi=64, hidden=256, win=3, kind="mlp", drop=0.1,
                   lams=(30.0, 100.0, 300.0), em_rounds=0, em_lam=100.0, alpha_mse=1.0,
                   con_lr=1e-3, seed=0):
    """Train encoder + sweep closed-form ridge lambdas; EM-AH strictly fits D_u on fit_i only (NO val_s leak!)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    d_eeg = F.Y.shape[1]
    X_g = torch.from_numpy(X_text).to(DEV)
    lens_g = torch.from_numpy(nw.astype(np.int64)).to(DEV)
    enc = Enc2(X_text.shape[2], d_eeg, d_phi=d_phi, hidden=hidden, win=win, kind=kind, drop=drop).to(DEV)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())
    tr_idx = np.flatnonzero(F.tr)
    is_val = np.isin(F.sid[tr_idx], list(val_s))
    fit_i, val_i = tr_idx[~is_val], tr_idx[is_val]
    fit_mask = np.zeros(len(F.wo), bool)
    fit_mask[fit_i] = True

    Yg = torch.from_numpy(F.Y).to(DEV)
    sg = torch.from_numpy(F.sid).to(DEV)
    pg = torch.from_numpy(F.pos).to(DEV)
    ug = torch.from_numpy(F.subj).to(DEV)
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

    # Contrastive recordings
    recs = []
    for rec, ix in F.tr_rows.items():
        q = int(F.sid[ix[0]])
        cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids])
        if len(cands) < 2:
            continue
        recs.append((q in val_s, ix, cands, int(np.flatnonzero(cands == q)[0]), int(F.subj[ix[0]]), int(nw[q])))
    R_n, K_max, L_max = len(recs), max(len(r[2]) for r in recs), X_text.shape[1]
    CA = np.zeros((R_n, K_max), np.int64)
    MA = np.zeros((R_n, K_max), bool)
    for i, (_, _, cands, _, _, _) in enumerate(recs):
        CA[i, :len(cands)] = cands
        MA[i, :len(cands)] = True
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

    def get_H_W0_b0():
        enc.eval()
        with torch.no_grad():
            H = enc.phi(X_g, lens_g).double().cpu().numpy()
        return H, enc.readout.weight.detach().double().cpu().numpy().T, enc.readout.bias.detach().double().cpu().numpy()

    def build_eva(P):
        Ev = np.zeros((R_n, L_max, d_eeg), np.float32)
        for i, (_, ix, _, _, _, _) in enumerate(recs):
            a = F.Y[ix].astype(np.float64) @ P
            Ev[i, F.pos[ix]] = a - a.mean(0)
        return torch.from_numpy(Ev).to(DEV)

    em_hist = []
    if em_rounds == 0:
        H, W0, b0 = get_H_W0_b0()
        _, _, P, _ = fit_ridge_mask(F, H, W0, b0, F.tr, lam=None)
        EvA = build_eva(P)
        logtau = torch.zeros((), device=DEV, requires_grad=True)

        def ce_sh(idx, out=None):
            idx = torch.as_tensor(idx, device=DEV)
            Lb, Kb = int(LA_g[idx].max()), int(MA_g[idx].sum(1).max())
            out = (enc(X_g, lens_g) if out is None else out)[:, :Lb]
            z = torch.einsum("bkld,bld->bk", out[CA_g[idx, :Kb]], EvA[idx, :Lb]) * torch.exp(logtau)
            return nnF.cross_entropy(z.masked_fill(~MA_g[idx, :Kb], -1e9), TA_g[idx])

        def step_sh(c):
            out = enc(X_g, lens_g)
            ix = torch.from_numpy(rng.choice(fit_i, 4096, replace=False)).to(DEV)
            return ce_sh(c, out) + alpha_mse * ((out[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()

        vce, epc = run_loop(lambda: [lambda c=c: step_sh(c) for c in chunks(rng.permutation(tr_ids))],
                            lambda: sum(ce_sh(c) * len(c) for c in va_chunks) / sum(len(c) for c in va_chunks),
                            list(enc.parameters()) + [logtau], lr=con_lr)
        em_hist.append({"rd": 0, "val_ce": round(vce, 5), "ep": epc})
    else:
        for rd in range(em_rounds):
            H, W0, b0 = get_H_W0_b0()
            # CRITICAL FIX: fit D_u, C_u, P STRICTLY on fit_mask (EXCLUDES val_s!) so early stopping is 100% honest!
            D_fit, C_fit, P_fit, _ = fit_ridge_mask(F, H, W0, b0, fit_mask, lam=em_lam)
            EvA = build_eva(P_fit)
            D_g = torch.from_numpy(D_fit.astype(np.float32)).to(DEV)
            C_g = torch.from_numpy(C_fit.astype(np.float32)).to(DEV)
            logtau = torch.zeros((), device=DEV, requires_grad=True)

            def ce_su(idx, phi_all=None):
                idx = torch.as_tensor(idx, device=DEV)
                Lb, Kb = int(LA_g[idx].max()), int(MA_g[idx].sum(1).max())
                phi = (enc.phi(X_g, lens_g) if phi_all is None else phi_all)[:, :Lb]
                Wu = enc.readout.weight.T[None] + D_g[UA_g[idx]]
                Ev_phi = torch.einsum("bld,bjd->blj", EvA[idx, :Lb], Wu)
                z = torch.einsum("bklj,blj->bk", phi[CA_g[idx, :Kb]], Ev_phi) * torch.exp(logtau)
                return nnF.cross_entropy(z.masked_fill(~MA_g[idx, :Kb], -1e9), TA_g[idx])

            def step_su(c):
                phi_all = enc.phi(X_g, lens_g)
                loss = ce_su(c, phi_all)
                if alpha_mse > 0:
                    ix = torch.from_numpy(rng.choice(fit_i, 4096, replace=False)).to(DEV)
                    ph = phi_all[sg[ix], pg[ix]]
                    pred = ph @ enc.readout.weight.T + enc.readout.bias + torch.einsum("nj,njd->nd", ph, D_g[ug[ix]]) + C_g[ug[ix]]
                    loss = loss + alpha_mse * ((pred - Yg[ix]) ** 2).mean()
                return loss

            vce, epc = run_loop(lambda: [lambda c=c: step_su(c) for c in chunks(rng.permutation(tr_ids))],
                                lambda: sum(ce_su(c) * len(c) for c in va_chunks) / sum(len(c) for c in va_chunks),
                                list(enc.parameters()) + [logtau], lr=con_lr / (1.0 if rd == 0 else 2.0))
            em_hist.append({"rd": rd + 1, "val_ce": round(vce, 5), "ep": epc})

    # Final closed-form subject ridge on ALL training rows F.tr, sweep lams
    H, W0, b0 = get_H_W0_b0()
    by_lam = {}
    best_res, best_nra = None, -1.0
    for lam in lams:
        D, C, P, sh = fit_ridge_mask(F, H, W0, b0, F.tr, lam=lam)
        res, nra, near = score_fast(F, H, nw, W0, D, P)
        by_lam[lam] = {"nra": round(nra, 5), "near": round(near, 5), "r_minus_n": round(nra - near, 5), "sh": round(sh, 3)}
        if nra > best_nra:
            best_nra, best_res = nra, res
    return best_res, {"sec": round(time.time() - t0, 1), "em": em_hist, "by_lam": by_lam}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words, arrays, reg, t, hid12, hid20 = load_dev()
    tcache = {}
    fcache = {}
    def gtext(tr_sids, rich):
        if rich not in tcache:
            tcache[rich] = build_text_inputs(reg, t, hid12, hid20, tr_sids, rich=rich)
        return tcache[rich]
    def gfold(sig, k, p):
        key = (sig, str(k), p)
        if key not in fcache:
            fcache[key] = Fold2(0, sig, k, p, words, arrays, reg)
        return fcache[key]

    results = {}

    print("\n=== H1a: FRP PCA dim x scaling exponent p ===", flush=True)
    for k, p in ((128, 1.0), (128, 0.5), (128, 0.0), (256, 0.5), (256, 0.0), (384, 1.0), (384, 0.5), (384, 0.0), (512, 0.5), (512, 0.0)):
        F = gfold("frp", k, p)
        X, nw = gtext(F.train_sids, False)
        _, inf = train_and_eval(F, X, nw, lams=(30.0, 100.0, 300.0))
        results[f"frp_k{k}_p{p}"] = inf
        print(f"  frp k={k:3d} p={p}: {inf['by_lam']} ({inf['sec']}s)", flush=True)

    print("\n=== H1b: BAND PCA dim x scaling exponent p ===", flush=True)
    for k, p in ((64, 1.0), (64, 0.5), (64, 0.0), (128, 1.0), (128, 0.5), (128, 0.0), (256, 0.5), (256, 0.0), (512, 0.0)):
        F = gfold("band", k, p)
        X, nw = gtext(F.train_sids, False)
        _, inf = train_and_eval(F, X, nw, lams=(30.0, 100.0, 300.0))
        results[f"band_k{k}_p{p}"] = inf
        print(f"  band k={k:3d} p={p}: {inf['by_lam']} ({inf['sec']}s)", flush=True)

    print("\n=== H2: Clean EM-AH (NO val_s leak!) on FRP (128, 384) & Band (128) ===", flush=True)
    for sig, k, p, rds in (("frp", 128, 1.0, 1), ("frp", 128, 1.0, 2), ("frp", 384, 0.5, 2), ("band", 128, 1.0, 2), ("band", 128, 0.0, 2)):
        F = gfold(sig, k, p)
        X, nw = gtext(F.train_sids, False)
        _, inf = train_and_eval(F, X, nw, lams=(30.0, 100.0, 300.0), em_rounds=rds, em_lam=100.0)
        results[f"em{rds}_{sig}_k{k}_p{p}"] = inf
        print(f"  em{rds} {sig} k={k} p={p}: {inf['by_lam']} em={inf['em']} ({inf['sec']}s)", flush=True)

    print("\n=== H3: Rich pure-text ERP features / win=5 / D_PHI=128 / BiGRU+MLP (on FRP k=384 p=0.5 & Band k=128 p=0.0) ===", flush=True)
    for tag, rich, win, d_phi, hid, kind, drop in (
        ("rich_win3_p64", True, 3, 64, 256, "mlp", 0.1),
        ("base_win5_p64", False, 5, 64, 256, "mlp", 0.1),
        ("rich_win5_p128", True, 5, 128, 384, "mlp", 0.15),
        ("base_mlpgru_p64", False, 3, 64, 256, "mlp_gru", 0.1),
    ):
        for sig, k, p in (("frp", 384, 0.5), ("band", 128, 0.0)):
            F = gfold(sig, k, p)
            X, nw = gtext(F.train_sids, rich)
            _, inf = train_and_eval(F, X, nw, d_phi=d_phi, hidden=hid, win=win, kind=kind, drop=drop,
                                    lams=(30.0, 100.0, 300.0), em_rounds=0)
            results[f"{tag}_{sig}"] = inf
            print(f"  {tag:16s} {sig}: {inf['by_lam']} ({inf['sec']}s)", flush=True)

    print("\n=== H4: Time-resolved FRP induced power (frp_pow) ===", flush=True)
    for k, p in ((128, 1.0), (128, 0.0), (256, 0.5)):
        F = gfold("frp_pow", k, p)
        X, nw = gtext(F.train_sids, False)
        _, inf = train_and_eval(F, X, nw, lams=(30.0, 100.0, 300.0), em_rounds=0)
        results[f"frppow_k{k}_p{p}"] = inf
        print(f"  frp_pow k={k} p={p}: {inf['by_lam']} ({inf['sec']}s)", flush=True)

    print("\n=== H5: Joint multi-signal [FRP + band_trt + band_ffd + frp_pow] with cross-modal LW P ===", flush=True)
    for tag, spec in (
        ("joint_frp256_bt128", {"frp": (256, 0.5), "band": (128, 0.0)}),
        ("joint_frp384_bt128_bf64", {"frp": (384, 0.5), "band": (128, 0.0), "band_ffd": (64, 0.0)}),
        ("joint_all4", {"frp": (384, 0.5), "band": (128, 0.0), "band_ffd": (64, 0.0), "frp_pow": (128, 0.0)}),
    ):
        F = gfold("joint", spec, 0.0)
        X, nw = gtext(F.train_sids, False)
        _, inf = train_and_eval(F, X, nw, d_phi=128, hidden=256, lams=(100.0, 300.0, 1000.0), em_rounds=0)
        results[tag] = inf
        print(f"  {tag:26s}: {inf['by_lam']} ({inf['sec']}s)", flush=True)

    (OUT / "fold0_results.json").write_text(json.dumps(results, indent=2))
    print("\n=== DONE ALL H1-H5 ===")


if __name__ == "__main__":
    main()
