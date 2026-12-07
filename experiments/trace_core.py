"""Core shared building blocks for TRACE (Cross-Modal Subject-Adaptive Forward Encoding).

Contains the exact, unmodified data containers, text feature builder, residual LayerNorm encoder
(ResMLP-3blk), two-stage shared training loop, scale-invariant correlation Ledoit-Wolf precision,
within-recording centring, and candidate-pool ranking metrics used across all TRACE paper experiments.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as nnF
from sklearn.covariance import ledoit_wolf_shrinkage

from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore
from e2t.features import TextFeaturizer, text_feature_table

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "experiments"
DEV = torch.device("cuda:0")


# ---------------------------------------------------------------------------- centring & precision
def rec_center_np(X: np.ndarray, rec_ids: np.ndarray, n_rec: int) -> np.ndarray:
    """Subtract within-recording mean from X [N, D] using vectorized bincount/add.at."""
    cnt = np.bincount(rec_ids, minlength=n_rec).astype(np.float64)
    sums = np.zeros((n_rec, X.shape[1]), np.float64)
    np.add.at(sums, rec_ids, X)
    means = sums / np.maximum(cnt[:, None], 1.0)
    return X - means[rec_ids]


def corr_lw_precision(R: np.ndarray, alpha_override=None):
    """Scale-invariant Ledoit-Wolf shrinkage on the correlation matrix."""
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


# ---------------------------------------------------------------------------- scoring & bootstrap metrics
def nra(s, pool, sid, drop=None, allowed=None):
    """Normalized rank accuracy (chance 0.5) and Top-1 indicator with average-rank tie handling."""
    keep = np.ones(len(pool), bool)
    if allowed is not None:
        keep &= np.isin(pool, allowed)
    if drop is not None and drop != sid:
        keep &= pool != drop
    p, s = pool[keep], np.asarray(s)[keep]
    if len(p) < 2:
        return np.nan, np.nan
    t = s[int(np.flatnonzero(p == sid)[0])]
    rank = 1 + (s > t).sum() + ((s == t).sum() - 1) / 2
    return (len(p) - rank) / (len(p) - 1), float(rank == 1)


def wsc(TC: np.ndarray, pos: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Word-centred linear match score: sum_{i in F} phi_i(c)^T (a_i - mean(a))."""
    if len(pos) == 0:
        return np.zeros(TC.shape[0])
    return np.einsum("kmd,md->k", TC[:, pos], A - A.mean(0))


def sent_boot(v_by_sid: pd.Series, n: int = 2000, seed: int = 0) -> list[float]:
    v = v_by_sid.to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(v), (n, len(v)))
    return [float(x) for x in np.quantile(v[idx].mean(1), [0.025, 0.975])]


def fuse_weighted(sig_res: dict, weights=None):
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


# ---------------------------------------------------------------------------- text inputs & dev loader
def build_text_inputs(reg, t, hid12, hid20, train_sids, rich: bool = False):
    """Pure-text 15-d word features (zero eye-tracking inputs); standardized strictly on training sentences."""
    feat = TextFeaturizer(t, hid12, sorted(train_sids), n_pcs=0, families=("surface",), quadratic=True)
    tr = t["sid"].isin(train_sids).to_numpy()
    ctx = t[["surp", "ent"]].to_numpy(float)
    parts = [feat.X, (ctx - ctx[tr].mean(0)) / (ctx[tr].std(0) + 1e-9)]
    if rich:
        with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
            ntok = d["n_tokens"].astype(np.float64)
        sid = t["sid"].to_numpy()
        same_prev = np.r_[False, sid[1:] == sid[:-1]]
        same_next = np.r_[sid[:-1] == sid[1:], False]
        word_strs = []
        for wj in reg["words_json"]:
            word_strs.extend(json.loads(wj))
        assert len(word_strs) == len(t)
        is_title = np.array([1.0 if (len(w) > 0 and w[0].isupper()) else 0.0 for w in word_strs])
        is_upper = np.array([1.0 if (len(w) > 1 and w.isupper()) else 0.0 for w in word_strs])
        has_digit = np.array([1.0 if any(c.isdigit() for c in w) else 0.0 for w in word_strs])
        has_comma = np.array([1.0 if "," in w else 0.0 for w in word_strs])
        has_period = np.array([1.0 if re.search(r"[.!?]$", w) else 0.0 for w in word_strs])
        has_quote = np.array([1.0 if any(c in w for c in "\"'()-;:") else 0.0 for w in word_strs])
        log_len = np.log1p(t["length"].to_numpy(float))
        surp_z = (ctx[:, 0] - ctx[tr, 0].mean()) / (ctx[tr, 0].std() + 1e-9)
        ent_z = (ctx[:, 1] - ctx[tr, 1].mean()) / (ctx[tr, 1].std() + 1e-9)
        extra = [ntok, log_len, surp_z ** 2 - 1.0, ent_z ** 2 - 1.0,
                 is_title, is_upper, has_digit, has_comma, has_period, has_quote]
        for H in (hid12, hid20):
            Hn = H.astype(np.float32)
            Hn = Hn / (np.linalg.norm(Hn, axis=1, keepdims=True) + 1e-8)
            cos_prev = np.zeros(len(t), np.float32)
            cos_prev[1:] = (Hn[1:] * Hn[:-1]).sum(1) * same_prev[1:]
            cos_next = np.zeros(len(t), np.float32)
            cos_next[:-1] = (Hn[:-1] * Hn[1:]).sum(1) * same_next[:-1]
            cos_ctx = np.zeros(len(t), np.float32)
            start = np.searchsorted(sid, np.arange(len(reg)))
            nw_ = np.bincount(sid, minlength=len(reg))
            for s in range(len(reg)):
                a, b = start[s], start[s] + nw_[s]
                hs = Hn[a:b]
                if len(hs) > 1:
                    cs = np.cumsum(hs, axis=0)[:-1]
                    cs = cs / (np.linalg.norm(cs, axis=1, keepdims=True) + 1e-8)
                    cos_ctx[a + 1:b] = (hs[1:] * cs).sum(1)
            extra.extend([cos_prev.astype(float), cos_next.astype(float), cos_ctx.astype(float)])
        E = np.column_stack(extra)
        E = (E - E[tr].mean(0)) / (E[tr].std(0) + 1e-9)
        parts.append(E)

    U = np.concatenate(parts, 1).astype(np.float32)
    tsid = t["sid"].to_numpy()
    n_s = int(tsid.max()) + 1
    start = np.searchsorted(tsid, np.arange(n_s))
    nw = np.bincount(tsid, minlength=n_s)
    L = int(nw.max())
    X = np.zeros((n_s, L, U.shape[1]), np.float32)
    for s in range(n_s):
        X[s, :nw[s]] = U[start[s]:start[s] + nw[s]]
    return X, nw


def load_dev():
    """Load full ZuCo 1.0+2.0 development split only (strictly excludes locked test sentences)."""
    words = pd.read_pickle(S / "data/prepared/words.pkl")
    words = words[words["split"] == "dev"].reset_index(drop=True)
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)
    return words, arrays, reg, t, hid12, hid20


# ---------------------------------------------------------------------------- dual-view EEG fold container
class Fold4:
    """Fold container with train-only per-subject z-score, optional within-rec centred PCA, and block metadata."""

    def __init__(self, fold, signal, spec, p_scale, words, arrays, reg, rec_pca: bool = False):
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
                ok &= signal_ok(nm, w, arrays)
        else:
            ok = signal_ok(signal, w, arrays)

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
        tr_rec_codes, _ = pd.factorize(self.wo.loc[tr, "rec"], sort=False)
        tr_rec_id = tr_rec_codes.astype(np.int64)
        n_tr_rec = int(tr_rec_id.max()) + 1

        def make_y(Z, k, p):
            if k is None or k >= Z.shape[1]:
                Y = Z.astype(np.float32)
            else:
                Ztr = Z[tr].astype(np.float64)
                if rec_pca:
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
                Z = subject_zscore(signal_matrix(nm, rows, arrays), self.subj, tr)
                yk = make_y(Z, k, ps)
                self.blocks[nm] = (off, off + yk.shape[1])
                off += yk.shape[1]
                parts.append(yk)
                del Z
            self.Y = np.concatenate(parts, axis=1)
        else:
            Z = subject_zscore(signal_matrix(signal, rows, arrays), self.subj, tr)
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


# ---------------------------------------------------------------------------- ResMLP-3blk encoder & Stage 1-2 training
class ResEnc(nn.Module):
    """Shared text-only forward encoder (ResMLP-3blk) with sliding word window and 64-d bottleneck."""

    def __init__(self, d_in, d_eeg, d_phi=64, hidden=256, win=3, n_blocks=3, drop=0.20, ln_phi=False):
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


def train_res(F, X_text, nw, *, d_phi=64, hidden=256, win=3, n_blocks=3, drop=0.20,
              ln_phi=False, wd=1e-4, alpha_mse=1.0, con_lr=1e-3, patience=3,
              rec_mse=False, rec_P0=True, seed=0):
    """Stage 1 (MSE warm-start) + Stage 2 (within-recording centred P_0 InfoNCE + MSE)."""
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
                bt = (torch.from_numpy(cat).to(DEV), torch.from_numpy(gid).to(DEV),
                      torch.from_numpy(cnt).to(DEV), len(sel))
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
