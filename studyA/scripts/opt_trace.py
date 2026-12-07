"""Dev-only optimization probes for TRACE (strictly excludes locked test set at load time).

All models preserve word-centred scoring S_w(c) = sum_{i in F} phi_i(c)' (e_{u,i} - ebar_u)
and evaluate BOTH real EEG and temporal-neighbour EEG on development folds so any shortcut is
detected immediately.

Usage:
  python studyA/scripts/opt_trace.py --fold 0 --exps M1_joint_128 M2_lin_512 M3_st_bilin ...
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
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
from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore  # noqa: E402
from e2t.features import TextFeaturizer, text_feature_table  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "dev_opt"
DEV = torch.device("cuda:0")


# ------------------------------------------------------------------------------------ text features
def build_text_inputs(reg, t, hid12, hid20, train_sids, rich=False):
    """Pure-text word features; all standardisation fit strictly on training sentences."""
    feat = TextFeaturizer(t, hid12, sorted(train_sids), n_pcs=0, families=("surface",), quadratic=True)
    tr = t["sid"].isin(train_sids).to_numpy()
    ctx = t[["surp", "ent"]].to_numpy(float)
    parts = [feat.X, (ctx - ctx[tr].mean(0)) / (ctx[tr].std(0) + 1e-9)]
    if rich:
        # Low-dim pure-text psycholinguistic & orthographic ERP predictors
        with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
            ntok = d["n_tokens"].astype(np.float64)
        sid = t["sid"].to_numpy()
        same_prev = np.r_[False, sid[1:] == sid[:-1]]
        same_next = np.r_[sid[:-1] == sid[1:], False]

        # Word surface strings from registry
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

        extra = [
            ntok, log_len, surp_z ** 2 - 1.0, ent_z ** 2 - 1.0,
            is_title, is_upper, has_digit, has_comma, has_period, has_quote,
        ]
        # N400-style scalar semantic cosine similarity to previous / next word and sentence prefix
        for H in (hid12, hid20):
            Hn = H.astype(np.float32)
            Hn = Hn / (np.linalg.norm(Hn, axis=1, keepdims=True) + 1e-8)
            cos_prev = np.zeros(len(t), np.float32)
            cos_prev[1:] = (Hn[1:] * Hn[:-1]).sum(1) * same_prev[1:]
            cos_next = np.zeros(len(t), np.float32)
            cos_next[:-1] = (Hn[:-1] * Hn[1:]).sum(1) * same_next[:-1]
            # cosine with running prefix mean inside sentence
            cos_ctx = np.zeros(len(t), np.float32)
            start = np.searchsorted(sid, np.arange(len(reg)))
            nw = np.bincount(sid, minlength=len(reg))
            for s in range(len(reg)):
                a, b = start[s], start[s] + nw[s]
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


# ------------------------------------------------------------------------------------ data loader
def load_dev():
    words = pd.read_pickle(S / "data/prepared/words.pkl")
    words = words[words["split"] == "dev"].reset_index(drop=True)  # LOCKED TEST EXCLUDED
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)
    return words, arrays, reg, t, hid12, hid20


class DevFold:
    """Dev-only fold data with raw z-scored EEG (no lossy PCA) + optional PCs."""

    def __init__(self, fold, signal, words, arrays, reg):
        dev = reg[reg["split"] == "dev"]
        self.eval_sids = set(dev.loc[dev["fold"] == fold, "sid"].astype(int))
        self.train_sids = set(dev["sid"].astype(int)) - self.eval_sids
        assert not (self.train_sids & self.eval_sids)
        self.signal = signal
        w = words
        subjs = sorted(w["subject"].unique())
        self.n_subj = len(subjs)
        smap = {s: i for i, s in enumerate(subjs)}
        subj_all = w["subject"].map(smap).to_numpy()
        is_tr = w["sid"].isin(self.train_sids).to_numpy()

        if signal == "joint":
            ok = (signal_ok("frp", w, arrays)
                  & signal_ok("band", w, arrays)
                  & signal_ok("band_ffd", w, arrays))
            rows = w["row"].to_numpy()[ok]
            Z_frp = subject_zscore(signal_matrix("frp", rows, arrays), subj_all[ok], is_tr[ok])
            Z_bt = subject_zscore(signal_matrix("band", rows, arrays), subj_all[ok], is_tr[ok])
            Z_bf = subject_zscore(signal_matrix("band_ffd", rows, arrays), subj_all[ok], is_tr[ok])
            self.Z_parts = {"frp": Z_frp, "band": Z_bt, "band_ffd": Z_bf}
            self.Z = None
        else:
            ok = signal_ok(signal, w, arrays)
            rows = w["row"].to_numpy()[ok]
            self.Z = subject_zscore(signal_matrix(signal, rows, arrays), subj_all[ok], is_tr[ok])
            self.Z_parts = None

        self.wo = w[ok].reset_index(drop=True)
        self.tr = is_tr[ok]
        self.subj = subj_all[ok].astype(np.int64)
        self.sid = self.wo["sid"].to_numpy(np.int64)
        self.pos = self.wo["word_pos"].to_numpy(np.int64)
        self.pools = make_pools(reg)
        self.n_words = dict(zip(reg["sid"].astype(int), reg["n_words"].astype(int)))

        ev_all = w[~is_tr]
        meta = ev_all.groupby("rec").agg(sid=("sid", "first"), subject=("subject", "first"),
                                         file=("file", "first"), sent_idx=("sent_idx", "first"))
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

    def get_pcs(self, n_pcs):
        assert self.Z is not None
        Ztr = self.Z[self.tr].astype(np.float64)
        zm = Ztr.mean(0)
        _, _, vt = np.linalg.svd(Ztr[:: max(1, len(Ztr) // 30000)] - zm, full_matrices=False)
        del Ztr
        V = vt[:n_pcs].T.astype(np.float32)
        Y = np.empty((len(self.Z), n_pcs), np.float32)
        for b in range(0, len(self.Z), 50000):
            Y[b:b + 50000] = (self.Z[b:b + 50000] - zm.astype(np.float32)) @ V
        sd = Y[self.tr].std(0) + 1e-9
        return (Y / sd).astype(np.float32)


# ------------------------------------------------------------------------------------ scoring
def score_eval(F: DevFold, E_eval_all, PRED, nw):
    """Word-centred scoring: S_w(c) = sum_i PRED[c, p_i] . (E_i - mean_i E_i)."""
    def centred(rec, n_max=None):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        p = F.pos[ix]
        if n_max is not None:
            ix, p = ix[p < n_max], p[p < n_max]
        a = E_eval_all[ix]
        return p, (a - a.mean(0)) if len(ix) else a

    out = []
    nras, nears = [], []
    for rec, m in F.meta.iterrows():
        q = int(m["sid"])
        pool = F.pools[q]
        if len(pool) < 2:
            continue
        T = PRED[pool, :nw[q]]
        p, a = centred(rec)
        real = np.einsum("kmd,md->k", T[:, p], a) if len(p) else np.zeros(len(pool))
        ti = int(np.flatnonzero(pool == q)[0])
        rk = 1 + np.sum(real > real[ti]) + (np.sum(real == real[ti]) - 1) / 2
        nras.append((len(pool) - rk) / (len(pool) - 1))
        r = {"rec": rec, "subject": m["subject"], "sid": q, "pool": pool, "true_idx": ti, "real": real}
        nb = F.near.get(rec)
        if nb is not None:
            pn, an = centred(nb, n_max=F.n_words[q])
            nr = np.einsum("kmd,md->k", T[:, pn], an) if len(pn) else np.zeros(len(pool))
            r["near"] = nr
            rkn = 1 + np.sum(nr > nr[ti]) + (np.sum(nr == nr[ti]) - 1) / 2
            nears.append((len(pool) - rkn) / (len(pool) - 1))
        out.append(r)
    return out, float(np.mean(nras)), float(np.mean(nears))


# ------------------------------------------------------------------------------------ architectures
class TextTower(nn.Module):
    """Windowed MLP (win=3 or 5) or BiGRU text encoder -> R^d."""

    def __init__(self, d_in, d_out=64, hidden=256, win=3, kind="mlp", drop=0.1):
        super().__init__()
        self.kind, self.win = kind, win
        if kind == "mlp":
            self.net = nn.Sequential(
                nn.Linear(win * d_in, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, d_out),
            )
        elif kind == "mlp_gru":
            self.gru = nn.GRU(d_in, 128, batch_first=True, bidirectional=True)
            self.net = nn.Sequential(
                nn.Linear(win * d_in + 256, hidden), nn.GELU(), nn.Dropout(drop),
                nn.Linear(hidden, d_out),
            )
        else:
            raise ValueError(kind)

    def _window(self, U):
        B, L, D = U.shape
        r = self.win // 2
        pad = torch.zeros(B, r, D, device=U.device, dtype=U.dtype)
        Up = torch.cat([pad, U, pad], dim=1)
        return torch.cat([Up[:, k:k + L] for k in range(self.win)], dim=-1)

    def forward(self, U, lens):
        w = self._window(U)
        if self.kind == "mlp":
            return self.net(w)
        pk = nn.utils.rnn.pack_padded_sequence(U, lens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = nn.utils.rnn.pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=U.shape[1])
        return self.net(torch.cat([w, h], dim=-1))


class LinearEEGTower(nn.Module):
    """Strictly LINEAR in centered EEG z_{u,i}: e_{u,i} = (G0 + dG_u)^T z_{u,i}.
    Guarantees exact cancellation of recording offsets and zero expectation under constant EEG."""

    def __init__(self, d_eeg, d_out, n_subj, rank_u=0, drop=0.1):
        super().__init__()
        self.rank_u = rank_u
        self.drop = nn.Dropout(drop)
        self.G0 = nn.Parameter(torch.empty(d_eeg, d_out))
        nn.init.xavier_uniform_(self.G0)
        if rank_u > 0:
            self.U = nn.Parameter(torch.zeros(n_subj, d_eeg, rank_u))
            self.V = nn.Parameter(torch.empty(n_subj, rank_u, d_out))
            nn.init.normal_(self.V, std=0.02)
        else:
            self.dG = nn.Parameter(torch.zeros(n_subj, d_eeg, d_out))

    def forward(self, z, subj):
        # z: [N, d_eeg], subj: [N]
        zd = self.drop(z)
        out = zd @ self.G0
        if self.rank_u > 0:
            # (N, d_eeg) x (N, d_eeg, r) -> (N, r) x (N, r, d_out)
            h = torch.einsum("nd,ndr->nr", zd, self.U[subj])
            out = out + torch.einsum("nr,nro->no", h, self.V[subj])
        else:
            out = out + torch.einsum("nd,ndo->no", zd, self.dG[subj])
        return out

    def subj_reg(self):
        if self.rank_u > 0:
            return (self.U ** 2).sum() + (self.V ** 2).sum()
        return (self.dG ** 2).sum()

    def base_reg(self):
        return (self.G0 ** 2).sum()


class SpatioTemporalLinearEEGTower(nn.Module):
    """2D neurophysiological factorized linear EEG filter directly on raw [C, T] (FRP: 105x30; Band: 8x105).

    For subject u and centered 2D EEG Z [N, C, T]:
      H = (S0 + dS_u)^T Z (T0 + dT_u)  in R^{ks x kt}
      e = (W0 + dW_u)^T vec(H)         in R^{d_out}
    Still 100% EXACTLY LINEAR in Z_{u,i} = Y_{u,i} - Ybar_u!
    """

    def __init__(self, C, T, ks, kt, d_out, n_subj, drop=0.15):
        super().__init__()
        self.C, self.T = C, T
        self.drop = nn.Dropout(drop)
        self.S0 = nn.Parameter(torch.empty(C, ks))
        self.T0 = nn.Parameter(torch.empty(T, kt))
        self.W0 = nn.Parameter(torch.empty(ks * kt, d_out))
        nn.init.xavier_uniform_(self.S0)
        nn.init.xavier_uniform_(self.T0)
        nn.init.xavier_uniform_(self.W0)
        self.dS = nn.Parameter(torch.zeros(n_subj, C, ks))
        self.dT = nn.Parameter(torch.zeros(n_subj, T, kt))
        self.dW = nn.Parameter(torch.zeros(n_subj, ks * kt, d_out))

    def forward(self, z_flat, subj):
        Z = self.drop(z_flat).view(-1, self.C, self.T)
        S = self.S0[None] + self.dS[subj]                       # [N, C, ks]
        T = self.T0[None] + self.dT[subj]                       # [N, T, kt]
        H = torch.einsum("nct,nck,ntl->nkl", Z, S, T).reshape(len(Z), -1)
        W = self.W0[None] + self.dW[subj]                       # [N, ks*kt, d_out]
        return torch.einsum("nm,nmo->no", H, W)

    def subj_reg(self):
        return (self.dS ** 2).sum() + (self.dT ** 2).sum() + (self.dW ** 2).sum()

    def base_reg(self):
        return (self.S0 ** 2).sum() + (self.T0 ** 2).sum() + (self.W0 ** 2).sum()


class JointMultiSignalLinearEEGTower(nn.Module):
    """Joint 2D bilinear linear EEG tower over FRP (105x30) + band_trt (8x105) + band_ffd (8x105).
    100% linear in centered EEG of each modality!"""

    def __init__(self, d_out, n_subj, drop=0.15):
        super().__init__()
        self.frp = SpatioTemporalLinearEEGTower(105, 30, 32, 16, d_out, n_subj, drop=drop)
        self.bt = SpatioTemporalLinearEEGTower(8, 105, 8, 32, d_out, n_subj, drop=drop)
        self.bf = SpatioTemporalLinearEEGTower(8, 105, 8, 32, d_out, n_subj, drop=drop)

    def forward(self, z_dict, subj):
        return (self.frp(z_dict["frp"], subj)
                + self.bt(z_dict["band"], subj)
                + self.bf(z_dict["band_ffd"], subj))

    def subj_reg(self):
        return self.frp.subj_reg() + self.bt.subj_reg() + self.bf.subj_reg()

    def base_reg(self):
        return self.frp.base_reg() + self.bt.base_reg() + self.bf.base_reg()


class CentredNonlinearEEGTower(nn.Module):
    """Spatio-temporal linear trunk + mild residual MLP on centered EEG (re-centred per recording)."""

    def __init__(self, C, T, ks, kt, d_out, n_subj, drop=0.15):
        super().__init__()
        self.lin = SpatioTemporalLinearEEGTower(C, T, ks, kt, d_out, n_subj, drop=drop)
        self.S0 = nn.Parameter(torch.empty(C, ks))
        self.T0 = nn.Parameter(torch.empty(T, kt))
        nn.init.xavier_uniform_(self.S0)
        nn.init.xavier_uniform_(self.T0)
        self.mlp = nn.Sequential(
            nn.Linear(ks * kt, 128), nn.LayerNorm(128), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(128, d_out),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.C, self.T = C, T

    def forward(self, z_flat, subj):
        Z = z_flat.view(-1, self.C, self.T)
        h = torch.einsum("nct,ck,tl->nkl", Z, self.S0, self.T0).reshape(len(Z), -1)
        return self.lin(z_flat, subj) + self.mlp(h)

    def subj_reg(self):
        return self.lin.subj_reg()

    def base_reg(self):
        return self.lin.base_reg() + (self.S0 ** 2).sum() + (self.T0 ** 2).sum()


# ------------------------------------------------------------------------------------ training loop
def prepare_centered_eeg(F: DevFold, eeg_array):
    """Center EEG per recording across its valid words (exact cancellation of constant offsets)."""
    out = np.zeros_like(eeg_array, dtype=np.float32)
    for rows in list(F.tr_rows.values()) + list(F.ev_rows.values()):
        x = eeg_array[rows]
        out[rows] = x - x.mean(0, keepdims=True)
    return out


def train_dual_tower(F: DevFold, X_text, nw, eeg_input, text_tower, eeg_tower,
                     *, lr=1e-3, wd=1e-4, lam_subj=1e-3, lam_base=1e-5,
                     word_con_w=0.0, rec_center_out=False, seed=0, max_ep=40, patience=4):
    """End-to-end contrastive training of text_tower + hierarchical eeg_tower on F.train_sids only."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X_g = torch.from_numpy(X_text).to(DEV)
    lens_g = torch.from_numpy(nw.astype(np.int64)).to(DEV)
    text_tower = text_tower.to(DEV)
    eeg_tower = eeg_tower.to(DEV)
    logtau = torch.zeros((), device=DEV, requires_grad=True)
    logtau_w = torch.tensor(math.log(5.0), device=DEV, requires_grad=True)

    # Pre-centre EEG per recording once (for linear EEG towers, centering input == centering output)
    is_dict = isinstance(eeg_input, dict)
    if is_dict:
        Zc = {k: prepare_centered_eeg(F, v) for k, v in eeg_input.items()}
    else:
        Zc = prepare_centered_eeg(F, eeg_input)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())

    recs = []
    for rec, ix in F.tr_rows.items():
        q = int(F.sid[ix[0]])
        cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids])
        if len(cands) < 2:
            continue
        recs.append((q in val_s, ix, cands, int(np.flatnonzero(cands == q)[0]), int(nw[q])))

    is_v = np.array([r[0] for r in recs])
    tr_ids = np.flatnonzero(~is_v)
    va_ids = np.flatnonzero(is_v)
    NA = np.array([len(r[1]) for r in recs])

    def make_chunks(ids, target_words=4096):
        cut = np.searchsorted(np.cumsum(NA[ids]), np.arange(target_words, NA[ids].sum(), target_words))
        return [c for c in np.split(ids, cut) if len(c)]

    va_chunks = make_chunks(va_ids, 4096)

    def batch_loss(rec_ids, train_mode=True):
        # Gather words across all recordings in rec_ids
        ix_list = [recs[i][1] for i in rec_ids]
        all_ix = np.concatenate(ix_list)
        sub_g = torch.from_numpy(F.subj[all_ix]).to(DEV)
        if is_dict:
            z_g = {k: torch.from_numpy(v[all_ix]).to(DEV) for k, v in Zc.items()}
        else:
            z_g = torch.from_numpy(Zc[all_ix]).to(DEV)

        e_words = eeg_tower(z_g, sub_g)                         # [W, d]
        d_out = e_words.shape[1]

        # Scatter into [B, Lb, d] and optionally re-centre per recording
        B = len(rec_ids)
        Lb = max(recs[i][4] for i in rec_ids)
        Kb = max(len(recs[i][2]) for i in rec_ids)
        Ev = torch.zeros((B, Lb, d_out), device=DEV, dtype=e_words.dtype)
        CA = np.zeros((B, Kb), np.int64)
        MA = np.zeros((B, Kb), bool)
        TA = np.zeros(B, np.int64)

        offset = 0
        w_loss_sum, w_loss_cnt = 0.0, 0
        for b, ri in enumerate(rec_ids):
            _, ix, cands, ti, _ = recs[ri]
            n = len(ix)
            eb = e_words[offset:offset + n]
            offset += n
            if rec_center_out or not train_mode:
                eb = eb - eb.mean(0, keepdim=True)
            else:
                eb = eb - eb.mean(0, keepdim=True)
            pos_b = torch.from_numpy(F.pos[ix]).to(DEV)
            Ev[b, pos_b] = eb
            CA[b, :len(cands)] = cands
            MA[b, :len(cands)] = True
            TA[b] = ti

        CA_g = torch.from_numpy(CA).to(DEV)
        MA_g = torch.from_numpy(MA).to(DEV)
        TA_g = torch.from_numpy(TA).to(DEV)

        # Text forward only on unique candidate sentences in this batch (much faster!)
        uniq_s, inv = torch.unique(CA_g[MA_g], return_inverse=True)
        # Simpler & super fast since n_s=1534: forward all sentences once per batch
        phi_all = text_tower(X_g, lens_g)[:, :Lb]               # [S, Lb, d]
        logits = torch.einsum("bkld,bld->bk", phi_all[CA_g], Ev) * torch.exp(logtau).clamp(max=50.0)
        ce = nnF.cross_entropy(logits.masked_fill(~MA_g, -1e9), TA_g)

        loss = ce
        if word_con_w > 0 and train_mode:
            # Within-recording word-level InfoNCE: match word i's centered EEG to word i's centered text
            # across all fixated words of the same recording (100% immune to session/sentence shortcuts!)
            tau_w = torch.exp(logtau_w).clamp(max=50.0)
            w_terms = []
            offset = 0
            for b, ri in enumerate(rec_ids):
                _, ix, cands, ti, _ = recs[ri]
                n = len(ix)
                if n < 3:
                    offset += n
                    continue
                q = int(cands[ti])
                pos_b = torch.from_numpy(F.pos[ix]).to(DEV)
                eb = Ev[b, pos_b]                               # already centred
                tb = phi_all[q, pos_b]
                tb = tb - tb.mean(0, keepdim=True)
                eb_n = nnF.normalize(eb, dim=-1)
                tb_n = nnF.normalize(tb, dim=-1)
                sim = (eb_n @ tb_n.T) * tau_w
                lbl = torch.arange(n, device=DEV)
                w_terms.append(0.5 * (nnF.cross_entropy(sim, lbl) + nnF.cross_entropy(sim.T, lbl)))
                offset += n
            if w_terms:
                loss = loss + word_con_w * torch.stack(w_terms).mean()

        if train_mode:
            loss = loss + lam_subj * eeg_tower.subj_reg() + lam_base * eeg_tower.base_reg()
        return loss, float(ce.detach())

    params = list(text_tower.parameters()) + list(eeg_tower.parameters()) + [logtau, logtau_w]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    best, bad, state = np.inf, 0, None
    t0 = time.time()
    for ep in range(max_ep):
        text_tower.train(); eeg_tower.train()
        for ch in make_chunks(rng.permutation(tr_ids), 4096):
            opt.zero_grad()
            loss, _ = batch_loss(ch, train_mode=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 5.0)
            opt.step()
        text_tower.eval(); eeg_tower.eval()
        with torch.no_grad():
            v_sum, v_n = 0.0, 0
            for ch in va_chunks:
                _, ce_v = batch_loss(ch, train_mode=False)
                v_sum += ce_v * len(ch); v_n += len(ch)
            val_ce = v_sum / v_n
        if val_ce < best - 1e-4:
            best, bad = val_ce, 0
            state = (
                {k: v.detach().cpu().clone() for k, v in text_tower.state_dict().items()},
                {k: v.detach().cpu().clone() for k, v in eeg_tower.state_dict().items()},
                float(logtau.detach()),
            )
        else:
            bad += 1
        if bad >= patience:
            break

    text_tower.load_state_dict({k: v.to(DEV) for k, v in state[0].items()})
    eeg_tower.load_state_dict({k: v.to(DEV) for k, v in state[1].items()})
    text_tower.eval(); eeg_tower.eval()

    # Evaluate on F.ev_rows ONLY
    with torch.no_grad():
        PRED = text_tower(X_g, lens_g).cpu().numpy().astype(np.float64)
        ev_idx = np.flatnonzero(~F.tr)
        E_all = np.zeros((len(F.wo), PRED.shape[-1]), np.float64)
        for b in range(0, len(ev_idx), 8192):
            sl = ev_idx[b:b + 8192]
            sub_g = torch.from_numpy(F.subj[sl]).to(DEV)
            if is_dict:
                z_g = {k: torch.from_numpy(v[sl]).to(DEV) for k, v in Zc.items()}
            else:
                z_g = torch.from_numpy(Zc[sl]).to(DEV)
            E_all[sl] = eeg_tower(z_g, sub_g).cpu().numpy()

    res, nra, near = score_eval(F, E_all, PRED, nw)
    info = {"val_ce": round(best, 5), "epochs": ep + 1, "sec": round(time.time() - t0, 1),
            "tau": round(math.exp(state[2]), 3), "nra": round(nra, 5), "near": round(near, 5),
            "r_minus_n": round(nra - near, 5)}
    return res, info


# ------------------------------------------------------------------------------------ experiment registry
def run_experiment(name, fold, words, arrays, reg, t, hid12, hid20, cache_folds):
    def get_fold(sig):
        if sig not in cache_folds:
            cache_folds[sig] = DevFold(fold, sig, words, arrays, reg)
        return cache_folds[sig]

    if name == "M1_joint_128":
        # Joint contrastive training of phi + linear subject-adaptive EEG tower on 128 PCs
        out = {}
        for sig in ("frp", "band"):
            F = get_fold(sig)
            X, nw = build_text_inputs(reg, t, hid12, hid20, F.train_sids, rich=False)
            Y = F.get_pcs(128)
            tt = TextTower(X.shape[2], d_out=64, hidden=256, win=3)
            et = LinearEEGTower(128, 64, F.n_subj, rank_u=0, drop=0.1)
            res, info = train_dual_tower(F, X, nw, Y, tt, et, lr=1e-3, lam_subj=2e-3, lam_base=1e-4)
            out[sig] = (res, info)
            print(f"  [{name} {sig}] {info}", flush=True)
        return out

    if name == "M2_lin_512":
        # Higher-dim EEG (512 PCs for FRP, full 840 for band) + rank-16 subject adaptation
        out = {}
        for sig, n_pc in (("frp", 512), ("band", 840)):
            F = get_fold(sig)
            X, nw = build_text_inputs(reg, t, hid12, hid20, F.train_sids, rich=False)
            Y = F.Z if n_pc == F.Z.shape[1] else F.get_pcs(n_pc)
            tt = TextTower(X.shape[2], d_out=64, hidden=256, win=3)
            et = LinearEEGTower(Y.shape[1], 64, F.n_subj, rank_u=16, drop=0.15)
            res, info = train_dual_tower(F, X, nw, Y, tt, et, lr=1e-3, lam_subj=2e-3, lam_base=1e-4)
            out[sig] = (res, info)
            print(f"  [{name} {sig}] {info}", flush=True)
        return out

    if name == "M3_st_bilin":
        # 2D neurophysiological factorized linear EEG filter directly on raw 105x30 FRP and 8x105 band!
        out = {}
        for sig, (C, T, ks, kt) in (("frp", (105, 30, 32, 16)), ("band", (8, 105, 8, 32)),
                                    ("band_ffd", (8, 105, 8, 32))):
            F = get_fold(sig)
            X, nw = build_text_inputs(reg, t, hid12, hid20, F.train_sids, rich=False)
            tt = TextTower(X.shape[2], d_out=64, hidden=256, win=3)
            et = SpatioTemporalLinearEEGTower(C, T, ks, kt, 64, F.n_subj, drop=0.15)
            res, info = train_dual_tower(F, X, nw, F.Z, tt, et, lr=1e-3, lam_subj=2e-3, lam_base=1e-4)
            out[sig] = (res, info)
            print(f"  [{name} {sig}] {info}", flush=True)
        return out

    if name == "M4_st_rich_wcon":
        # M3 + rich low-dim psycholinguistic features + 5-word window + within-sentence word contrastive
        out = {}
        for sig, (C, T, ks, kt) in (("frp", (105, 30, 32, 16)), ("band", (8, 105, 8, 32)),
                                    ("band_ffd", (8, 105, 8, 32))):
            F = get_fold(sig)
            X, nw = build_text_inputs(reg, t, hid12, hid20, F.train_sids, rich=True)
            tt = TextTower(X.shape[2], d_out=64, hidden=256, win=5)
            et = SpatioTemporalLinearEEGTower(C, T, ks, kt, 64, F.n_subj, drop=0.15)
            res, info = train_dual_tower(F, X, nw, F.Z, tt, et, lr=1e-3, lam_subj=2e-3, lam_base=1e-4,
                                         word_con_w=0.3)
            out[sig] = (res, info)
            print(f"  [{name} {sig}] {info}", flush=True)
        return out

    if name == "M5_joint_all3":
        # Joint single-tower over FRP + band_trt + band_ffd simultaneously!
        F = get_fold("joint")
        X, nw = build_text_inputs(reg, t, hid12, hid20, F.train_sids, rich=True)
        tt = TextTower(X.shape[2], d_out=64, hidden=256, win=5)
        et = JointMultiSignalLinearEEGTower(64, F.n_subj, drop=0.15)
        res, info = train_dual_tower(F, X, nw, F.Z_parts, tt, et, lr=1e-3, lam_subj=2e-3, lam_base=1e-4,
                                     word_con_w=0.3)
        print(f"  [{name} joint] {info}", flush=True)
        return {"joint": (res, info)}

    if name == "M6_st_nonlin":
        # Test whether mild centred residual nonlinearity on FRP helps over pure linear M3/M4
        F = get_fold("frp")
        X, nw = build_text_inputs(reg, t, hid12, hid20, F.train_sids, rich=True)
        tt = TextTower(X.shape[2], d_out=64, hidden=256, win=5)
        et = CentredNonlinearEEGTower(105, 30, 32, 16, 64, F.n_subj, drop=0.15)
        res, info = train_dual_tower(F, X, nw, F.Z, tt, et, lr=1e-3, lam_subj=2e-3, lam_base=1e-4,
                                     word_con_w=0.3, rec_center_out=True)
        print(f"  [{name} frp] {info}", flush=True)
        return {"frp": (res, info)}

    raise ValueError(name)


def fuse_equal_std(sig_dict):
    """Quick label-free equal-std fusion across signals on a single fold (for fast fold-0 comparison)."""
    by = {}
    sigs = list(sig_dict.keys())
    for s in sigs:
        res, _ = sig_dict[s]
        for r in res:
            d = by.setdefault(r["rec"], {"sid": r["sid"], "pool": r["pool"], "true_idx": r["true_idx"],
                                         "real": {}, "near": {}})
            d["real"][s] = r["real"]
            if "near" in r:
                d["near"][s] = r["near"]
    # std across all candidate scores per signal (label-free!)
    sds = {s: float(np.std(np.concatenate([d["real"][s] for d in by.values() if s in d["real"]]))) + 1e-9
           for s in sigs}
    nras, nears = [], []
    for d in by.values():
        ti = d["true_idx"]
        comb = sum(d["real"][s] / sds[s] for s in sigs if s in d["real"])
        rk = 1 + np.sum(comb > comb[ti]) + (np.sum(comb == comb[ti]) - 1) / 2
        nras.append((len(comb) - rk) / (len(comb) - 1))
        if all(s in d["near"] for s in sigs if s in d["real"]):
            cn = sum(d["near"][s] / sds[s] for s in sigs if s in d["near"])
            rkn = 1 + np.sum(cn > cn[ti]) + (np.sum(cn == cn[ti]) - 1) / 2
            nears.append((len(cn) - rkn) / (len(cn) - 1))
    return float(np.mean(nras)), float(np.mean(nears))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--exps", nargs="+",
                    default=["M1_joint_128", "M2_lin_512", "M3_st_bilin", "M4_st_rich_wcon",
                             "M5_joint_all3", "M6_st_nonlin"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    words, arrays, reg, t, hid12, hid20 = load_dev()
    print(f"Loaded dev data in {time.time() - t0:.1f}s (dev words={len(words)})", flush=True)
    cache_folds = {}
    summary = {}
    for name in args.exps:
        print(f"\n=== {name} (fold {args.fold}) ===", flush=True)
        out = run_experiment(name, args.fold, words, arrays, reg, t, hid12, hid20, cache_folds)
        p = OUT / f"{name}_fold{args.fold}.pkl"
        with p.open("wb") as fh:
            pickle.dump({k: {"results": v[0], "info": v[1]} for k, v in out.items()}, fh)
        s = {k: v[1] for k, v in out.items()}
        if len(out) > 1:
            fnra, fnear = fuse_equal_std(out)
            s["fused_eqstd"] = {"nra": round(fnra, 5), "near": round(fnear, 5), "r_minus_n": round(fnra - fnear, 5)}
            print(f"  --> [{name}] FUSED (eq-std): NRA={fnra:.4f} | near={fnear:.4f} | R-N={fnra - fnear:+.4f}",
                  flush=True)
        summary[name] = s
    (OUT / f"summary_fold{args.fold}.json").write_text(json.dumps(summary, indent=2))
    print("\n=== DONE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
