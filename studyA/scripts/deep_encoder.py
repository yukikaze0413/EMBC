"""Study A, development CV: deep encoding model (A) and the linear reference scored through the same code path.

All models predict the per-reader z-scored EEG projected on 128 training-row PCs and are scored with the
word-centred likelihood S_w(c) = sum_i mu_i(c)' P (y_i - ybar) over the recording's EEG-valid words
(PROTOCOL.md part 2). One process handles one (fold, signal) and loops over configurations, so the EEG is
loaded once. Development EEG only: test rows are dropped at load time.

  python studyA/scripts/deep_encoder.py --fold 0 --signal frp --configs L0chk A_lm0_mlp_reg ...
Writes studyA/runs/dev_deep/<config>/fold<k>_<signal>.pkl (existing files are skipped).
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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore  # noqa: E402
from e2t.features import NUISANCE, TextFeaturizer, text_feature_table  # noqa: E402
from e2t.models import ForwardEEG  # noqa: E402
from sklearn.covariance import ledoit_wolf_shrinkage  # noqa: E402

S = ROOT / "studyA"
DEV = torch.device("cuda:0")
N_PCS, D_PHI, N_LM_PCS, SEED = 128, 64, 64, 0
LR, WD, BATCH_WORDS, PATIENCE, MAX_EP = 1e-3, 1e-4, 4096, 3, 40
GRID = [f"A_lm{lm}_{enc}_{obj}" for lm in (0, 12, 20) for enc in ("mlp", "ctx") for obj in ("reg", "con")]
# PROTOCOL.md part 3: contrastive-stage learning rate and regression term, mlp vs linear encoder (no LM features)
GRID3 = [f"B_{enc}_lr{lr}_a{a}" for enc in ("mlp", "lin") for lr in ("1e-4", "3e-4", "1e-3") for a in (0, 1)]


# ------------------------------------------------------------------------------------------- data
def load():
    words = pd.read_pickle(S / "data/prepared/words.pkl")
    words = words[words["split"] == "dev"].reset_index(drop=True)            # locked test excluded
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)
    return words, arrays, reg, t, {12: hid12, 20: hid20}


class Fold:
    """Everything that does not depend on the model: EEG targets, recordings, pools, neighbours."""

    def __init__(self, fold, signal, words, arrays, reg, t):
        dev = reg[reg["split"] == "dev"]
        self.eval_sids = set(dev.loc[dev["fold"] == fold, "sid"].astype(int))
        self.train_sids = set(dev["sid"].astype(int)) - self.eval_sids
        w = words
        subj = w["subject"].map({s: i for i, s in enumerate(sorted(w["subject"].unique()))}).to_numpy()
        is_tr = w["sid"].isin(self.train_sids).to_numpy()
        ok = signal_ok(signal, w, arrays)
        Z = subject_zscore(signal_matrix(signal, w["row"].to_numpy()[ok], arrays), subj[ok], is_tr[ok])
        self.wo = w[ok].reset_index(drop=True)                                     # EEG-valid words only
        self.tr = is_tr[ok]
        Ztr = Z[self.tr].astype(np.float64)
        self.z_mean = Ztr.mean(0)
        _, _, vt = np.linalg.svd(Ztr[:: max(1, len(Ztr) // 30000)] - self.z_mean, full_matrices=False)
        del Ztr
        self.V = vt[:N_PCS].T.astype(np.float32)                                   # same PCA as ForwardEEG
        Y = np.empty((len(Z), N_PCS), np.float32)
        for b in range(0, len(Z), 50000):
            Y[b:b + 50000] = (Z[b:b + 50000] - self.z_mean.astype(np.float32)) @ self.V
        self.Ypc = Y                                                               # unscaled PCs
        self.sd = Y[self.tr].std(0) + 1e-9
        self.Y = Y / self.sd                                                       # unit train variance
        self.Z = Z
        self.sid = self.wo["sid"].to_numpy()
        self.pos = self.wo["word_pos"].to_numpy()
        self.pools = make_pools(reg)
        self.n_words = dict(zip(reg["sid"].astype(int), reg["n_words"].astype(int)))
        # evaluation recordings are defined on all words (as in run_fold), EEG rows on valid words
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


# ------------------------------------------------------------------------------------------- scoring
def lw_precision(R):
    R = R - R.mean(0)
    n, D = R.shape
    emp = R.T @ R / n
    sh = ledoit_wolf_shrinkage(R[:: max(1, n // 50000)], assume_centered=True)
    return np.linalg.inv((1 - sh) * emp + sh * np.trace(emp) / D * np.eye(D)), float(sh)


def score_fold(F: Fold, E, cand_feat):
    """E [n_ok, d]: per-word evidence (rows of F.wo; only evaluation rows are used). cand_feat(sid) ->
    [n_words, d] candidate-side vectors. S_w(c) = sum_i cand_feat(c)[p_i] . (E_i - mean_i E_i)."""
    cache = {}

    def TC(pool):
        for c in pool:
            if c not in cache:
                cache[c] = cand_feat(int(c))
        return np.stack([cache[c] for c in pool])

    def centred(rec, n_max=None):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        p = F.pos[ix]
        if n_max is not None:
            ix, p = ix[p < n_max], p[p < n_max]
        a = E[ix]
        return p, (a - a.mean(0)) if len(ix) else a

    out = []
    for rec, m in F.meta.iterrows():
        q = int(m["sid"])
        pool = F.pools[q]
        T = TC(pool)
        p, a = centred(rec)
        real = np.einsum("kmd,md->k", T[:, p], a) if len(p) else np.zeros(len(pool))
        r = {"rec": rec, "subject": m["subject"], "sid": q, "pool": pool,
             "true_idx": int(np.flatnonzero(pool == q)[0]), "real": real, "n_eeg": int(len(p))}
        nb = F.near.get(rec)
        if nb is not None:
            pn, an = centred(nb, n_max=F.n_words[q])
            r["near"] = np.einsum("kmd,md->k", T[:, pn], an) if len(pn) else np.zeros(len(pool))
        out.append(r)
    return out


# ------------------------------------------------------------------------------------------- linear check
def run_L0chk(F: Fold, t, hid, reg):
    """EMBC3 L0 (surface features, ridge 1, 128 PCs) through this file's scorer; must equal run_fold's
    scores - bag_scores."""
    feat = TextFeaturizer(t, hid[12], sorted(F.train_sids), n_pcs=16, families=("surface",), quadratic=True)
    T = feat.rows(F.sid, F.pos)
    m = ForwardEEG(1.0, N_PCS, use_nuisance=False).fit(F.Z[F.tr], T[F.tr], np.zeros((F.tr.sum(), 1)))
    A = np.zeros((len(F.wo), T.shape[1]))
    A[~F.tr] = m.evidence(F.Z[~F.tr], None)
    return score_fold(F, A, feat.sentence), {"r2": float(m.r2_text)}


# ------------------------------------------------------------------------------------------- deep model
def word_inputs(t, hid, train_sids, lm):
    """13 surface features (EMBC3 TextFeaturizer) + surprisal, entropy + optional 64 LM PCs; all
    standardisation and PCA fit on training-sentence words only."""
    feat = TextFeaturizer(t, hid[12], sorted(train_sids), n_pcs=0, families=("surface",), quadratic=True)
    tr = t["sid"].isin(train_sids).to_numpy()
    ctx = t[["surp", "ent"]].to_numpy(float)
    parts = [feat.X, (ctx - ctx[tr].mean(0)) / (ctx[tr].std(0) + 1e-9)]
    if lm:
        H = hid[lm].astype(np.float64)
        hm = H[tr].mean(0)
        _, _, vt = np.linalg.svd(H[tr] - hm, full_matrices=False)
        P = (H - hm) @ vt[:N_LM_PCS].T
        parts.append(P / (P[tr].std(0) + 1e-9))
    return np.concatenate(parts, 1).astype(np.float32)


class Enc(nn.Module):
    """phi: words -> R^64 (mlp or linear map on [prev, cur, next], or BiGRU over the sentence), then a
    linear readout."""

    def __init__(self, d_in, kind):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.net = nn.Sequential(nn.Linear(3 * d_in, 256), nn.GELU(), nn.Dropout(0.1),
                                     nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, D_PHI))
        elif kind == "lin":
            self.net = nn.Linear(3 * d_in, D_PHI)
        else:
            self.gru = nn.GRU(d_in, 128, batch_first=True, bidirectional=True)
            self.out = nn.Linear(256, D_PHI)
        self.readout = nn.Linear(D_PHI, N_PCS)

    def forward(self, U, lens):
        if self.kind in ("mlp", "lin"):                         # padding rows are zero, so next/prev = 0
            z = torch.zeros_like(U[:, :1])
            h = self.net(torch.cat([torch.cat([z, U[:, :-1]], 1), U, torch.cat([U[:, 1:], z], 1)], -1))
        else:
            pk = pack_padded_sequence(U, lens.cpu(), batch_first=True, enforce_sorted=False)
            h, _ = pad_packed_sequence(self.gru(pk)[0], batch_first=True, total_length=U.shape[1])
            h = self.out(h)
        return self.readout(h)                                  # [S, L, N_PCS]


def run_A(F: Fold, t, hid, cfg, smoke=False):
    if cfg.startswith("B_"):                                     # part 3: B_<enc>_lr<lr>_a<alpha>
        _, kind, lr_s, a_s = cfg.split("_")
        lm, obj, con_lr, alpha = 0, "con", float(lr_s[2:]), float(a_s[1:])
    else:                                                        # part 2: A_lm<layer>_<enc>_<obj>
        _, lm, kind, obj = cfg.split("_")
        lm, con_lr, alpha = int(lm[2:]), LR, 0.0
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    U = word_inputs(t, hid, F.train_sids, lm)
    tsid = t["sid"].to_numpy()
    n_s = int(tsid.max()) + 1
    start = np.searchsorted(tsid, np.arange(n_s))
    nw = np.bincount(tsid, minlength=n_s)
    L = int(nw.max())
    X = np.zeros((n_s, L, U.shape[1]), np.float32)
    for s in range(n_s):
        X[s, :nw[s]] = U[start[s]:start[s] + nw[s]]
    X, lens = torch.from_numpy(X).to(DEV), torch.from_numpy(nw.astype(np.int64)).to(DEV)
    enc = Enc(U.shape[1], kind).to(DEV)

    trs = np.array(sorted(F.train_sids))
    val_s = set(rng.choice(trs, size=len(trs) // 10, replace=False).tolist())
    tr_idx = np.flatnonzero(F.tr)                                       # rows of F.wo used for fitting
    is_val = np.isin(F.sid[tr_idx], list(val_s))
    fit_i, val_i = tr_idx[~is_val], tr_idx[is_val]
    Yg = torch.from_numpy(F.Y).to(DEV)
    sg, pg = torch.from_numpy(F.sid.astype(np.int64)).to(DEV), torch.from_numpy(F.pos.astype(np.int64)).to(DEV)

    def mse(ix):
        out = enc(X, lens)
        return ((out[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()

    def train_loop(step_batches, val_loss, params, lr=LR):
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=WD)
        best, bad, state, hist = np.inf, 0, None, []
        for ep in range(MAX_EP):
            enc.train()
            for batch in step_batches():
                opt.zero_grad()
                loss = batch()
                loss.backward()
                opt.step()
            enc.eval()
            with torch.no_grad():
                v = float(val_loss())
            hist.append(round(v, 5))
            if v < best - 1e-5:
                best, bad, state = v, 0, {k: x.detach().clone() for k, x in enc.state_dict().items()}
                state["__extra"] = [p.detach().clone() for p in params if p.dim() == 0]
            else:
                bad += 1
            if bad >= PATIENCE or smoke:
                break
        extra = state.pop("__extra")
        enc.load_state_dict(state)
        for p, v in zip([p for p in params if p.dim() == 0], extra):
            p.data.copy_(v)
        return hist

    def reg_batches():
        perm = torch.from_numpy(rng.permutation(fit_i)).to(DEV)
        return [lambda b=b: mse(perm[b:b + BATCH_WORDS]) for b in range(0, len(perm), BATCH_WORDS)]

    vi = torch.from_numpy(val_i).to(DEV)
    info = {"val_mse": train_loop(reg_batches, lambda: mse(vi), list(enc.parameters()))}

    def precision():
        enc.eval()
        with torch.no_grad():
            pred = enc(X, lens)[sg[tr_idx], pg[tr_idx]].cpu().numpy()
        P, sh = lw_precision((F.Y[tr_idx] - pred).astype(np.float64))
        return P, sh

    P, info["shrink"] = precision()

    if obj == "con":
        # candidate-pool cross-entropy on training recordings; logits = S_w with the reg-stage precision,
        # pools restricted to training sentences; early stopping on the held-out training sentences
        recs = []
        for rec, ix in F.tr_rows.items():
            q = int(F.sid[ix[0]])
            cands = np.array([c for c in F.pools[q] if int(c) in F.train_sids])
            if len(cands) < 2:
                continue
            recs.append((q in val_s, ix, cands, int(np.flatnonzero(cands == q)[0])))
        # dense centred evidence per recording [R, L, D] (zero at positions without valid EEG; the evidence
        # is fixed during this stage), padded candidate lists and targets
        R, K = len(recs), max(len(r[2]) for r in recs)
        EvA = np.zeros((R, L, N_PCS), np.float32)
        CA = np.zeros((R, K), np.int64)
        MA = np.zeros((R, K), bool)
        for i, (_, ix, cands, _) in enumerate(recs):
            a = F.Y[ix].astype(np.float64) @ P
            EvA[i, F.pos[ix]] = a - a.mean(0)
            CA[i, :len(cands)] = cands
            MA[i, :len(cands)] = True
        EvA, CA, MA = (torch.from_numpy(x).to(DEV) for x in (EvA, CA, MA))
        TA = torch.tensor([r[3] for r in recs], device=DEV)
        LA = torch.tensor([int(nw[r[2][0]]) for r in recs], device=DEV)          # candidates share n_words
        NA = np.array([len(r[1]) for r in recs])
        logtau = torch.zeros((), device=DEV, requires_grad=True)

        def ce(idx, out=None):
            idx = torch.as_tensor(idx, device=DEV)
            Lb, Kb = int(LA[idx].max()), int(MA[idx].sum(1).max())
            out = (enc(X, lens) if out is None else out)[:, :Lb]                 # [S, Lb, D]
            z = torch.einsum("bkld,bld->bk", out[CA[idx, :Kb]], EvA[idx, :Lb]) * torch.exp(logtau)
            return nn.functional.cross_entropy(z.masked_fill(~MA[idx, :Kb], -1e9), TA[idx])

        def con_step(c):
            if not alpha:
                return ce(c)
            out = enc(X, lens)                                                   # one forward for both terms
            ix = torch.from_numpy(rng.choice(fit_i, BATCH_WORDS, replace=False)).to(DEV)
            return ce(c, out) + alpha * ((out[sg[ix], pg[ix]] - Yg[ix]) ** 2).mean()

        def chunks(ids):
            """Consecutive groups of recordings holding about BATCH_WORDS valid words."""
            cut = np.searchsorted(np.cumsum(NA[ids]), np.arange(BATCH_WORDS, NA[ids].sum(), BATCH_WORDS))
            return [c for c in np.split(ids, cut) if len(c)]

        is_v = np.array([r[0] for r in recs])
        tr_ids, va_chunks = np.flatnonzero(~is_v), chunks(np.flatnonzero(is_v))

        def con_batches():
            return [lambda c=c: con_step(c) for c in chunks(rng.permutation(tr_ids))]

        def con_val():
            return sum(ce(c) * len(c) for c in va_chunks) / sum(len(c) for c in va_chunks)

        info["val_ce"] = train_loop(con_batches, con_val, list(enc.parameters()) + [logtau], lr=con_lr)
        info["tau"] = float(torch.exp(logtau))
        P, info["shrink"] = precision()

    enc.eval()
    with torch.no_grad():
        PRED = enc(X, lens).cpu().numpy().astype(np.float64)
    E = F.Y.astype(np.float64) @ P                                            # P y_i (rows of F.wo)
    info["n_params"] = int(sum(p.numel() for p in enc.parameters()))
    return score_fold(F, E, lambda s: PRED[s, :nw[s]]), info


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--signal", choices=["frp", "band"], required=True)
    ap.add_argument("--configs", nargs="+", default=["L0chk"] + GRID)
    ap.add_argument("--out", default="dev_deep")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    words, arrays, reg, t, hid = load()
    F = Fold(args.fold, args.signal, words, arrays, reg, t)
    print(f"[fold {args.fold} {args.signal}] loaded in {time.time() - t0:.0f}s: {len(F.wo)} EEG words, "
          f"{len(F.meta)} eval recordings", flush=True)
    for cfg in args.configs:
        path = S / "runs" / args.out / cfg / f"fold{args.fold}_{args.signal}.pkl"
        if path.exists():
            print(f"  skip {cfg} (exists)", flush=True)
            continue
        t1 = time.time()
        res, info = run_L0chk(F, t, hid, reg) if cfg == "L0chk" else run_A(F, t, hid, cfg, args.smoke)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump({"results": res, "info": info, "minutes": (time.time() - t1) / 60,
                         "fold": args.fold, "signal": args.signal, "config": cfg}, fh)
        nra = np.mean([(len(r["pool"]) - 1 - np.sum(r["real"] > r["real"][r["true_idx"]])
                        - (np.sum(r["real"] == r["real"][r["true_idx"]]) - 1) / 2) / (len(r["pool"]) - 1)
                       for r in res if len(r["pool"]) > 1])
        short = {k: (v[-4:] if isinstance(v, list) else v) for k, v in info.items()}
        print(f"  {cfg}: single-signal NRA {nra:.4f} | {time.time() - t1:.0f}s | {json.dumps(short)}", flush=True)


if __name__ == "__main__":
    main()
