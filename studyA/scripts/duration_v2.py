"""Gaze-duration residualisation control for TRACE-v2 (exact analogue of duration_hier.py).

Regresses gaze durations (GAZE_Y: log_ffd, log_gd, log_trt, log_nfix; per-reader z-scored; fit
strictly on training words) out of per-reader z-scored EEG BEFORE PCA, then retrains TRACE-v2
(3-stream single-seed: jw3 + jw5 + band, using the exact locked dev 3-stream weights) on the
residualised EEG and evaluates on the locked test set with 4,000 crossed sentence x reader bootstrap.

Variants:
  - none : raw EEG (reproduces 3-stream single-seed TRACE-v2)
  - band : Band_TRT and Band_FFD duration-residualised; FRP raw
  - both : FRP, Band_TRT, and Band_FFD all duration-residualised

Usage:
  python studyA/scripts/duration_v2.py  -> studyA/runs/duration_v2/results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studyA/scripts"), str(ROOT / "scripts"), str(ROOT)]
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore  # noqa: E402
from e2t.features import GAZE_Y, text_feature_table  # noqa: E402
from opt_trace import build_text_inputs  # noqa: E402
from opt_ah4 import rec_center_np  # noqa: E402
from opt_ah5 import train_res  # noqa: E402
from dev_v2_cv import JOINT_LAMS, JOINT_SPEC, RES_KW, fit_ridge_eb_gpu  # noqa: E402
from test_v2 import fit_dev_3stream_weights  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "duration_v2"
DEV = torch.device("cuda:0")


def gpu_pca(Z_fit_64, k):
    sub = Z_fit_64[:: max(1, len(Z_fit_64) // 30000)].astype(np.float32)
    with torch.no_grad():
        _, _, vt = torch.linalg.svd(torch.from_numpy(sub).to(DEV), full_matrices=False)
        return vt[:k].T.cpu().numpy().astype(np.float32)


class DurFold:
    """Fold4-equivalent with optional gaze-duration residualisation before PCA."""

    def __init__(self, signal, spec, p_scale, words, arrays, reg, *, rec_pca=False, res_sigs=()):
        dev_sids = set(reg.loc[reg["split"] == "dev", "sid"].astype(int))
        test_sids = set(reg.loc[reg["split"] == "test", "sid"].astype(int))
        self.train_sids = dev_sids
        self.eval_sids = test_sids
        w = words
        subjs = sorted(w["subject"].unique())
        smap = {s: i for i, s in enumerate(subjs)}
        subj_all = w["subject"].map(smap).to_numpy()
        is_tr = w["sid"].isin(dev_sids).to_numpy()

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

        # Build per-reader z-scored gaze design matrix C (fit strictly on training words)
        g = self.wo[list(GAZE_Y)].to_numpy(float)
        g = np.where(np.isfinite(g), g, np.nanmean(g[tr], 0))
        C_gaze = np.c_[subject_zscore(g, self.subj, tr).astype(np.float64), np.ones(len(g))]

        self.r2 = {}

        def make_y(nm, k, p):
            Z = subject_zscore(signal_matrix(nm, rows, arrays), self.subj, tr)
            if nm in res_sigs:
                Z64 = Z.astype(np.float64)
                B = np.linalg.lstsq(C_gaze[tr], Z64[tr], rcond=None)[0]
                Zr = (Z64 - C_gaze @ B).astype(np.float32)
                r2 = 1.0 - ((Z64[tr] - C_gaze[tr] @ B) ** 2).sum() / ((Z64[tr] - Z64[tr].mean(0)) ** 2).sum()
                self.r2[nm] = float(r2)
                Z = Zr
                del Z64
            Ztr = Z[tr].astype(np.float64)
            zm = Ztr.mean(0)
            Zfit = rec_center_np(Ztr, tr_rec_id, n_tr_rec) if rec_pca else (Ztr - zm)
            V = gpu_pca(Zfit, k)
            del Ztr, Zfit
            Y = np.empty((len(Z), k), np.float32)
            zm32 = zm.astype(np.float32)
            for b in range(0, len(Z), 50000):
                Y[b:b + 50000] = (Z[b:b + 50000] - zm32) @ V
            del Z
            sd = (rec_center_np(Y[tr].astype(np.float64), tr_rec_id, n_tr_rec).std(0).astype(np.float32)
                  if rec_pca else Y[tr].std(0)) + 1e-9
            if p == 0.0:
                return (Y / (sd.mean() + 1e-9)).astype(np.float32)
            return (Y / (sd ** p) / (sd ** (1.0 - p)).mean()).astype(np.float32)

        self.blocks = {}
        if signal == "joint":
            parts = []
            off = 0
            for nm, (k, ps) in spec.items():
                yk = make_y(nm, k, ps)
                self.blocks[nm] = (off, off + yk.shape[1])
                off += yk.shape[1]
                parts.append(yk)
            self.Y = np.concatenate(parts, axis=1)
        else:
            self.Y = make_y(signal, spec, p_scale)
            self.blocks[signal] = (0, self.Y.shape[1])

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


def score_simple(F, H, nw, W0, D, P_u):
    W_u = W0[None] + D
    A = np.zeros((len(F.wo), W0.shape[0]), np.float64)
    for u in range(F.n_subj):
        m = (~F.tr) & (F.subj == u)
        if m.any():
            A[m] = F.Y[m].astype(np.float64) @ P_u[u] @ W_u[u].T

    def ev(rec, nmax=None):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        p = F.pos[ix]
        if nmax is not None:
            ix, p = ix[p < nmax], p[p < nmax]
        a = A[ix]
        return p, (a - a.mean(0)) if len(ix) else a

    out = {}
    for rec, m in F.meta.iterrows():
        q = int(m["sid"])
        pool = F.pools[q]
        if len(pool) < 2:
            continue
        TC = H[pool, : int(nw[q])]
        p, a = ev(rec)
        item = {"sid": q, "pool": pool, "real": np.einsum("kmd,md->k", TC[:, p], a) if len(p) else np.zeros(len(pool))}
        nb = F.near.get(rec)
        if nb is not None:
            pn, an = ev(nb, nmax=TC.shape[1])
            item["near"] = np.einsum("kmd,md->k", TC[:, pn], an) if len(pn) else np.zeros(len(pool))
        out[rec] = item
    return out


def nra_sc(s, pool, q):
    t_ = int(np.flatnonzero(pool == q)[0])
    rank = 1 + (s > s[t_]).sum() + ((s == s[t_]).sum() - 1) / 2
    return (len(s) - rank) / (len(s) - 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    w_v2 = fit_dev_3stream_weights()
    words = pd.read_pickle(S / "data/prepared/words.pkl")
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)
    dev_sids = set(reg.loc[reg["split"] == "dev", "sid"].astype(int))
    X, nw = build_text_inputs(reg, t, hid12, hid20, dev_sids, rich=False)

    variants = {
        "none": (),
        "band": ("band", "band_ffd"),
        "both": ("frp", "band", "band_ffd"),
    }
    rows = []
    info = {}
    for vname, rsigs in variants.items():
        Fj = DurFold("joint", JOINT_SPEC, 0.0, words, arrays, reg, rec_pca=False, res_sigs=rsigs)
        Fb = DurFold("band", 64, 1.0, words, arrays, reg, rec_pca=True, res_sigs=rsigs)
        info[vname] = {"joint_r2": Fj.r2, "band_r2": Fb.r2}

        H3, W3, b3, _ = train_res(Fj, X, nw, win=3, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
        D3, P3, _ = fit_ridge_eb_gpu(Fj, H3, W3, b3, Fj.tr, block_lams=JOINT_LAMS)
        sc3 = score_simple(Fj, H3, nw, W3, D3, P3)

        H5, W5, b5, _ = train_res(Fj, X, nw, win=5, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
        D5, P5, _ = fit_ridge_eb_gpu(Fj, H5, W5, b5, Fj.tr, block_lams=JOINT_LAMS)
        sc5 = score_simple(Fj, H5, nw, W5, D5, P5)

        Hb, Wb, bb, _ = train_res(Fb, X, nw, win=3, rec_mse=True, rec_P0=True, seed=0, **RES_KW)
        Db, Pb, _ = fit_ridge_eb_gpu(Fb, Hb, Wb, bb, Fb.tr, block_lams={"band": 300.0})
        scb = score_simple(Fb, Hb, nw, Wb, Db, Pb)

        for rec, d3 in sc3.items():
            q, pool = d3["sid"], d3["pool"]
            r = {"method": vname, "rec": rec, "sid": q}
            s_real = w_v2["jw3"] * d3["real"] + w_v2["jw5"] * sc5[rec]["real"] + w_v2["band"] * scb[rec]["real"]
            r["real"] = nra_sc(s_real, pool, q)
            if "near" in d3 and "near" in sc5[rec] and "near" in scb[rec]:
                s_near = w_v2["jw3"] * d3["near"] + w_v2["jw5"] * sc5[rec]["near"] + w_v2["band"] * scb[rec]["near"]
                r["near"] = nra_sc(s_near, pool, q)
                r["real@near"] = r["real"]
            rows.append(r)
        print(f"  [{vname}] done ({time.time() - t0:.1f}s) r2={info[vname]}", flush=True)
        del Fj, Fb

    df = pd.DataFrame(rows)
    reader = lambda r: r.split(":")[0].split("_")[0] + "_" + r.split(":")[0].split("_")[-1]
    sents = sorted(df["sid"].unique())
    cb = Crossed(sents, sorted(df["rec"].map(reader).unique()))
    piv = {m: g.reset_index(drop=True) for m, g in df.groupby("method")}
    Xm = lambda m, c: cb.matrix(piv[m], c)
    out = {"info": info, "weights": w_v2, "minutes": round((time.time() - t0) / 60.0, 2)}
    for v in variants:
        out[f"level:{v}"] = cb.stat([(1, Xm(v, "real"))])
        out[f"real-near:{v}"] = cb.stat([(1, Xm(v, "real@near")), (-1, Xm(v, "near"))])
        out[f"near:{v}"] = cb.stat([(1, Xm(v, "near"))])
        if v != "none":
            out[f"{v}-none"] = cb.stat([(1, Xm(v, "real")), (-1, Xm("none", "real"))])
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))
    for k, v in out.items():
        if isinstance(v, dict) and "est" in v:
            print(f"  {k:16s} {v['est']:+.4f} crossed [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
