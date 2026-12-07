"""New-reader (LOSO) closed-form calibration curve for TRACE-v2 (all 30 readers).

For each held-out reader u in turn:
  - Train the 3-stream TRACE-v2 encoders (1 seed each of jw3, jw5, band64) strictly on the
    development sentences of the other 29 readers ONLY.
  - u's EEG is z-scored on u's own recordings (label-free, matching loso_calib.py).
  - For each calibration size k in {0, 5, 10, 20, 50, 100, 200, 400, -1 (all)}, draw random
    subsets of u's dev recordings and fit u's within-recording centred block-Ridge D_u AND
    Empirical-Bayes subject precision P_u (n0_var=2000, n0_corr=20000) in closed form:
      * At k=0 (n_u=0): D_u = 0 and P_u = P_0 automatically (zero-shot unseen reader!).
      * At k>0: smooth EB shrinkage from P_0 to personalized P_u + block-Ridge D_u.
  - Score u's locked test-sentence recordings (real & temporal-neighbour near), fused with the
    locked dev 3-stream conditional-logit weights.

Checkpoints per subject in experiments/runs/loso_v2/subjects/ so runs are resumable.

Usage:
  python experiments/loso_v2.py   -> experiments/runs/loso_v2/{summary.json, per_subject_curve.csv, subjects/*.pkl}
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
from sklearn.covariance import ledoit_wolf_shrinkage

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "scripts"), str(ROOT)]
from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore  # noqa: E402
from e2t.features import text_feature_table  # noqa: E402
from trace_core import build_text_inputs, rec_center_np, train_res  # noqa: E402
from dev_v2_cv import JOINT_LAMS, JOINT_SPEC, N0_CORR, N0_VAR, RES_KW  # noqa: E402
from duration_v2 import gpu_pca  # noqa: E402
from test_v2 import fit_dev_3stream_weights  # noqa: E402

S = ROOT / "experiments"
OUT = S / "runs" / "loso_v2"
DEV = torch.device("cuda:0")
KS = (0, 5, 10, 20, 50, 100, 200, 400, -1)
DRAWS = {0: 1, -1: 1, 400: 3}


class LOSOFoldV2:
    """Training rows: dev sentences of all 29 readers except u. Eval: u's test sentences.
    Calibration pool: u's dev sentences. Uses GPU SVD for fast (<1s) PCA."""

    def __init__(self, u, signal, spec, p_scale, words, arrays, reg, rec_pca=False):
        self.train_sids = set(reg.loc[reg["split"] == "dev", "sid"].astype(int))
        self.eval_sids = set(reg.loc[reg["split"] == "test", "sid"].astype(int))
        w = words[((words["subject"] != u) & words["sid"].isin(self.train_sids)) | (words["subject"] == u)]
        w = w.reset_index(drop=True)
        subjs = sorted(w["subject"].unique())
        smap = {s: i for i, s in enumerate(subjs)}
        subj_all = w["subject"].map(smap).to_numpy()
        is_u = (w["subject"] == u).to_numpy()
        is_tr = w["sid"].isin(self.train_sids).to_numpy() & (~is_u)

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

        def make_y(nm, k, p):
            Z = subject_zscore(signal_matrix(nm, rows, arrays), self.subj, tr)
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
        u_ok = (self.wo["subject"] == u).to_numpy()
        is_test = self.wo["sid"].isin(self.eval_sids).to_numpy()
        self.cal_rows = {rec: np.asarray(ix) for rec, ix in self.wo[u_ok & (~is_test)].groupby("rec").groups.items()}
        self.ev_rows = {rec: np.asarray(ix) for rec, ix in self.wo[u_ok & is_test].groupby("rec").groups.items()}
        self.tr_rows = {rec: np.asarray(ix) for rec, ix in self.wo[self.tr].groupby("rec").groups.items()}
        ev_all = w[is_u & w["sid"].isin(self.eval_sids).to_numpy()]
        self.meta = ev_all.groupby("rec").agg(sid=("sid", "first"), file=("file", "first"), sent_idx=("sent_idx", "first"))
        self.near = {}
        for _, g in self.meta.groupby("file"):
            g = g.sort_values("sent_idx")
            for rec, r in g.iterrows():
                c = g[g["sid"] != r["sid"]]
                self.near[rec] = (c["sent_idx"] - r["sent_idx"]).abs().idxmin() if len(c) else None
        cal_w = w[is_u & w["sid"].isin(self.train_sids).to_numpy()]
        self.cal_minutes = (cal_w.groupby("rec")["TRT"].sum() * 2.0 / 60000.0).to_dict()


def fit_population_prior(F: LOSOFoldV2, H, W0, b0, block_lams):
    """Fit 29-subject residual prior (sd0, C0_reg, P0) on training subjects' within-rec centred residuals."""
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

    # Fit training subjects' D_v so pooled residual covariance matches Stage 3 distribution
    resid = R[F.tr].copy()
    sub_m = F.subj[F.tr]
    phi_m = Phi[F.tr]
    unique_lams = np.unique(lam_vec)
    for v in np.unique(sub_m):
        r = F.tr & (F.subj == v)
        Pc, Rc = Phi_c[r], R_c[r]
        G = Pc.T @ Pc
        RHS = Pc.T @ Rc
        Dv = np.zeros((d_phi, d_eeg), np.float64)
        for lv in unique_lams:
            cols = np.flatnonzero(lam_vec == lv)
            Dv[:, cols] = np.linalg.solve(G + lv * np.eye(d_phi), RHS[:, cols])
        mu = sub_m == v
        resid[mu] = resid[mu] - phi_m[mu] @ Dv
    resid = rec_center_np(resid, F.rec_id[F.tr], F.n_rec)

    n, D_dim = resid.shape
    sd0 = resid.std(0) + 1e-12
    Rn = resid / sd0
    corr0 = (Rn.T @ Rn) / n
    sh0 = float(ledoit_wolf_shrinkage(Rn[:: max(1, n // 50000)], assume_centered=True))
    C0_reg = (1.0 - sh0) * corr0 + sh0 * np.eye(D_dim)
    with torch.no_grad():
        P_corr0 = torch.linalg.inv(torch.from_numpy(C0_reg).to(DEV)).cpu().numpy()
    inv_sd0 = 1.0 / sd0
    P0 = (P_corr0 * inv_sd0[:, None]) * inv_sd0[None, :]
    return Phi, R, Phi_c, R_c, lam_vec, sd0, C0_reg, P0


def calibrate_and_score_stream(F: LOSOFoldV2, H, nw, W0, b0, block_lams, draws_plan, sname, out_scores):
    """Run closed-form within-rec Ridge D_u + EB P_u across all calibration sizes k and draws."""
    Phi, R, Phi_c, R_c, lam_vec, sd0, C0_reg, P0 = fit_population_prior(F, H, W0, b0, block_lams)
    d_phi, d_eeg = W0.shape
    unique_lams = np.unique(lam_vec)
    ev_idx = np.concatenate(list(F.ev_rows.values()))
    Y_ev = F.Y[ev_idx].astype(np.float64)
    A = np.zeros((len(F.wo), d_phi), np.float64)

    # Pre-cache candidate tensors for u's test recordings
    rec_meta = []
    for rec, m in F.meta.iterrows():
        q = int(m["sid"])
        pool = F.pools[q]
        if len(pool) < 2:
            continue
        TC = H[pool, : int(nw[q])]
        nb = F.near.get(rec)
        rec_meta.append((rec, q, pool, TC, nb))

    for k, plans in draws_plan.items():
        for d, recs in enumerate(plans):
            if recs:
                parts = [F.cal_rows[r] for r in recs if r in F.cal_rows]
                cal_i = np.concatenate(parts) if parts else np.array([], np.int64)
            else:
                cal_i = np.array([], np.int64)
            nu = len(cal_i)
            if nu > 0:
                Pc, Rc = Phi_c[cal_i], R_c[cal_i]
                G = Pc.T @ Pc
                RHS = Pc.T @ Rc
                Du = np.zeros((d_phi, d_eeg), np.float64)
                for lv in unique_lams:
                    cols = np.flatnonzero(lam_vec == lv)
                    Du[:, cols] = np.linalg.solve(G + lv * np.eye(d_phi), RHS[:, cols])
                # Within-recording centred calibration residuals for Empirical-Bayes P_u!
                ru = R[cal_i] - Phi[cal_i] @ Du
                ru = rec_center_np(ru, F.rec_id[cal_i], F.n_rec)
                sdu_emp = ru.std(0) + 1e-12
                beta = nu / (nu + N0_VAR)
                alpha = nu / (nu + N0_CORR)
                sdu = (1.0 - beta) * sd0 + beta * sdu_emp
                inv_sdu = 1.0 / sdu
                rnu = ru / sdu_emp
                cu = (rnu.T @ rnu) / nu
                c_hier = (1.0 - alpha) * C0_reg + alpha * cu
                with torch.no_grad():
                    P_cu = torch.linalg.inv(torch.from_numpy(c_hier).to(DEV)).cpu().numpy()
                Pu = (P_cu * inv_sdu[:, None]) * inv_sdu[None, :]
            else:
                Du = np.zeros((d_phi, d_eeg), np.float64)
                Pu = P0

            A[ev_idx] = Y_ev @ Pu @ (W0 + Du).T

            def centred(rec, n_max=None):
                ix = F.ev_rows.get(rec, np.array([], np.int64))
                p = F.pos[ix]
                if n_max is not None:
                    ix, p = ix[p < n_max], p[p < n_max]
                a = A[ix]
                return p, (a - a.mean(0)) if len(ix) else a

            for rec, q, pool, TC, nb in rec_meta:
                p, a = centred(rec)
                e = out_scores.setdefault((k, d, rec), {"sid": q, "pool": pool})
                e[f"real_{sname}"] = np.einsum("kmd,md->k", TC[:, p], a) if len(p) else np.zeros(len(pool))
                if nb is not None:
                    pn, an = centred(nb, n_max=TC.shape[1])
                    e[f"near_{sname}"] = np.einsum("kmd,md->k", TC[:, pn], an) if len(pn) else np.zeros(len(pool))


def run_subject(u, words, arrays, reg, X, nw, w_v2):
    path = OUT / "subjects" / f"{u.replace(':', '_')}.pkl"
    if path.exists():
        return
    t0 = time.time()
    Fj = LOSOFoldV2(u, "joint", JOINT_SPEC, 0.0, words, arrays, reg, rec_pca=False)
    Fb = LOSOFoldV2(u, "band", 64, 1.0, words, arrays, reg, rec_pca=True)

    # Identical calibration draws across all 3 streams (based on union of available cal_recs)
    cal_recs = sorted(set(Fj.cal_rows) | set(Fb.cal_rows))
    draws_plan = {}
    for k in KS:
        if k > len(cal_recs):
            continue
        n_d = DRAWS.get(k, 5)
        draws_plan[k] = [
            list(cal_recs) if k == -1 else ([] if k == 0 else
            list(np.random.default_rng(1000 * k + d + 7).choice(cal_recs, k, replace=False)))
            for d in range(n_d)
        ]

    scores = {}
    # Stream 1: jw3 (seed 0)
    H3, W3, b3, _ = train_res(Fj, X, nw, win=3, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
    calibrate_and_score_stream(Fj, H3, nw, W3, b3, JOINT_LAMS, draws_plan, "jw3", scores)
    # Stream 2: jw5 (seed 0)
    H5, W5, b5, _ = train_res(Fj, X, nw, win=5, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
    calibrate_and_score_stream(Fj, H5, nw, W5, b5, JOINT_LAMS, draws_plan, "jw5", scores)
    # Stream 3: band64 (seed 0)
    Hb, Wb, bb, _ = train_res(Fb, X, nw, win=3, rec_mse=True, rec_P0=True, seed=0, **RES_KW)
    calibrate_and_score_stream(Fb, Hb, nw, Wb, bb, {"band": 300.0}, draws_plan, "band", scores)

    rows = []
    for (k, d, rec), e in scores.items():
        r = {"k": k, "draw": d, "rec": rec, "sid": e["sid"]}
        for c in ("real", "near"):
            if all(f"{c}_{sn}" in e for sn in ("jw3", "jw5", "band")):
                s = w_v2["jw3"] * e[f"{c}_jw3"] + w_v2["jw5"] * e[f"{c}_jw5"] + w_v2["band"] * e[f"{c}_band"]
                t_ = int(np.flatnonzero(e["pool"] == e["sid"])[0])
                rank = 1 + (s > s[t_]).sum() + ((s == s[t_]).sum() - 1) / 2
                r[c] = (len(s) - rank) / (len(s) - 1)
                r[f"{c}_top1"] = float(rank == 1)
        rows.append(r)

    df = pd.DataFrame(rows)
    out = {
        "subject": u,
        "n_cal_recordings": len(cal_recs),
        "minutes_per_cal_rec": float(np.mean([Fb.cal_minutes.get(r, np.nan) for r in cal_recs])),
        "rows": df,
        "seconds": round(time.time() - t0, 1),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(out, fh)
    k0 = df[df["k"] == 0]["real"].mean()
    kall = df[df["k"] == -1]["real"].mean()
    print(f"  [{u:12s}] k=0: {k0:.4f} -> k=all ({len(cal_recs):3d} recs): {kall:.4f} ({kall - k0:+.4f}) [{out['seconds']:.0f}s]", flush=True)


def summarize():
    subs = sorted((OUT / "subjects").glob("*.pkl"))
    per = []
    for p in subs:
        o = pickle.load(open(p, "rb"))
        df = o["rows"]
        g = df.groupby(["k", "draw"]).agg(real=("real", "mean"), near=("near", "mean"),
                                         top1=("real_top1", "mean")).groupby("k").mean()
        g["subject"] = o["subject"]
        g["n_cal"] = o["n_cal_recordings"]
        g["minutes"] = [o["minutes_per_cal_rec"] * (o["n_cal_recordings"] if k == -1 else k) for k in g.index]
        per.append(g.reset_index())
    per = pd.concat(per)
    ref = json.loads((S / "runs/test_v2/results.json").read_text())
    within = {m: ref[f"per_subject:{m}:all"] for m in ("V2", "V2_single", "V2_noSR", "AH", "A")}
    reader = lambda s: s.split(":")[0] + "_" + s.split(":")[1]
    rng = np.random.default_rng(0)
    res = {"n_subjects": int(per["subject"].nunique()), "curve": {}}
    for k, g in per.groupby("k"):
        subj = g["subject"].map(reader).to_numpy()
        v = g["real"].to_numpy()
        b = v[rng.integers(0, len(v), (4000, len(v)))].mean(1)
        vn = g["near"].to_numpy()
        res["curve"][int(k)] = {
            "n_subjects": int(len(v)),
            "nra": float(v.mean()),
            "ci": np.quantile(b, [.025, .975]).tolist(),
            "near": float(np.nanmean(vn)),
            "top1": float(g["top1"].mean()),
            "minutes_median": float(g["minutes"].median()),
            "within_V2": float(np.mean([within["V2"].get(s, np.nan) for s in subj])),
            "within_V2_single": float(np.mean([within["V2_single"].get(s, np.nan) for s in subj])),
            "within_V2_noSR": float(np.mean([within["V2_noSR"].get(s, np.nan) for s in subj])),
        }
    res["within_overall"] = {m: float(np.mean(list(v.values()))) for m, v in within.items()}
    base = per[per["k"] == 0].set_index("subject")["real"]
    for k, g in per.groupby("k"):
        d = (g.set_index("subject")["real"] - base.reindex(g["subject"]).to_numpy()).to_numpy()
        b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
        res["curve"][int(k)]["minus_k0"] = [float(d.mean())] + np.quantile(b, [.025, .975]).tolist()
        res["curve"][int(k)]["subjects_improved_vs_k0"] = int((d > 0).sum())
    (OUT / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    per.to_csv(OUT / "per_subject_curve.csv", index=False)
    print("\n==================== TRACE-v2 LOSO SUMMARY ====================", flush=True)
    for k, v in res["curve"].items():
        print(f"  k={k:4d} n={v['n_subjects']:2d} min~{v['minutes_median']:5.1f} NRA={v['nra']:.4f} "
              f"[{v['ci'][0]:.3f},{v['ci'][1]:.3f}] near={v['near']:.4f} top1={v['top1']:.3f} "
              f"vs_k0={v['minus_k0'][0]:+.4f} [{v['minus_k0'][1]:+.4f},{v['minus_k0'][2]:+.4f}] "
              f"({v['subjects_improved_vs_k0']}/{v['n_subjects']})", flush=True)
    print("  within-subject ref:", {k: round(v, 4) for k, v in res["within_overall"].items()}, flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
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

    subjects = sorted(words["subject"].unique())
    print(f"Running TRACE-v2 LOSO (3-stream single-seed) across {len(subjects)} readers...", flush=True)
    for u in subjects:
        run_subject(u, words, arrays, reg, X, nw, w_v2)
    summarize()


if __name__ == "__main__":
    main()
