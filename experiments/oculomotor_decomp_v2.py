"""Factorized oculomotor/position residualisation decomposition + strictly causal LOSO zero-shot audit for TRACE.

Part A — 7-arm per-subject residualisation decomposition on the locked full ZuCo 1.0+2.0 test set (303 sentences, 5,125 recs,
         4,000 crossed sentence x reader bootstrap, single-model TRACE jw3 seed 0):
  G0_raw                 : Raw EEG reference (no residualisation)
  G1_durations           : Gaze durations only (log_ffd, log_gd, log_trt, log_nfix, log_dur1, prev/next dur + quadratics + refix)
  G2_saccades_eog        : Saccade kinematics / EOG only (dx/dy in/out, reg in/out, has prev/next + |dx|, dx^2, dx*dy, small_out)
  G3_screen_pos          : Screen coordinates & within-sentence position only (x_rel, y_rel, order_rel, word_pos + 5 rel_pos bins)
  G4_pupil               : Pupil diameter only (log meanPupilSize)
  G5_all_oculo_no_pos    : ALL oculomotor/EOG physics (G1 + G2 + G4) WITHOUT screen/within-sentence position
  G6_all_42              : All 42 covariates combined (G1 + G2 + G3 + G4 = S1_full_oculomotor)

Part B — Strictly causal unseen-reader (LOSO k=0) normalization audit across 6 held-out readers:
  For each held-out reader u (100% excluded from training of PCA, scaling, ResMLP-3blk, W_0, P_0),
  compare 3 label-free EEG normalization schemes at k = 0 zero-shot inference:
    1. session_zscore       : Label-free z-score over all of u's recordings (as in loso_v2.py)
    2. causal_running_zscore: Strictly causal chronological expanding z-score over u's test recordings only
                              (shrunk toward 29-subject population mean/std with pseudocount n0=50 words; ZERO future data!)
    3. pop_scale_single     : 100% single-trial stateless (uses ONLY 29-subject raw training mean/std; ZERO data from u!)

Usage:
  python experiments/oculomotor_decomp_v2.py -> experiments/runs/oculomotor_decomp_v2/results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "scripts"), str(ROOT)]
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.decode import make_pools, signal_matrix, signal_ok, subject_zscore  # noqa: E402
from e2t.features import text_feature_table  # noqa: E402
from trace_core import Fold4, build_text_inputs, nra, rec_center_np, train_res, wsc  # noqa: E402
from dev_v2_cv import JOINT_LAMS, JOINT_SPEC, RES_KW, fit_ridge_eb_gpu  # noqa: E402
from duration_v2 import gpu_pca  # noqa: E402
from loso_v2 import fit_population_prior  # noqa: E402
from test_v2 import score_test_stream  # noqa: E402
from stress_test_v2 import scores_to_rows  # noqa: E402

S = ROOT / "experiments"
OUT = S / "runs" / "oculomotor_decomp_v2"
DEV = torch.device("cuda:0")


def build_covariate_groups(wo: pd.DataFrame, tr: np.ndarray) -> dict[str, np.ndarray]:
    """Return clean finite feature blocks for each physical nuisance family (imputation strictly from tr)."""
    def get_cols(names):
        arr = wo[list(names)].to_numpy(float)
        mu = np.nanmean(arr[tr], 0)
        return np.where(np.isfinite(arr), arr, mu)

    # 1. Durations (13 cols)
    dur_lin = get_cols(("log_ffd", "log_gd", "log_trt", "log_nfix", "log_dur1", "log_dur_prev", "log_dur_next"))
    dur_sq = []
    for c in ("log_ffd", "log_dur1", "log_trt", "log_dur_prev", "log_dur_next"):
        v = np.nan_to_num(wo[c].to_numpy(float), nan=5.3)
        dur_sq.append((v - 5.3) ** 2)
    refix = (np.nan_to_num(wo["log_nfix"].to_numpy(float)) > 0).astype(float)
    G_dur = np.column_stack([dur_lin, *dur_sq, refix])

    # 2. Saccades / EOG kinematics (19 cols)
    sacc_lin = get_cols(("dx_in", "dy_in", "dx_out", "dy_out", "reg_in", "reg_out", "has_prev", "has_next"))
    sacc_nl = []
    for c in ("dx_in", "dx_out", "dy_in", "dy_out"):
        v = np.nan_to_num(wo[c].to_numpy(float))
        sacc_nl += [np.abs(v), v ** 2 / 100.0]
    sacc_nl.append(np.nan_to_num(wo["dx_in"].to_numpy(float) * wo["dy_in"].to_numpy(float)) / 100.0)
    sacc_nl.append(np.nan_to_num(wo["dx_out"].to_numpy(float) * wo["dy_out"].to_numpy(float)) / 100.0)
    sacc_nl.append((np.abs(np.nan_to_num(wo["dx_out"].to_numpy(float))) < 15).astype(float))
    G_sacc = np.column_stack([sacc_lin, *sacc_nl])

    # 3. Screen coordinates & within-sentence position (9 cols)
    pos_lin = get_cols(("order_rel", "x_rel", "y_rel"))
    rel = wo["word_pos"].to_numpy(float) / np.maximum(wo["n_words"].to_numpy(float) - 1, 1)
    bins = [((rel >= b / 5) & (rel < (b + 1) / 5 + (b == 4))).astype(float) for b in range(5)]
    wpos = wo["word_pos"].to_numpy(float) / 20.0
    G_pos = np.column_stack([pos_lin, *bins, wpos])

    # 4. Pupil size (1 col)
    p = wo["meanPupilSize"].to_numpy(float)
    p = np.where(np.isfinite(p) & (p > 0), np.log(np.clip(p, 1.0, None)), np.nan)
    pm = float(np.nanmean(p[tr]))
    G_pupil = np.where(np.isfinite(p), p, pm)[:, None]

    return {
        "G0_raw": None,
        "G1_durations": G_dur,
        "G2_saccades_eog": G_sacc,
        "G3_screen_pos": G_pos,
        "G4_pupil": G_pupil,
        "G5_all_oculo_no_pos": np.hstack([G_dur, G_sacc, G_pupil]),
        "G6_all_42": np.hstack([G_dur, G_sacc, G_pos, G_pupil]),
    }


def make_residualised_Y(Z_dict, blocks_spec, subj, n_subj, tr, C_raw):
    """Per-subject residualise C_raw out of each raw modality BEFORE PCA (strictly train-fit)."""
    if C_raw is not None:
        C_z = subject_zscore(C_raw.astype(np.float32), subj, tr).astype(np.float64)
        C_all = np.hstack([C_z, np.ones((len(C_z), 1), np.float64)])
        eye = 1e-2 * np.eye(C_all.shape[1], dtype=np.float64)
        eye[-1, -1] = 0.0
    else:
        C_all = None

    parts, blocks, r2 = [], {}, {}
    off = 0
    for nm, (k, p) in blocks_spec.items():
        Z = Z_dict[nm]
        if C_all is not None:
            Zr = np.empty_like(Z)
            for u in range(n_subj):
                mu = subj == u
                mtr = mu & tr
                B = np.linalg.solve(C_all[mtr].T @ C_all[mtr] + eye, C_all[mtr].T @ Z[mtr])
                Zr[mu] = Z[mu] - C_all[mu] @ B
            r2[nm] = float(1.0 - (Zr[tr] ** 2).sum() / ((Z[tr] - Z[tr].mean(0)) ** 2).sum())
        else:
            Zr = Z
            r2[nm] = 0.0

        Ztr = Zr[tr]
        zm = Ztr.mean(0)
        V = gpu_pca(Ztr - zm, k)
        Y = np.empty((len(Zr), k), np.float32)
        zm32 = zm.astype(np.float32)
        for b in range(0, len(Zr), 50000):
            Y[b:b + 50000] = (Zr[b:b + 50000].astype(np.float32) - zm32) @ V
        sd = Y[tr].std(0) + 1e-9
        if p == 0.0:
            yk = (Y / (sd.mean() + 1e-9)).astype(np.float32)
        else:
            yk = (Y / (sd ** p) / (sd ** (1.0 - p)).mean()).astype(np.float32)
        blocks[nm] = (off, off + yk.shape[1])
        off += yk.shape[1]
        parts.append(yk)
    return np.concatenate(parts, axis=1), blocks, r2


def run_causal_loso_audit(words, arrays, reg, X, nw):
    """Compare session_zscore vs strictly causal running z-score vs stateless population scale on 6 unseen LOSO readers."""
    print("\n=== Part B: Strictly Causal Unseen-Reader (LOSO k=0) Normalization Audit (6 readers) ===", flush=True)
    dev_sids = set(reg.loc[reg["split"] == "dev", "sid"].astype(int))
    test_sids = set(reg.loc[reg["split"] == "test", "sid"].astype(int))
    pools = make_pools(reg)
    subjects = sorted(words["subject"].unique())
    held_subjects = [subjects[i] for i in range(0, len(subjects), 5)]  # 6 evenly spaced readers across ZuCo 1/2

    per_subj = []
    for u in held_subjects:
        t1 = time.time()
        w = words[((words["subject"] != u) & words["sid"].isin(dev_sids)) | (words["subject"] == u)].reset_index(drop=True)
        subjs = sorted(w["subject"].unique())
        smap = {s: i for i, s in enumerate(subjs)}
        subj_all = w["subject"].map(smap).to_numpy()
        is_u = (w["subject"] == u).to_numpy()
        is_tr = w["sid"].isin(dev_sids).to_numpy() & (~is_u)

        ok = np.ones(len(w), bool)
        for nm in JOINT_SPEC:
            ok &= signal_ok(nm, w, arrays)
        wo = w[ok].reset_index(drop=True)
        tr = is_tr[ok]
        subj = subj_all[ok].astype(np.int64)
        sid = wo["sid"].to_numpy(np.int64)
        pos = wo["word_pos"].to_numpy(np.int64)
        rec_codes, _ = pd.factorize(wo["rec"], sort=False)
        rec_id = rec_codes.astype(np.int64)
        n_rec = int(rec_id.max()) + 1
        rows = w["row"].to_numpy()[ok]

        u_ok = (wo["subject"] == u).to_numpy()
        is_test_u = u_ok & wo["sid"].isin(test_sids).to_numpy()
        ev_idx = np.flatnonzero(is_test_u)

        # Build 3 versions of u's test-sentence EEG (train 29 subjects are 100% identical across all 3!):
        #   1) session_zscore        : z-score u on all of u's own dev+test rows (loso_v2 baseline)
        #   2) causal_running_zscore : chronological expanding z-score over u's TEST rows ONLY (prior n0=50 from 29-subj raw)
        #   3) pop_scale_single      : stateless 29-subject raw mean/std (ZERO statistics from u!)
        Y_train_blocks = []
        Y_ev_modes = {"session_zscore": [], "causal_running": [], "pop_stateless": []}
        blocks = {}
        off = 0

        # Chronological order of u's test recordings for strictly causal running stats
        ev_df = wo.loc[ev_idx, ["rec", "file", "sent_idx"]].copy()
        ev_df["orig_i"] = ev_idx
        rec_order = ev_df.groupby("rec").agg(file=("file", "first"), sent_idx=("sent_idx", "first")).sort_values(["file", "sent_idx"]).index.tolist()
        rec_to_local = {rec: np.flatnonzero(wo.loc[ev_idx, "rec"].to_numpy() == rec) for rec in rec_order}

        for nm, (k, p) in JOINT_SPEC.items():
            raw = signal_matrix(nm, rows, arrays).astype(np.float64)
            # 29 training subjects z-scored per subject strictly on their training rows
            Z_sess = subject_zscore(raw.astype(np.float32), subj, tr).astype(np.float64)
            # Raw 29-subject population stats for stateless / causal prior
            pop_mu = raw[tr].mean(0)
            pop_sd = raw[tr].std(0) + 1e-6

            # Fit PCA & scaling STRICTLY on the 29 training subjects
            Ztr = Z_sess[tr]
            zm = Ztr.mean(0)
            V = gpu_pca(Ztr - zm, k)
            Y_tr = ((Ztr - zm).astype(np.float32)) @ V
            sd = Y_tr.std(0) + 1e-9
            denom = (sd.mean() + 1e-9) if p == 0.0 else ((sd ** p) * (sd ** (1.0 - p)).mean())

            # Full training array (only tr rows matter for training!)
            Y_all = np.empty((len(raw), k), np.float32)
            zm32 = zm.astype(np.float32)
            for b in range(0, len(raw), 50000):
                Y_all[b:b + 50000] = ((Z_sess[b:b + 50000].astype(np.float32) - zm32) @ V) / denom
            Y_train_blocks.append(Y_all)

            # Mode 1: session_zscore on ev_idx
            Y_ev_modes["session_zscore"].append(Y_all[ev_idx])

            # Mode 3: stateless 29-subject raw mean/std on ev_idx
            Z_pop_ev = (raw[ev_idx] - pop_mu) / pop_sd
            Y_ev_modes["pop_stateless"].append((((Z_pop_ev.astype(np.float32) - zm32) @ V) / denom).astype(np.float32))

            # Mode 2: strictly causal chronological expanding z-score over u's test recs only (prior n0=50 words)
            raw_ev = raw[ev_idx]
            Z_cau_ev = np.empty_like(raw_ev)
            n0 = 50.0
            sum_x = n0 * pop_mu
            sum_x2 = n0 * (pop_sd ** 2 + pop_mu ** 2)
            cnt = n0
            for rec in rec_order:
                loc = rec_to_local[rec]
                # Normalize THIS recording strictly using PAST recordings + prior ONLY (zero lookahead!)
                mu_c = sum_x / cnt
                var_c = np.maximum(sum_x2 / cnt - mu_c ** 2, 1e-6)
                Z_cau_ev[loc] = (raw_ev[loc] - mu_c) / (np.sqrt(var_c) + 1e-6)
                # Update running stats AFTER scoring this recording
                xr = raw_ev[loc]
                sum_x = sum_x + xr.sum(0)
                sum_x2 = sum_x2 + (xr ** 2).sum(0)
                cnt += len(xr)
            Y_ev_modes["causal_running"].append((((Z_cau_ev.astype(np.float32) - zm32) @ V) / denom).astype(np.float32))

            blocks[nm] = (off, off + k)
            off += k

        # Build lightweight Fold-like object for train_res & fit_population_prior
        class _MiniF:
            pass
        F = _MiniF()
        F.train_sids, F.eval_sids = dev_sids, test_sids
        F.wo, F.tr, F.subj, F.n_subj = wo, tr, subj, len(subjs)
        F.sid, F.pos, F.rec_id, F.n_rec = sid, pos, rec_id, n_rec
        F.Y = np.concatenate(Y_train_blocks, axis=1)
        F.blocks, F.pools = blocks, pools
        F.tr_rows = {rec: np.asarray(ix) for rec, ix in wo[tr].groupby("rec").groups.items()}
        F.ev_rows = {rec: np.asarray(ix) for rec, ix in wo[is_test_u].groupby("rec").groups.items()}
        ev_all_w = w[is_u & w["sid"].isin(test_sids).to_numpy()]
        F.meta = ev_all_w.groupby("rec").agg(sid=("sid", "first"), file=("file", "first"), sent_idx=("sent_idx", "first"))
        F.near = {}
        for _, g in F.meta.groupby("file"):
            g = g.sort_values("sent_idx")
            for rec, r in g.iterrows():
                c = g[g["sid"] != r["sid"]]
                F.near[rec] = (c["sent_idx"] - r["sent_idx"]).abs().idxmin() if len(c) else None

        # Train 29-subject backbone ONCE, compute P0 ONCE, evaluate all 3 zero-shot normalization modes!
        H, W0, b0, _ = train_res(F, X, nw, win=3, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
        _, _, _, _, _, _, _, P0 = fit_population_prior(F, H, W0, b0, JOINT_LAMS)

        res_u = {"subject": u}
        for mname, blks in Y_ev_modes.items():
            Y_ev = np.concatenate(blks, axis=1).astype(np.float64)
            A = np.zeros((len(wo), W0.shape[0]), np.float64)
            A[ev_idx] = Y_ev @ P0 @ W0.T
            nras, nears = [], []
            for rec, mt in F.meta.iterrows():
                q = int(mt["sid"])
                pool = pools[q]
                if len(pool) < 2:
                    continue
                TC = H[pool, : int(nw[q])]
                ix = F.ev_rows.get(rec, np.array([], np.int64))
                sr = wsc(TC, pos[ix], A[ix])
                nras.append(nra(sr, pool, q)[0])
                nb = F.near.get(rec)
                if nb is not None:
                    ixn = F.ev_rows.get(nb, np.array([], np.int64))
                    pn = pos[ixn]
                    keep = pn < TC.shape[1]
                    sn = wsc(TC, pn[keep], A[ixn[keep]])
                    nears.append(nra(sn, pool, q)[0])
            res_u[f"{mname}_real"] = round(float(np.mean(nras)), 5)
            res_u[f"{mname}_near"] = round(float(np.mean(nears)), 5)
        per_subj.append(res_u)
        print(
            f"  [{u:12s}] session={res_u['session_zscore_real']:.4f} | "
            f"causal_running={res_u['causal_running_real']:.4f} | "
            f"pop_stateless={res_u['pop_stateless_real']:.4f} (near={res_u['causal_running_near']:.4f}) [{time.time()-t1:.1f}s]",
            flush=True,
        )

    df_u = pd.DataFrame(per_subj)
    summary = {
        "n_readers": len(held_subjects),
        "per_subject": per_subj,
        "mean": {
            m: {"real": round(float(df_u[f"{m}_real"].mean()), 5), "near": round(float(df_u[f"{m}_near"].mean()), 5)}
            for m in ("session_zscore", "causal_running", "pop_stateless")
        },
    }
    print("  [6-reader LOSO k=0 mean]:", summary["mean"], flush=True)
    return summary


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    words = pd.read_pickle(S / "data/prepared/words.pkl")
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)

    stratum = dict(zip(reg["sid"], reg["stratum"]))
    n_words = dict(zip(reg["sid"], reg["n_words"]))
    dev_sids = set(reg.loc[reg["split"] == "dev", "sid"].astype(int))

    reg2 = reg.copy()
    reg2.loc[reg2["split"] == "test", "fold"] = 99
    reg2["split"] = "dev"

    print("=== Part A: 7-Arm Oculomotor & Position Residualisation Decomposition (Locked Test) ===", flush=True)
    F = Fold4(99, "joint", JOINT_SPEC, 0.0, words, arrays, reg2, rec_pca=False)
    X, nw = build_text_inputs(reg, t, hid12, hid20, dev_sids, rich=False)

    # Preload per-subject z-scored raw modalities ONCE (saves huge IO & CPU time!)
    ok = np.ones(len(words), bool)
    for nm in JOINT_SPEC:
        ok &= signal_ok(nm, words, arrays)
    rows_idx = words["row"].to_numpy()[ok]
    Z_dict = {nm: subject_zscore(signal_matrix(nm, rows_idx, arrays), F.subj, F.tr).astype(np.float64) for nm in JOINT_SPEC}

    groups = build_covariate_groups(F.wo, F.tr)
    meta = F.meta.copy()
    meta["stratum"] = meta["sid"].map(stratum)
    meta["n_words"] = meta["sid"].map(n_words)
    by_group = {k: g.index.to_numpy() for k, g in meta.groupby(["subject", "stratum", "n_words"])}

    all_rows, r2_info = [], {}
    for gname, C_raw in groups.items():
        t1 = time.time()
        Y_g, blks, r2 = make_residualised_Y(Z_dict, JOINT_SPEC, F.subj, F.n_subj, F.tr, C_raw)
        F.Y, F.blocks = Y_g, blks
        r2_info[gname] = {"n_cols": (0 if C_raw is None else int(C_raw.shape[1])), "r2": r2}
        H, W0, b0, _ = train_res(F, X, nw, win=3, rec_mse=False, rec_P0=True, seed=0, **RES_KW)
        D, P_u, _ = fit_ridge_eb_gpu(F, H, W0, b0, F.tr, block_lams=JOINT_LAMS)
        sc = score_test_stream(F, H, nw, W0, D, P_u, meta, by_group, tag="joint")
        rows = scores_to_rows(gname, sc, stratum)
        all_rows.extend(rows)
        df_r = pd.DataFrame(rows)
        print(
            f"  [{gname:20s}] cols={r2_info[gname]['n_cols']:2d} | "
            f"Real={df_r.groupby('sid')['real'].mean().mean():.4f} "
            f"Near={df_r.groupby('sid')['near'].mean().mean():.4f} "
            f"ctrl_b={df_r.groupby('sid')['near:ctrl_b'].mean().mean():.4f} "
            f"MaskB={(df_r.groupby('sid')['near:real_drop'].mean() - df_r.groupby('sid')['near:ctrl_b'].mean()).mean():+.4f} "
            f"({time.time()-t1:.1f}s)",
            flush=True,
        )

    df = pd.DataFrame(all_rows)
    df.to_pickle(OUT / "per_recording.pkl")
    sents = sorted(df["sid"].unique())
    reader = lambda r: r.split(":")[0].split("_")[0] + "_" + r.split(":")[0].split("_")[-1]
    cb = Crossed(sents, sorted(df["rec"].map(reader).unique()))
    piv = {m: g.reset_index(drop=True) for m, g in df.groupby("method")}
    Xm = lambda m, c: cb.matrix(piv[m], c)

    decomp_res = {"r2_info": r2_info, "arms": {}, "diffs_vs_raw": {}}
    for m in groups:
        decomp_res["arms"][m] = {
            "real": cb.stat([(1, Xm(m, "real"))]),
            "near": cb.stat([(1, Xm(m, "near"))]),
            "real_minus_near": cb.stat([(1, Xm(m, "real@near")), (-1, Xm(m, "near"))]),
            "near_ctrl_b": cb.stat([(1, Xm(m, "near:ctrl_b"))]),
            "mask_b_near": cb.stat([(1, Xm(m, "near:real_drop")), (-1, Xm(m, "near:ctrl_b"))]),
            "mask_a_near": cb.stat([(1, Xm(m, "near:real_a")), (-1, Xm(m, "near:ctrl_a"))]),
            "top1": float(piv[m].groupby("sid")["top1"].mean().mean()),
        }
        if m != "G0_raw":
            decomp_res["diffs_vs_raw"][m] = cb.stat([(1, Xm(m, "real")), (-1, Xm("G0_raw", "real"))])

    # Part B: Causal LOSO k=0 audit
    causal_loso = run_causal_loso_audit(words, arrays, reg, X, nw)

    out = {"partA_decomp": decomp_res, "partB_causal_loso_k0": causal_loso, "minutes": round((time.time() - t0) / 60.0, 2)}
    (OUT / "results.json").write_text(json.dumps(out, indent=1, default=float))

    print("\n==================== FINAL SUPPLEMENTARY AUDIT SUMMARY ====================", flush=True)
    for m in groups:
        a = decomp_res["arms"][m]
        dstr = "baseline" if m == "G0_raw" else f"{decomp_res['diffs_vs_raw'][m]['est']:+.4f}"
        print(
            f"  {m:20s} | Real={a['real']['est']:.4f} [{a['real']['ci_crossed'][0]:.3f},{a['real']['ci_crossed'][1]:.3f}] "
            f"| dRaw={dstr:8s} | R-N={a['real_minus_near']['est']:+.4f} "
            f"| ctrl_b={a['near_ctrl_b']['est']:.4f} | MaskB={a['mask_b_near']['est']:+.4f} | Top1={100*a['top1']:.1f}%",
            flush=True,
        )
    print(f"\nDone in {out['minutes']:.2f} min -> {OUT / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
