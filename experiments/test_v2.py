"""Official locked-test evaluation for TRACE-v2 (3-Stream + Single-Model + Shared-Only Ablation).

Protocol transparency:
  This is the third evaluation on the full ZuCo 1.0+2.0 locked test set, following (1) first test run (L0, A)
  and (2) second test run (TRACE-AH). All TRACE-v2 architecture, regularization, Empirical-Bayes
  precision hyperparameters, and 3-stream fusion weights were selected and frozen strictly on
  5-fold development CV (experiments/runs/dev_opt_v2/) before running this script.

Models fitted strictly on all 1,227 development sentences and evaluated on all 303 scorable test
sentences (5,125 recordings, 30 readers):
  - V2        : 3-Stream TRACE-v2 (5x jw3 + 5x jw5 + 3x full-coverage band64), fused with dev OOF weights
  - V2_single : Single-model zero-ensemble jw3 (seed 0) with within-rec Ridge D_u + EB P_u
  - V2_noSR   : Shared-only ablation of jw3 (seed 0) with D_u = 0, P_u = P_0 (isolates adaptation gain)
  - References: L0, A, AH loaded verbatim from experiments/runs/test_hier/per_recording.pkl for paired crossed CIs.

Controls (100% identical to test_hier.py):
  real, @unseen, perm (20x), near, donor, mask_a (shared fixations), mask_b (target fixation mask),
  top1, per-subject breakdown, multi-reader accumulation (k=1,2,4,8), crossed sentence x reader
  bootstrap (4,000 replicates).

Usage:
  python experiments/test_v2.py  -> experiments/runs/test_v2/{results.json, per_recording.pkl, raw_scores.pkl}
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "scripts"), str(ROOT)]
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.decode import _seed, make_pools, subject_zscore  # noqa: E402
from e2t.features import text_feature_table  # noqa: E402
from fusion_dev import fit_weights, pad  # noqa: E402
from dev_v2_cv import JOINT_LAMS, JOINT_SPEC, N0_CORR, N0_VAR, RES_KW, fit_ridge_eb_gpu  # noqa: E402
from trace_core import Fold4, build_text_inputs, corr_lw_precision, nra, rec_center_np, train_res, wsc  # noqa: E402

S = ROOT / "experiments"
OUT = S / "runs" / "test_v2"
DEV = torch.device("cuda:0")
N_PERM = 20
STREAMS = ("jw3", "jw5", "band")


def fit_dev_3stream_weights():
    """Fit 3 scalar conditional-logit weights strictly on all 5 dev OOF folds of dev_opt_v2."""
    by = {}
    for f in range(5):
        pl = pickle.load((S / f"runs/dev_opt_v2/fold{f}_streams.pkl").open("rb"))
        for sn in STREAMS:
            for r in pl[sn]:
                d = by.setdefault(r["rec"], {k: r[k] for k in ("rec", "subject", "sid", "pool", "true_idx")}
                                  | {"derived": {}})
                d["derived"][sn] = r["real"].astype(np.float64)
    res = [d for d in by.values() if len(d["pool"]) > 1]
    X, M, t, sd = pad(res, list(STREAMS))
    w = fit_weights(X, M, t) / sd
    return dict(zip(STREAMS, w.tolist()))


def fit_pooled_precision_only(F: Fold4, H, W0, b0, mask):
    """Shared-only precision P_0 (D_u = 0) on within-recording centred residuals for V2_noSR ablation."""
    Phi = H[F.sid, F.pos]
    R = F.Y.astype(np.float64) - (Phi @ W0 + b0)
    resid = rec_center_np(R[mask], F.rec_id[mask], F.n_rec)
    P0, sh0 = corr_lw_precision(resid)
    D0 = np.zeros((F.n_subj, W0.shape[0], W0.shape[1]), np.float64)
    P_stack = np.broadcast_to(P0[None], (F.n_subj, P0.shape[0], P0.shape[1])).copy()
    return D0, P_stack, sh0


def score_test_stream(F: Fold4, H, nw, W0, D, P_u, meta, by_group, tag: str):
    """Compute exact test_hier.py score dict (real, 20x perm, near, donor, mask_a, mask_b) for one model."""
    d_phi = W0.shape[0]
    W_u = W0[None] + D
    A_all = np.zeros((len(F.wo), d_phi), np.float64)
    for u in range(F.n_subj):
        m = (~F.tr) & (F.subj == u)
        if m.any():
            A_all[m] = F.Y[m].astype(np.float64) @ P_u[u] @ W_u[u].T

    def obs(rec):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        return F.pos[ix], A_all[ix]

    out = {}
    for rec, mt in meta.iterrows():
        q = int(mt["sid"])
        pool = F.pools[q]
        TC = H[pool, : int(nw[q])]
        n_t = TC.shape[1]
        pt, At = obs(rec)
        d = {"sid": q, "pool": pool, "subject": mt["subject"]}
        d["real"] = wsc(TC, pt, At)
        # Use exact deterministic permutation seed per recording (aligned across seeds & streams!)
        rng = np.random.default_rng(_seed(rec + tag))
        d["perm"] = [wsc(TC, pt, At[rng.permutation(len(At))]) for _ in range(N_PERM)]
        ctrl = {}
        if F.near.get(rec) is not None:
            ctrl["near"] = F.near[rec]
        cands = [r for r in by_group[(mt["subject"], mt["stratum"], mt["n_words"])] if meta.loc[r, "sid"] != q]
        if cands:
            ctrl["donor"] = cands[np.random.default_rng(_seed(rec)).integers(len(cands))]
        for src, crec in ctrl.items():
            pc, Ac = obs(crec)
            keep = pc < n_t
            pc, Ac = pc[keep], Ac[keep]
            d[f"{src}_sid"] = int(meta.loc[crec, "sid"])
            d[src] = wsc(TC, pc, Ac)
            both = np.intersect1d(pt, pc)
            it = np.array([np.flatnonzero(pt == b)[0] for b in both], int)
            ic = np.array([np.flatnonzero(pc == b)[0] for b in both], int)
            d[f"{src}:real_a"] = wsc(TC, both, At[it])
            d[f"{src}:ctrl_a"] = wsc(TC, both, Ac[ic])
            if len(pc) and len(pt):
                j = np.abs(pt[:, None] - pc[None, :]).argmin(1)
                d[f"{src}:ctrl_b"] = wsc(TC, pt, Ac[j])
            else:
                d[f"{src}:ctrl_b"] = np.zeros(len(pool))
        out[rec] = d
    return out


def avg_raw_dicts(d_list):
    """Inductively average raw score dicts across seeds (zero test statistics)."""
    n = len(d_list)
    out = {}
    keys_arr = ("real", "near", "donor",
                "near:real_a", "near:ctrl_a", "near:ctrl_b",
                "donor:real_a", "donor:ctrl_a", "donor:ctrl_b")
    for rec, d0 in d_list[0].items():
        item = {k: d0[k] for k in ("sid", "pool", "subject", "near_sid", "donor_sid") if k in d0}
        for k in keys_arr:
            if k in d0:
                item[k] = sum(dl[rec][k] for dl in d_list) / n
        item["perm"] = [sum(dl[rec]["perm"][i] for dl in d_list) / n for i in range(N_PERM)]
        out[rec] = item
    return out


def combine_streams(stream_dicts, w_map):
    """Linearly combine stream score dicts using frozen dev conditional-logit weights."""
    out = {}
    s0 = list(w_map.keys())[0]
    keys_arr = ("real", "near", "donor",
                "near:real_a", "near:ctrl_a", "near:ctrl_b",
                "donor:real_a", "donor:ctrl_a", "donor:ctrl_b")
    for rec, d0 in stream_dicts[s0].items():
        item = {k: d0[k] for k in ("sid", "pool", "subject", "near_sid", "donor_sid") if k in d0}
        for k in keys_arr:
            if k in d0:
                item[k] = sum(w_map[sn] * stream_dicts[sn][rec][k] for sn in w_map)
        item["perm"] = [sum(w_map[sn] * stream_dicts[sn][rec]["perm"][i] for sn in w_map) for i in range(N_PERM)]
        out[rec] = item
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # Record script SHA-256 for audit trail
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    w_v2 = fit_dev_3stream_weights()
    print(f"Locked TRACE-v2 dev 3-stream weights: {w_v2}", flush=True)
    print(f"Script SHA-256: {code_sha}", flush=True)

    # Load full corpus (dev = train, test = eval)
    words = pd.read_pickle(S / "data/prepared/words.pkl")
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid20 = d["hidden_L20"].astype(np.float32)

    stratum = dict(zip(reg["sid"], reg["stratum"]))
    n_words = dict(zip(reg["sid"], reg["n_words"]))
    test_sids = np.array(sorted(reg.loc[reg["split"] == "test", "sid"].astype(int)))
    dev_sids = set(reg.loc[reg["split"] == "dev", "sid"].astype(int))
    assert not (dev_sids & set(test_sids.tolist()))

    # Re-use Fold4 cleanly with fold=99 marking test split as eval and all dev as train
    reg2 = reg.copy()
    reg2.loc[reg2["split"] == "test", "fold"] = 99
    reg2["split"] = "dev"

    print("Building full-dev -> test Fold4 objects (Joint + Band64)...", flush=True)
    F_j = Fold4(99, "joint", JOINT_SPEC, 0.0, words, arrays, reg2, rec_pca=False)
    F_b = Fold4(99, "band", 64, 1.0, words, arrays, reg2, rec_pca=True)
    assert F_j.eval_sids == set(test_sids.tolist()) and F_j.train_sids == dev_sids
    assert F_b.eval_sids == set(test_sids.tolist()) and F_b.train_sids == dev_sids
    X, nw = build_text_inputs(reg, t, hid12, hid20, F_j.train_sids, rich=False)
    print(f"Data ready in {time.time() - t0:.1f}s (joint={len(F_j.wo)}, band={len(F_b.wo)}, test_recs={len(F_j.meta)})", flush=True)

    meta_j = F_j.meta.copy()
    meta_j["stratum"] = meta_j["sid"].map(stratum)
    meta_j["n_words"] = meta_j["sid"].map(n_words)
    by_group_j = {k: g.index.to_numpy() for k, g in meta_j.groupby(["subject", "stratum", "n_words"])}

    meta_b = F_b.meta.copy()
    meta_b["stratum"] = meta_b["sid"].map(stratum)
    meta_b["n_words"] = meta_b["sid"].map(n_words)
    by_group_b = {k: g.index.to_numpy() for k, g in meta_b.groupby(["subject", "stratum", "n_words"])}

    # --- Train & score Stream 1: jw3 (5 seeds) + V2_noSR (seed 0) ---
    jw3_list = []
    v2_nosr_raw = None
    train_logs = {"jw3": [], "jw5": [], "band": []}
    for s in range(5):
        H, W0, b0, inf = train_res(F_j, X, nw, win=3, rec_mse=False, rec_P0=True, seed=s, **RES_KW)
        D, P_u, sh0 = fit_ridge_eb_gpu(F_j, H, W0, b0, F_j.tr, block_lams=JOINT_LAMS)
        sc = score_test_stream(F_j, H, nw, W0, D, P_u, meta_j, by_group_j, tag="joint")
        jw3_list.append(sc)
        r_vals = [nra(v["real"], v["pool"], v["sid"])[0] for v in sc.values() if len(v["pool"]) > 1]
        n_vals = [nra(v["near"], v["pool"], v["sid"])[0] for v in sc.values() if len(v["pool"]) > 1 and "near" in v]
        train_logs["jw3"].append({**inf, "sh0": round(sh0, 4), "test_rec_nra": round(float(np.mean(r_vals)), 5),
                                  "test_near": round(float(np.mean(n_vals)), 5)})
        print(f"  [test] jw3 s{s}: rec_NRA={np.mean(r_vals):.5f} near={np.mean(n_vals):.5f} ({inf['sec']}s)", flush=True)
        if s == 0:
            D0, P0_st, _ = fit_pooled_precision_only(F_j, H, W0, b0, F_j.tr)
            v2_nosr_raw = score_test_stream(F_j, H, nw, W0, D0, P0_st, meta_j, by_group_j, tag="joint")
            r0 = [nra(v["real"], v["pool"], v["sid"])[0] for v in v2_nosr_raw.values() if len(v["pool"]) > 1]
            print(f"  [test] V2_noSR (s0, D_u=0, P_0): rec_NRA={np.mean(r0):.5f}", flush=True)

    # --- Train & score Stream 2: jw5 (5 seeds) ---
    jw5_list = []
    for s in range(5):
        H, W0, b0, inf = train_res(F_j, X, nw, win=5, rec_mse=False, rec_P0=True, seed=s, **RES_KW)
        D, P_u, sh0 = fit_ridge_eb_gpu(F_j, H, W0, b0, F_j.tr, block_lams=JOINT_LAMS)
        sc = score_test_stream(F_j, H, nw, W0, D, P_u, meta_j, by_group_j, tag="joint")
        jw5_list.append(sc)
        r_vals = [nra(v["real"], v["pool"], v["sid"])[0] for v in sc.values() if len(v["pool"]) > 1]
        n_vals = [nra(v["near"], v["pool"], v["sid"])[0] for v in sc.values() if len(v["pool"]) > 1 and "near" in v]
        train_logs["jw5"].append({**inf, "sh0": round(sh0, 4), "test_rec_nra": round(float(np.mean(r_vals)), 5),
                                  "test_near": round(float(np.mean(n_vals)), 5)})
        print(f"  [test] jw5 s{s}: rec_NRA={np.mean(r_vals):.5f} near={np.mean(n_vals):.5f} ({inf['sec']}s)", flush=True)

    # --- Train & score Stream 3: band64 rec_all (3 seeds) ---
    band_list = []
    for s in range(3):
        H, W0, b0, inf = train_res(F_b, X, nw, win=3, rec_mse=True, rec_P0=True, seed=s, **RES_KW)
        D, P_u, sh0 = fit_ridge_eb_gpu(F_b, H, W0, b0, F_b.tr, block_lams={"band": 300.0})
        sc = score_test_stream(F_b, H, nw, W0, D, P_u, meta_b, by_group_b, tag="band")
        band_list.append(sc)
        r_vals = [nra(v["real"], v["pool"], v["sid"])[0] for v in sc.values() if len(v["pool"]) > 1]
        n_vals = [nra(v["near"], v["pool"], v["sid"])[0] for v in sc.values() if len(v["pool"]) > 1 and "near" in v]
        train_logs["band"].append({**inf, "sh0": round(sh0, 4), "test_rec_nra": round(float(np.mean(r_vals)), 5),
                                   "test_near": round(float(np.mean(n_vals)), 5)})
        print(f"  [test] band s{s}: rec_NRA={np.mean(r_vals):.5f} near={np.mean(n_vals):.5f} ({inf['sec']}s)", flush=True)

    # Assemble raw dicts for all V2 arms
    stream_avg = {
        "jw3": avg_raw_dicts(jw3_list),
        "jw5": avg_raw_dicts(jw5_list),
        "band": avg_raw_dicts(band_list),
    }
    models_raw = {
        "V2": combine_streams(stream_avg, w_v2),
        "V2_single": jw3_list[0],
        "V2_noSR": v2_nosr_raw,
        "V2_jw3": stream_avg["jw3"],
        "V2_jw5": stream_avg["jw5"],
        "V2_band": stream_avg["band"],
    }
    with (OUT / "raw_scores.pkl").open("wb") as fh:
        pickle.dump(models_raw, fh)

    # Build per-recording table matching test_hier.py schema verbatim!
    rows = []
    for mname, recs in models_raw.items():
        for rec, d in recs.items():
            q, pool = d["sid"], d["pool"]
            if len(pool) < 2:
                continue
            real = d["real"]
            r = {"method": mname, "rec": rec, "sid": q, "subject": d["subject"], "stratum": stratum[q]}
            for pk, allowed in (("", None), ("@unseen", test_sids)):
                r[f"real{pk}"], r[f"top1{pk}"] = nra(real, pool, q, allowed=allowed)
                v = [nra(d["perm"][i], pool, q, allowed=allowed)[0] for i in range(N_PERM)]
                r[f"perm{pk}"] = np.nan if np.all(np.isnan(v)) else float(np.nanmean(v))
                for src in ("near", "donor"):
                    if src not in d:
                        continue
                    drop = d[f"{src}_sid"] if src == "donor" else None
                    r[f"{src}{pk}"] = nra(d[src], pool, q, drop=drop, allowed=allowed)[0]
                    r[f"real@{src}{pk}"] = nra(real, pool, q, drop=drop, allowed=allowed)[0]
                    cs = d[f"{src}_sid"]
                    r[f"{src}:real_drop{pk}"] = nra(real, pool, q, drop=cs, allowed=allowed)[0]
                    for nm in ("real_a", "ctrl_a", "ctrl_b"):
                        r[f"{src}:{nm}{pk}"] = nra(d[f"{src}:{nm}"], pool, q, drop=cs, allowed=allowed)[0]
            rows.append(r)

    df_v2 = pd.DataFrame(rows)
    # Concatenate with optional reference runs (L0, A, AH) from test_hier if present
    ref_path = S / "runs/test_hier/per_recording.pkl"
    if ref_path.exists():
        df_ref = pd.read_pickle(ref_path)
        df = pd.concat([df_ref, df_v2], ignore_index=True)
    else:
        df = df_v2
    df.to_pickle(OUT / "per_recording.pkl")

    # Crossed sentence x reader bootstrap (4,000 replicates)
    sents = sorted(df["sid"].unique())
    reader = lambda r: r.split(":")[0].split("_")[0] + "_" + r.split(":")[0].split("_")[-1]
    cb = Crossed(sents, sorted(df["rec"].map(reader).unique()))
    piv = {m: g.reset_index(drop=True) for m, g in df.groupby("method")}
    X_mat = lambda m, c: cb.matrix(piv[m], c)
    by_st = {"all": None, **{st: [s for s in sents if stratum[s] == st] for st in ("SR", "WIKI")}}

    all_methods = tuple(m for m in ("L0", "A", "AH", "V2_noSR", "V2_single", "V2_jw3", "V2_jw5", "V2_band", "V2") if m in piv)
    res = {
        "code_sha256": code_sha,
        "fusion_weights": w_v2,
        "joint_spec": JOINT_SPEC,
        "joint_lams": JOINT_LAMS,
        "eb_n0": {"var": N0_VAR, "corr": N0_CORR},
        "train_logs": train_logs,
        "n_recordings": int((df.method == "V2").sum()),
        "n_sentences": len(sents),
        "minutes": round((time.time() - t0) / 60.0, 2),
    }

    for st, ss in by_st.items():
        for pk in ("", "@unseen"):
            for m in all_methods:
                res[f"level:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"real{pk}"))], ss)
                res[f"real-near:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"real@near{pk}")), (-1, X_mat(m, f"near{pk}"))], ss)
                res[f"real-donor:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"real@donor{pk}")), (-1, X_mat(m, f"donor{pk}"))], ss)
                res[f"real-perm:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"real{pk}")), (-1, X_mat(m, f"perm{pk}"))], ss)
                res[f"level:perm:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"perm{pk}"))], ss)
                res[f"level:near:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"near{pk}"))], ss)
                for src in ("near", "donor"):
                    res[f"mask_a:{src}:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"{src}:real_a{pk}")),
                                                                 (-1, X_mat(m, f"{src}:ctrl_a{pk}"))], ss)
                    res[f"mask_b:{src}:{m}{pk}:{st}"] = cb.stat([(1, X_mat(m, f"{src}:real_drop{pk}")),
                                                                 (-1, X_mat(m, f"{src}:ctrl_b{pk}"))], ss)
            for a, b in (("V2", "AH"), ("V2", "A"), ("V2", "L0"), ("V2", "V2_noSR"), ("V2", "V2_single"),
                         ("V2_single", "AH"), ("V2_single", "V2_noSR"), ("V2_single", "A")):
                if a not in piv or b not in piv:
                    continue
                res[f"{a}-{b}{pk}:{st}"] = cb.stat([(1, X_mat(a, f"real{pk}")), (-1, X_mat(b, f"real{pk}"))], ss)
                res[f"{a}-{b}:real-near{pk}:{st}"] = cb.stat(
                    [(1, X_mat(a, f"real@near{pk}")), (-1, X_mat(a, f"near{pk}")),
                     (-1, X_mat(b, f"real@near{pk}")), (1, X_mat(b, f"near{pk}"))], ss)
        for m in all_methods:
            sel = df[(df.method == m) & ((st == "all") | (df.stratum == st))]
            res[f"top1:{m}:{st}"] = float(sel.groupby("sid")["top1"].mean().mean())
            res[f"top1@unseen:{m}:{st}"] = float(sel.groupby("sid")["top1@unseen"].mean().mean())
            su = sel.groupby(sel["rec"].map(reader))["real"].mean()
            res[f"per_subject:{m}:{st}"] = su.to_dict()

    # Per-subject improvement counts
    for a, b in (("V2", "AH"), ("V2", "A"), ("V2", "L0"), ("V2_single", "AH"), ("V2_single", "V2_noSR")):
        if a not in piv or b not in piv:
            continue
        sa = df[df.method == a].set_index("rec")["real"]
        sb = df[df.method == b].set_index("rec")["real"]
        su = (sa - sb.reindex(sa.index)).groupby(sa.index.map(reader)).mean()
        res[f"subjects_improved:{a}_vs_{b}"] = [int((su > 0).sum()), int(len(su)), round(float(su.median()), 5)]

    # Multi-reader evidence accumulation (k = 1, 2, 4, 8)
    rng = np.random.default_rng(0)
    for m in ("V2", "V2_single", "V2_noSR"):
        by_sid = {}
        for rec, d in models_raw[m].items():
            if len(d["pool"]) > 1:
                by_sid.setdefault(d["sid"], (d["pool"], []))[1].append(d["real"])
        for k in (1, 2, 4, 8):
            per_s = []
            for q, (pool, sc) in by_sid.items():
                if k > len(sc):
                    continue
                per_s.append(np.mean([nra(sum(sc[i] for i in rng.choice(len(sc), k, replace=False)), pool, q)[0]
                                      for _ in range(20 if k < len(sc) else 1)]))
            v = np.array(per_s)
            b = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].mean(1)
            res[f"accum:{m}:k{k}"] = {"nra": float(v.mean()), "ci_sentence": np.quantile(b, [.025, .975]).tolist()}

    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))

    print("\n==================== LOCKED TEST SUMMARY (TRACE-v2) ====================", flush=True)
    for k in (
        "level:L0:all", "level:A:all", "level:AH:all", "level:V2_noSR:all", "level:V2_single:all", "level:V2:all",
        "level:near:V2:all", "level:perm:V2:all", "real-near:V2:all", "real-donor:V2:all",
        "level:V2@unseen:all", "real-near:V2@unseen:all",
        "V2-AH:all", "V2-A:all", "V2-L0:all", "V2-V2_noSR:all", "V2_single-AH:all", "V2_single-V2_noSR:all",
        "mask_a:near:V2:all", "mask_b:near:V2:all", "mask_a:donor:V2:all", "mask_b:donor:V2:all",
    ):
        if k not in res:
            continue
        v = res[k]
        print(f"  {k:28s}: {v['est']:+.4f}  crossed 95% CI [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]", flush=True)
    print("  Top-1 (sent):", {m: round(res[f"top1:{m}:all"], 4) for m in all_methods}, flush=True)
    print("  Subjects improved:", {k: v for k, v in res.items() if k.startswith("subjects_improved:")}, flush=True)
    print("  Accum V2:", {k: round(res[f"accum:V2:k{k}"]["nra"], 4) for k in (1, 2, 4, 8)}, flush=True)
    print(f"\nSaved all outputs to {OUT} ({res['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
