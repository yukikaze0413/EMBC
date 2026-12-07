"""Full 5-fold development CV for TRACE-v2 (strictly excludes locked test split at load time).

Architecture (all strictly linear in within-recording centred EEG -> exact offset cancellation & near ~= 0.500):
  1. jw3  : 5 seeds of ResMLP (3 blocks, d_phi=64, hidden=256, drop=0.20, win=3) on Joint [FRP_384(p=0.5), Band_TRT_128(p=1.0), Band_FFD_64(p=1.0)]
            with within-recording centred block-Ridge (frp=400, band=600) + Empirical-Bayes hierarchical subject precision P_u (n0_var=2000, n0_corr=20000).
  2. jw5  : 5 seeds of ResMLP (same, win=5) on Joint.
  3. band : 3 seeds of ResMLP (win=3) on full-coverage Band_TRT (k=64, p=1.0, within-rec PCA + MSE + Ridge(300) + EB P_u).
  4. frp  : 3 seeds of ResMLP (win=3) on FRP (k=384, p=0.5, within-rec Ridge(150) + EB P_u).

Evaluation:
  - Within each stream, seeds are averaged directly on raw scores (100% inductive, zero eval statistics).
  - Across the 4 streams, conditional-logit fusion weights are cross-fitted strictly on the other 4 dev folds (matching dev_summary.py).
  - Reports real NRA (rec-mean & sent-mean + 95% sent bootstrap CI), Top-1, near NRA, R-N + CI, random within-sentence EEG perm control,
    single-seed 5-fold CV (jw3_s0), per-fold breakdown, and paired comparison vs baseline TRACE-AH (A_HW_l100) across 1,227 dev sentences & 30 readers.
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

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "studyA/scripts"), str(ROOT / "scripts"), str(ROOT)]
from dev_summary import load_deep, sent_boot, summarize as summarize_ah  # noqa: E402
from fusion_dev import evaluate, fit_weights, pad  # noqa: E402
from opt_trace import build_text_inputs, load_dev  # noqa: E402
from opt_ah4 import Fold4, rec_center_np  # noqa: E402
from opt_ah5 import train_res  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "dev_opt_v2"
DEV = torch.device("cuda:0")

JOINT_SPEC = {"frp": (384, 0.5), "band": (128, 1.0), "band_ffd": (64, 1.0)}
JOINT_LAMS = {"frp": 400.0, "band": 600.0, "band_ffd": 600.0}
N0_VAR = 2000.0
N0_CORR = 20000.0
RES_KW = dict(d_phi=64, hidden=256, n_blocks=3, drop=0.20, ln_phi=False, wd=1e-4, alpha_mse=1.0, con_lr=1e-3, patience=3)


def fit_ridge_eb_gpu(F: Fold4, H, W0, b0, mask, *, block_lams, n0_var=N0_VAR, n0_corr=N0_CORR):
    """GPU-accelerated within-recording centred Ridge D_u + Empirical-Bayes hierarchical subject precision P_u."""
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

    # Stack all 30 subjects' hierarchical correlation matrices and invert in one batched GPU call!
    c_stack = np.empty((F.n_subj, D_dim, D_dim), np.float64)
    inv_sd_stack = np.empty((F.n_subj, D_dim), np.float64)
    for u in range(F.n_subj):
        mu = sub_m == u
        ru = resid[mu]
        nu = len(ru)
        sdu_emp = ru.std(0) + 1e-12
        beta = nu / (nu + n0_var)
        alpha = nu / (nu + n0_corr)
        sdu = (1.0 - beta) * sd0 + beta * sdu_emp
        inv_sd_stack[u] = 1.0 / sdu
        rnu = ru / sdu_emp
        cu = (rnu.T @ rnu) / max(nu, 1)
        c_stack[u] = (1.0 - alpha) * C0_reg + alpha * cu

    with torch.no_grad():
        C_t = torch.from_numpy(c_stack).to(DEV)
        P_c = torch.linalg.inv(C_t).cpu().numpy()
    P_u = (P_c * inv_sd_stack[:, :, None]) * inv_sd_stack[:, None, :]
    return D, P_u, sh0


def score_with_perm(F: Fold4, H, nw, W0, D, P_u, perm_seed=0):
    """Score real, near (temporal neighbour), and perm (within-recording word-permuted EEG) controls."""
    d_phi = W0.shape[0]
    W_u = W0[None] + D
    A_all = np.zeros((len(F.wo), d_phi), np.float64)
    for u in range(F.n_subj):
        m = (~F.tr) & (F.subj == u)
        if m.any():
            A_all[m] = F.Y[m].astype(np.float64) @ P_u[u] @ W_u[u].T

    def ev(rec, n_max=None):
        ix = F.ev_rows.get(rec, np.array([], np.int64))
        p = F.pos[ix]
        if n_max is not None:
            ix, p = ix[p < n_max], p[p < n_max]
        a = A_all[ix]
        return p, (a - a.mean(0)) if len(ix) else a

    rng = np.random.default_rng(perm_seed)
    res = []
    for rec, m in F.meta.iterrows():
        q = int(m["sid"])
        pool = F.pools[q]
        if len(pool) < 2:
            continue
        TC = H[pool, :nw[q]]
        ti = int(np.flatnonzero(pool == q)[0])
        p, a = ev(rec)
        sr = np.einsum("kmd,md->k", TC[:, p], a) if len(p) else np.zeros(len(pool))
        # Within-sentence word-permutation negative control (fixed seed per recording)
        if len(p) > 1:
            ap = a[rng.permutation(len(p))]
            sp = np.einsum("kmd,md->k", TC[:, p], ap)
        else:
            sp = np.zeros(len(pool))
        item = {"rec": rec, "subject": m["subject"], "sid": q, "pool": pool, "true_idx": ti,
                "real": sr.astype(np.float32), "perm": sp.astype(np.float32)}
        nb = F.near.get(rec)
        if nb is not None:
            pn, an = ev(nb, n_max=F.n_words[q])
            sn = np.einsum("kmd,md->k", TC[:, pn], an) if len(pn) else np.zeros(len(pool))
            item["near"] = sn.astype(np.float32)
        res.append(item)
    return res


def avg_seed_results(res_list):
    """Inductively average raw scores across seeds (zero eval-set statistics)."""
    out = []
    n = len(res_list)
    for i in range(len(res_list[0])):
        r0 = res_list[0][i]
        item = {k: r0[k] for k in ("rec", "subject", "sid", "pool", "true_idx")}
        for key in ("real", "near", "perm"):
            if key in r0:
                item[key] = (sum(rl[i][key].astype(np.float64) for rl in res_list) / n).astype(np.float32)
        out.append(item)
    return out


def nra_of(res, key="real"):
    vals = []
    for r in res:
        if key not in r:
            continue
        s = r[key]
        st = s[r["true_idx"]]
        rk = 1 + np.sum(s > st) + (np.sum(s == st) - 1) / 2
        vals.append((len(s) - rk) / (len(s) - 1))
    return float(np.mean(vals))


def run_fold(f, words, arrays, reg, t, hid12, hid20):
    fpath = OUT / f"fold{f}_streams.pkl"
    if fpath.exists():
        print(f"[fold {f}] loading cached {fpath}", flush=True)
        return pickle.load(fpath.open("rb"))

    t0 = time.time()
    print(f"\n==================== FOLD {f} ====================", flush=True)
    F_j = Fold4(f, "joint", JOINT_SPEC, 0.0, words, arrays, reg, rec_pca=False)
    F_b = Fold4(f, "band", 64, 1.0, words, arrays, reg, rec_pca=True)
    F_f = Fold4(f, "frp", 384, 0.5, words, arrays, reg, rec_pca=False)
    X, nw = build_text_inputs(reg, t, hid12, hid20, F_j.train_sids, rich=False)
    print(f"  [fold {f}] data built in {time.time() - t0:.1f}s (joint={len(F_j.wo)}, band={len(F_b.wo)}, frp={len(F_f.wo)})", flush=True)

    # Stream 1: jw3 (5 seeds)
    jw3_seeds = []
    for s in range(5):
        H, W0, b0, inf = train_res(F_j, X, nw, win=3, rec_mse=False, rec_P0=True, seed=s, **RES_KW)
        D, P_u, _ = fit_ridge_eb_gpu(F_j, H, W0, b0, F_j.tr, block_lams=JOINT_LAMS)
        r = score_with_perm(F_j, H, nw, W0, D, P_u, perm_seed=1000 * f + s)
        jw3_seeds.append(r)
        print(f"  [f{f}] jw3 s{s}: real={nra_of(r,'real'):.5f} near={nra_of(r,'near'):.5f} perm={nra_of(r,'perm'):.5f} ({inf['sec']}s)", flush=True)

    # Stream 2: jw5 (5 seeds)
    jw5_seeds = []
    for s in range(5):
        H, W0, b0, inf = train_res(F_j, X, nw, win=5, rec_mse=False, rec_P0=True, seed=s, **RES_KW)
        D, P_u, _ = fit_ridge_eb_gpu(F_j, H, W0, b0, F_j.tr, block_lams=JOINT_LAMS)
        r = score_with_perm(F_j, H, nw, W0, D, P_u, perm_seed=2000 * f + s)
        jw5_seeds.append(r)
        print(f"  [f{f}] jw5 s{s}: real={nra_of(r,'real'):.5f} near={nra_of(r,'near'):.5f} perm={nra_of(r,'perm'):.5f} ({inf['sec']}s)", flush=True)

    # Stream 3: band64 rec_all (3 seeds)
    band_seeds = []
    for s in range(3):
        H, W0, b0, inf = train_res(F_b, X, nw, win=3, rec_mse=True, rec_P0=True, seed=s, **RES_KW)
        D, P_u, _ = fit_ridge_eb_gpu(F_b, H, W0, b0, F_b.tr, block_lams={"band": 300.0})
        r = score_with_perm(F_b, H, nw, W0, D, P_u, perm_seed=3000 * f + s)
        band_seeds.append(r)
        print(f"  [f{f}] band s{s}: real={nra_of(r,'real'):.5f} near={nra_of(r,'near'):.5f} ({inf['sec']}s)", flush=True)

    # Stream 4: frp384 (3 seeds)
    frp_seeds = []
    for s in range(3):
        H, W0, b0, inf = train_res(F_f, X, nw, win=3, rec_mse=False, rec_P0=True, seed=s, **RES_KW)
        D, P_u, _ = fit_ridge_eb_gpu(F_f, H, W0, b0, F_f.tr, block_lams={"frp": 150.0})
        r = score_with_perm(F_f, H, nw, W0, D, P_u, perm_seed=4000 * f + s)
        frp_seeds.append(r)
        print(f"  [f{f}] frp s{s}:  real={nra_of(r,'real'):.5f} near={nra_of(r,'near'):.5f} ({inf['sec']}s)", flush=True)

    payload = {
        "fold": f,
        "jw3_s0": jw3_seeds[0],
        "jw3": avg_seed_results(jw3_seeds),
        "jw5": avg_seed_results(jw5_seeds),
        "band": avg_seed_results(band_seeds),
        "frp": avg_seed_results(frp_seeds),
        "minutes": round((time.time() - t0) / 60.0, 2),
    }
    print(f"  [f{f} DONE in {payload['minutes']:.1f}m] jw3_s0={nra_of(payload['jw3_s0']):.5f} "
          f"jw3={nra_of(payload['jw3']):.5f} jw5={nra_of(payload['jw5']):.5f} "
          f"band={nra_of(payload['band']):.5f} frp={nra_of(payload['frp']):.5f}", flush=True)
    with fpath.open("wb") as fh:
        pickle.dump(payload, fh)
    return payload


def eval_streams(all_folds, stream_names):
    """Exact dev_summary.py cross-fitted conditional-logit fusion across the 5 dev folds."""
    by = {}
    for pl in all_folds:
        f = pl["fold"]
        for sn in stream_names:
            for r in pl[sn]:
                d = by.setdefault(r["rec"], {k: r[k] for k in ("rec", "subject", "sid", "pool", "true_idx")}
                                  | {"fold": f, "real": {}, "near": {}, "perm": {}})
                d["real"][sn] = r["real"].astype(np.float64)
                d["perm"][sn] = r["perm"].astype(np.float64)
                if "near" in r:
                    d["near"][sn] = r["near"].astype(np.float64)
    res = [d for d in by.values() if len(d["pool"]) > 1]
    for d in res:
        if len(d["near"]) < len(stream_names):
            d.pop("near", None)

    def run_key(key, W_fit=None, sd_fit=None):
        sub = [d for d in res if key in d]
        for d in sub:
            d["derived"] = d[key]
        S_, M, t, sd = pad(sub, list(stream_names))
        if W_fit is None:
            folds = np.array([d["fold"] for d in sub])
            W_fit = {f: fit_weights(S_[folds != f], M[folds != f], t[folds != f]) for f in np.unique(folds)}
            sd_fit = sd
        else:
            S_ = S_ * (sd / sd_fit)
        f2 = np.array([d["fold"] for d in sub])
        frames = []
        for f in np.unique(f2):
            e = evaluate(S_[f2 == f], M[f2 == f], t[f2 == f], W_fit[f])
            e["rec"] = [d["rec"] for d in sub if d["fold"] == f]
            e["sid"] = [d["sid"] for d in sub if d["fold"] == f]
            e["subject"] = [d["subject"] for d in sub if d["fold"] == f]
            e["fold"] = f
            frames.append(e)
        return pd.concat(frames).set_index("rec"), W_fit, sd_fit

    real, W, sd = run_key("real")
    near, _, _ = run_key("near", W, sd)
    perm, _, _ = run_key("perm", W, sd)
    both = real.join(near[["nra"]], rsuffix="_near", how="inner")
    d_rn = (both["nra"] - both["nra_near"]).groupby(both["sid"]).mean()
    sent_nra = real.groupby("sid")["nra"].mean()
    sent_top1 = real.groupby("sid")["top1"].mean()
    per_fold = {int(f): {"nra": round(float(g["nra"].mean()), 5),
                         "nra_sent": round(float(g.groupby("sid")["nra"].mean().mean()), 5),
                         "near": round(float(both.loc[g.index.intersection(both.index), "nra_near"].mean()), 5)}
                for f, g in real.groupby("fold")}
    summary = {
        "streams": list(stream_names),
        "nra": float(real["nra"].mean()),
        "nra_sentmean": float(sent_nra.mean()),
        "nra_ci_sent": sent_boot(sent_nra),
        "top1_rec": float(real["top1"].mean()),
        "top1_sent": float(sent_top1.mean()),
        "near_nra": float(both["nra_near"].mean()),
        "perm_nra": float(perm["nra"].mean()),
        "real_minus_near": float(d_rn.mean()),
        "real_minus_near_ci": sent_boot(d_rn),
        "n_rec": int(len(real)),
        "n_sent": int(len(sent_nra)),
        "per_fold": per_fold,
        "weights_by_fold": {int(f): (W[f] / sd).tolist() for f in W},
    }
    return summary, real


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    words, arrays, reg, t, hid12, hid20 = load_dev()
    all_folds = [run_fold(f, words, arrays, reg, t, hid12, hid20) for f in range(5)]

    # Load baseline TRACE-AH 5-fold dev results for exact paired comparison!
    ah_sum, ah_per = summarize_ah(load_deep("dev_hier_deep", "A_HW_l100"))

    configs = {
        "V2_single_jw3_s0": ["jw3_s0"],
        "V2_5x_jw3": ["jw3"],
        "V2_5x_jw5": ["jw5"],
        "V2_3x_band64": ["band"],
        "V2_3x_frp384": ["frp"],
        "V2_10x_joint": ["jw3", "jw5"],
        "V2_10x_joint+band": ["jw3", "jw5", "band"],
        "V2_full_4stream": ["jw3", "jw5", "band", "frp"],
    }
    report = {"baseline_AH": ah_sum, "models": {}, "paired_vs_AH": {}}
    print("\n==================== 5-FOLD DEV CV SUMMARY ====================", flush=True)
    print(f"{'Baseline TRACE-AH':22s} | NRA={ah_sum['nra']:.4f} (sent {ah_sum['nra_sentmean']:.4f} "
          f"[{ah_sum['nra_ci_sent'][0]:.4f},{ah_sum['nra_ci_sent'][1]:.4f}]) | top1={ah_sum['top1']:.4f} "
          f"| near={ah_sum['near_nra']:.4f} | R-N={ah_sum['real_minus_near']:+.4f}", flush=True)

    for name, snames in configs.items():
        sm, per = eval_streams(all_folds, snames)
        report["models"][name] = sm
        diff = (per["nra"] - ah_per["nra"].reindex(per.index)).dropna()
        diff_sent = diff.groupby(per.loc[diff.index, "sid"]).mean()
        diff_subj = diff.groupby(per.loc[diff.index, "subject"]).mean()
        pinfo = {
            "diff_rec": float(diff.mean()),
            "diff_sent": float(diff_sent.mean()),
            "ci_sent": sent_boot(diff_sent),
            "n_subj_improved": int((diff_subj > 0).sum()),
            "n_subj_total": int(len(diff_subj)),
            "median_subj_diff": float(diff_subj.median()),
        }
        report["paired_vs_AH"][name] = pinfo
        print(f"{name:22s} | NRA={sm['nra']:.4f} (sent {sm['nra_sentmean']:.4f} "
              f"[{sm['nra_ci_sent'][0]:.4f},{sm['nra_ci_sent'][1]:.4f}]) | top1={sm['top1_sent']:.4f} "
              f"| near={sm['near_nra']:.4f} | perm={sm['perm_nra']:.4f} | R-N={sm['real_minus_near']:+.4f} "
              f"| vs AH {pinfo['diff_sent']:+.4f} [{pinfo['ci_sent'][0]:+.4f},{pinfo['ci_sent'][1]:+.4f}] "
              f"({pinfo['n_subj_improved']}/{pinfo['n_subj_total']} subj)", flush=True)

    (OUT / "dev_5fold_summary.json").write_text(json.dumps(report, indent=2, default=float))
    print("\nSaved:", OUT / "dev_5fold_summary.json", flush=True)


if __name__ == "__main__":
    main()
