"""Part B: Length-Matched Gaussian Noise diagnostic on trained full ZuCo 1.0+2.0 GLIM (Tenedios & Moshfeghi 2026 protocol).

Loads the exact locked full ZuCo 1.0+2.0 GLIM checkpoint (experiments/runs/glim/final_real/checkpoints/epoch=59.ckpt) and runs
inference-only noise controls on the locked full ZuCo 1.0+2.0 test set (zero retraining):
  1. real_verify       : Real EEG (sanity check against saved glim_test.pkl)
  2. len_noise_dist    : Length-Matched Gaussian Noise drawn from empirical per-channel test signal N(mu_c, sigma_c^2)
                         ONLY on [:eeg_len, :104], preserving zero-padding [eeg_len:]==0 and mask m[:eeg_len]=1 (5 draws)
  3. len_noise_std     : Length-Matched standard Gaussian N(0, 1) on [:eeg_len, :104], preserving padding/mask (5 draws)
  4. full_noise_dist   : Full-window Gaussian Noise N(mu_c, sigma_c^2) on ALL 1280 steps with m[:]=1 (no length cue, 5 draws)
  5. zero_mask         : All-zero EEG with real length mask m[:eeg_len]=1 (pure attention-mask / padding boundary cue)
Also evaluates (2) and (4) with task prompt forced to <NR> to isolate task-prompt vs length-mask effects.

Run with: external/venv_glim/bin/python experiments/length_bias_glim.py
Outputs -> experiments/runs/length_bias_audit/partB_glim.json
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "experiments"), str(ROOT)]
import glim_run as G  # noqa: E402
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.baselines import center_loo  # noqa: E402
from e2t.decode import make_pools  # noqa: E402
from trace_core import nra  # noqa: E402

S = ROOT / "experiments"
OUT = S / "runs" / "length_bias_audit"
CKPT = S / "runs" / "glim" / "final_real" / "checkpoints" / "epoch=59.ckpt"
N_DRAWS = 5


def reader_of(rec: str) -> str:
    p = rec.split(":")[0]
    return p.split("_")[0] + "_" + p.split("_")[-1]


def compute_test_channel_stats(eeg_mmap, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Empirical per-channel mean & std across valid timesteps [:eeg_len] of test recordings."""
    s1 = np.zeros(104, dtype=np.float64)
    s2 = np.zeros(104, dtype=np.float64)
    cnt = 0
    for r in test.itertuples():
        L = int(r.eeg_len)
        seg = np.asarray(eeg_mmap[int(r.eeg_index), :L, :], dtype=np.float64)
        s1 += seg.sum(axis=0)
        s2 += (seg * seg).sum(axis=0)
        cnt += L
    mu = (s1 / cnt).astype(np.float32)
    var = np.maximum(s2 / cnt - mu.astype(np.float64) ** 2, 1e-8)
    sd = np.sqrt(var).astype(np.float32)
    return mu, sd


@torch.no_grad()
def glim_embed_mode(
    model,
    recs: pd.DataFrame,
    eeg_mmap,
    mode: str,
    mu: np.ndarray,
    sd: np.ndarray,
    seed: int = 0,
    force_nr: bool = False,
) -> dict[str, np.ndarray]:
    emb = {}
    rows = list(recs.itertuples())
    for b in range(0, len(rows), 32):
        chunk = rows[b : b + 32]
        xs, ms = [], []
        for r in chunk:
            L = int(r.eeg_len)
            idx = int(r.eeg_index)
            x = np.zeros((1280, 128), np.float32)
            m = np.zeros(1280, np.int8)
            rng = np.random.default_rng(seed * 1_000_003 + idx)
            if mode == "real":
                x[:, :104] = eeg_mmap[idx]
                m[:L] = 1
            elif mode == "len_noise_dist":
                x[:L, :104] = rng.normal(mu, sd, size=(L, 104)).astype(np.float32)
                m[:L] = 1
            elif mode == "len_noise_std":
                x[:L, :104] = rng.standard_normal((L, 104)).astype(np.float32)
                m[:L] = 1
            elif mode == "full_noise_dist":
                x[:, :104] = rng.normal(mu, sd, size=(1280, 104)).astype(np.float32)
                m[:] = 1
            elif mode == "zero_mask":
                m[:L] = 1
            else:
                raise ValueError(mode)
            xs.append(x)
            ms.append(m)
        x_t = torch.from_numpy(np.stack(xs)).cuda()
        m_t = torch.from_numpy(np.stack(ms)).cuda()
        task = tuple("<NR>" if (force_nr or r.glim_task != "task3") else "<TSR>" for r in chunk)
        prompts = [task, tuple(r.glim_dataset for r in chunk), tuple(r.glim_subject for r in chunk)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pid = model.p_embedder.encode(prompts, device=model.device)
            pe = model.p_embedder(pid, model.eval_pembed)
            h, _ = model.eeg_encoder(x_t, m_t, pe)
            _, vec = model.aligner.embed_eeg(h)
        vec = torch.nn.functional.normalize(vec.float().reshape(len(chunk), -1), dim=-1).cpu().numpy()
        for r, v in zip(chunk, vec):
            emb[r.rec] = v
    return emb


def score_df_from_dict(score_dict: dict, recs: pd.DataFrame, pools: dict, common: set[str], centre: bool) -> pd.DataFrame:
    sc = center_loo(score_dict, recs[["rec", "sid"]], pools) if centre else score_dict
    sid_of = dict(zip(recs["rec"], recs["sid"]))
    rows = []
    for rec, s in sc.items():
        if rec not in common:
            continue
        q = int(sid_of[rec])
        pool = pools[q]
        if len(pool) < 2:
            continue
        val, top1 = nra(s, pool, q)
        rows.append({"rec": rec, "sid": q, "nra": val, "top1": top1})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    eeg_mmap = np.load(S / "data" / "glim" / "eeg.npy", mmap_mode="r")
    G.EEG = eeg_mmap
    meta = pd.read_pickle(S / "data" / "glim" / "meta.pkl")
    reg = pd.read_csv(S / "data" / "registry" / "sentences.csv")
    reg["sid"] = np.arange(len(reg))
    sent_text = {int(s): " ".join(json.loads(w)) for s, w in zip(reg["sid"], reg["words_json"])}
    pools = make_pools(reg)
    test = meta[meta["split"] == "test"].reset_index(drop=True)

    # Match exact common recording set from compare_glim_v2
    ours = pd.read_pickle(S / "runs/test_v2/per_recording.pkl")
    glim_saved = pickle.load(open(S / "runs/glim/glim_test.pkl", "rb"))
    common = set(glim_saved["real"].keys()) & set(ours.loc[ours.method == "V2", "rec"])
    print(f"Loaded test recs={len(test)}, common with TRACE={len(common)}", flush=True)

    mu, sd = compute_test_channel_stats(eeg_mmap, test)
    print(f"Test valid EEG stats: mean(mu)={mu.mean():.4f}, mean(sd)={sd.mean():.4f}, "
          f"eeg_len quantiles={np.quantile(test['eeg_len'], [0, 0.25, 0.5, 0.75, 1]).tolist()}", flush=True)

    model = G.load_ckpt(CKPT)
    T = G.text_embeddings(model, sent_text)

    conditions = [
        ("real_verify", "real", 1, False),
        ("len_noise_dist", "len_noise_dist", N_DRAWS, False),
        ("len_noise_std", "len_noise_std", N_DRAWS, False),
        ("full_noise_dist", "full_noise_dist", N_DRAWS, False),
        ("zero_mask", "zero_mask", 1, False),
        ("len_noise_dist_nr", "len_noise_dist", N_DRAWS, True),
        ("full_noise_dist_nr", "full_noise_dist", N_DRAWS, True),
        ("zero_mask_nr", "zero_mask", 1, True),
    ]

    dfs_cen, dfs_raw = {}, {}
    for name, mode, n_draws, force_nr in conditions:
        t1 = time.time()
        draws_c, draws_r = [], []
        for k in range(n_draws):
            emb = glim_embed_mode(model, test, eeg_mmap, mode, mu, sd, seed=2026 + k, force_nr=force_nr)
            sc = G.scores_for(emb, test, T, pools)
            draws_c.append(score_df_from_dict(sc, test, pools, common, centre=True))
            draws_r.append(score_df_from_dict(sc, test, pools, common, centre=False))
        # Average per-recording NRA across draws
        for target_dict, dlist in ((dfs_cen, draws_c), (dfs_raw, draws_r)):
            base = dlist[0][["rec", "sid"]].copy()
            base["nra"] = np.mean([d["nra"].to_numpy() for d in dlist], axis=0)
            base["top1"] = np.mean([d["top1"].to_numpy() for d in dlist], axis=0)
            target_dict[name] = base
        print(f"  {name:20s} ({n_draws} draws, {time.time()-t1:.1f}s): "
              f"cen={dfs_cen[name].groupby('sid')['nra'].mean().mean():.4f}  "
              f"raw={dfs_raw[name].groupby('sid')['nra'].mean().mean():.4f}", flush=True)

    # Also include saved near & donor from glim_test.pkl for complete side-by-side decomposition
    dfs_cen["saved_real"] = score_df_from_dict(glim_saved["real"], test, pools, common, centre=True)
    dfs_raw["saved_real"] = score_df_from_dict(glim_saved["real"], test, pools, common, centre=False)
    dfs_cen["saved_near"] = score_df_from_dict(glim_saved["near"], test, pools, common, centre=True)
    dfs_raw["saved_near"] = score_df_from_dict(glim_saved["near"], test, pools, common, centre=False)

    sents = sorted(dfs_cen["real_verify"]["sid"].unique())
    readers = sorted(dfs_cen["real_verify"]["rec"].map(reader_of).unique())
    cb = Crossed(sents, readers)

    res = {
        "minutes": round((time.time() - t0) / 60.0, 2),
        "n_common_recordings": len(common),
        "n_sentences": len(sents),
        "n_draws": N_DRAWS,
        "eeg_len_quantiles": np.quantile(test["eeg_len"], [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "centered": {},
        "raw": {},
    }
    for name in dfs_cen:
        res["centered"][name] = cb.stat([(1, cb.matrix(dfs_cen[name], "nra"))])
        res["centered"][name]["top1"] = float(dfs_cen[name].groupby("sid")["top1"].mean().mean())
        res["raw"][name] = cb.stat([(1, cb.matrix(dfs_raw[name], "nra"))])
        res["raw"][name]["top1"] = float(dfs_raw[name].groupby("sid")["top1"].mean().mean())

    # Paired contrasts (centered & raw): len_noise_dist - full_noise_dist, real - len_noise_dist
    res["contrasts_centered"] = {
        "len_noise_dist - full_noise_dist": cb.stat(
            [(1, cb.matrix(dfs_cen["len_noise_dist"], "nra")), (-1, cb.matrix(dfs_cen["full_noise_dist"], "nra"))]
        ),
        "len_noise_dist_nr - full_noise_dist_nr": cb.stat(
            [(1, cb.matrix(dfs_cen["len_noise_dist_nr"], "nra")), (-1, cb.matrix(dfs_cen["full_noise_dist_nr"], "nra"))]
        ),
        "real - len_noise_dist": cb.stat(
            [(1, cb.matrix(dfs_cen["real_verify"], "nra")), (-1, cb.matrix(dfs_cen["len_noise_dist"], "nra"))]
        ),
        "zero_mask - full_noise_dist": cb.stat(
            [(1, cb.matrix(dfs_cen["zero_mask"], "nra")), (-1, cb.matrix(dfs_cen["full_noise_dist"], "nra"))]
        ),
    }
    res["contrasts_raw"] = {
        "len_noise_dist - full_noise_dist": cb.stat(
            [(1, cb.matrix(dfs_raw["len_noise_dist"], "nra")), (-1, cb.matrix(dfs_raw["full_noise_dist"], "nra"))]
        ),
        "len_noise_dist_nr - full_noise_dist_nr": cb.stat(
            [(1, cb.matrix(dfs_raw["len_noise_dist_nr"], "nra")), (-1, cb.matrix(dfs_raw["full_noise_dist_nr"], "nra"))]
        ),
        "real - len_noise_dist": cb.stat(
            [(1, cb.matrix(dfs_raw["real_verify"], "nra")), (-1, cb.matrix(dfs_raw["len_noise_dist"], "nra"))]
        ),
    }

    # Length-stratified GLIM (by eeg_len quartiles)
    elen_of = dict(zip(test["rec"], test["eeg_len"]))
    q_len = pd.qcut(dfs_cen["real_verify"]["rec"].map(elen_of), q=4, duplicates="drop")
    by_elen = {}
    for b in q_len.cat.categories:
        recs_b = set(dfs_cen["real_verify"].loc[q_len == b, "rec"])
        sub_r = dfs_cen["real_verify"][dfs_cen["real_verify"]["rec"].isin(recs_b)]
        sub_ln = dfs_cen["len_noise_dist"][dfs_cen["len_noise_dist"]["rec"].isin(recs_b)]
        sub_fn = dfs_cen["full_noise_dist"][dfs_cen["full_noise_dist"]["rec"].isin(recs_b)]
        by_elen[str(b)] = {
            "n_recs": len(sub_r),
            "real_cen": float(sub_r["nra"].mean()),
            "len_noise_cen": float(sub_ln["nra"].mean()),
            "full_noise_cen": float(sub_fn["nra"].mean()),
        }
    res["by_eeg_len_quartile_rec_mean"] = by_elen

    (OUT / "partB_glim.json").write_text(json.dumps(res, indent=2, default=float))

    print("\n================ PART B: GLIM LENGTH-MATCHED NOISE AUDIT ================", flush=True)
    for k in ("saved_real", "real_verify", "saved_near", "len_noise_dist", "len_noise_std",
              "full_noise_dist", "zero_mask", "len_noise_dist_nr", "full_noise_dist_nr", "zero_mask_nr"):
        vc = res["centered"][k]
        vr = res["raw"][k]
        print(f"  {k:20s}:  centered={vc['est']:.4f} [{vc['ci_crossed'][0]:.4f},{vc['ci_crossed'][1]:.4f}]  "
              f"raw={vr['est']:.4f} [{vr['ci_crossed'][0]:.4f},{vr['ci_crossed'][1]:.4f}]", flush=True)
    print("\n--- Paired Contrasts (Centered) ---", flush=True)
    for k, v in res["contrasts_centered"].items():
        print(f"  {k:40s}: {v['est']:+.4f} [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]", flush=True)
    print("\n--- Paired Contrasts (Raw) ---", flush=True)
    for k, v in res["contrasts_raw"].items():
        print(f"  {k:40s}: {v['est']:+.4f} [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]", flush=True)


if __name__ == "__main__":
    main()
