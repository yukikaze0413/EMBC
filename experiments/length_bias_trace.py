"""Part A: Length-stratified & character-length-matched subpool audit for TRACE (full ZuCo 1.0+2.0 locked test).

Directly addresses Tenedios & Moshfeghi (NeurIPS 2026) length-bias diagnostics in the reading-EEG setting:
  1. Length-stratified evaluation by sentence word count (n_words quartiles), fixated word count (|F| quartiles),
     and total reading duration sum(TRT) quartiles.
  2. Character-length-matched subpool evaluation within each fixed-n_words candidate pool (delta <= 5, 10, 15 chars,
     and closest 50% of candidates by total character length), verifying TRACE does not rely on character-length /
     reading-duration differences among equal-word-count candidates.
  3. Comparison against a pure reading-time -> character-length oracle heuristic within same-n_words pools.

Zero retraining; reads locked test_v2/raw_scores.pkl and per_recording.pkl.
Outputs -> experiments/runs/length_bias_audit/partA_trace.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments"), str(ROOT / "scripts"), str(ROOT)]
from crossed_bootstrap import Crossed  # noqa: E402
from trace_core import nra  # noqa: E402

S = ROOT / "experiments"
OUT = S / "runs" / "length_bias_audit"


def reader_of(rec: str) -> str:
    p = rec.split(":")[0]
    return p.split("_")[0] + "_" + p.split("_")[-1]


def crossed_summary(df: pd.DataFrame, cols: list[str], diffs: list[tuple[str, str, str]]) -> dict:
    sents = sorted(df["sid"].unique())
    readers = sorted(df["rec"].map(reader_of).unique())
    cb = Crossed(sents, readers)
    out = {"n_sents": len(sents), "n_readers": len(readers), "n_recs": len(df)}
    for c in cols:
        sub = df[df[c].notna()]
        if len(sub) < 2:
            out[c] = None
            continue
        out[c] = cb.stat([(1, cb.matrix(sub, c))])
    for name, c1, c2 in diffs:
        sub = df[df[c1].notna() & df[c2].notna()]
        if len(sub) < 2:
            out[name] = None
            continue
        out[name] = cb.stat([(1, cb.matrix(sub, c1)), (-1, cb.matrix(sub, c2))])
    if "top1" in df.columns:
        out["top1"] = float(df.groupby("sid")["top1"].mean().mean())
    return out


def eval_char_subpool(raw_v2: dict, char_len: np.ndarray, mode: str, param: float) -> pd.DataFrame:
    rows = []
    for rec, d in raw_v2.items():
        q = int(d["sid"])
        pool = np.asarray(d["pool"], dtype=int)
        diffs = np.abs(char_len[pool] - char_len[q])
        if mode == "delta":
            keep = diffs <= param
        elif mode == "half":
            # Keep closest ceil(50%) of pool (always including q itself, ties broken deterministically)
            k = max(2, int(np.ceil(len(pool) * param)))
            order = np.argsort(diffs, kind="stable")
            keep = np.zeros(len(pool), dtype=bool)
            keep[order[:k]] = True
            keep[pool == q] = True
        else:
            raise ValueError(mode)
        sub_pool = pool[keep]
        if len(sub_pool) < 2:
            continue
        r = {"rec": rec, "sid": q, "pool_size_full": len(pool), "pool_size_sub": len(sub_pool)}
        r["real"], r["top1"] = nra(d["real"][keep], sub_pool, q)
        if "near" in d and d["near"] is not None:
            r["near"] = nra(d["near"][keep], sub_pool, q)[0]
            r["real@near"] = r["real"]
        if "near:ctrl_b" in d and d["near:ctrl_b"] is not None:
            cs = int(d["near_sid"])
            r["real_drop"] = nra(d["real"][keep], sub_pool, q, drop=cs)[0]
            r["ctrl_b"] = nra(d["near:ctrl_b"][keep], sub_pool, q, drop=cs)[0]
        if "donor" in d and d["donor"] is not None:
            ds = int(d["donor_sid"])
            r["donor"] = nra(d["donor"][keep], sub_pool, q, drop=ds)[0]
            r["real@donor"] = nra(d["real"][keep], sub_pool, q, drop=ds)[0]
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    reg["words_list"] = reg["words_json"].map(json.loads)
    reg["char_len"] = reg["words_list"].map(lambda ws: sum(len(w) for w in ws))
    char_len = reg["char_len"].to_numpy(dtype=np.int32)
    nw_of = dict(zip(reg["sid"], reg["n_words"]))
    cl_of = dict(zip(reg["sid"], reg["char_len"]))

    # Load per-recording fixation count |F| and total reading time sum(TRT) from words.pkl
    words = pd.read_pickle(S / "data/prepared/words.pkl")
    words_ok = words[words["fixated"] & words["eeg_ok"]]
    w_test = words_ok[words_ok["split"] == "test"]
    rec_stats = w_test.groupby("rec").agg(
        n_fix_words=("word_pos", "count"),
        sum_trt=("TRT", "sum"),
        mean_trt=("TRT", "mean"),
    )

    pr = pd.read_pickle(S / "runs/test_v2/per_recording.pkl")
    df = pr[pr["method"] == "V2"].copy().reset_index(drop=True)
    df["n_words"] = df["sid"].map(nw_of)
    df["char_len"] = df["sid"].map(cl_of)
    df = df.join(rec_stats, on="rec")

    raw = pickle.load(open(S / "runs/test_v2/raw_scores.pkl", "rb"))["V2"]
    pool_sz = {rec: len(d["pool"]) for rec, d in raw.items()}
    df["pool_size"] = df["rec"].map(pool_sz)

    cols = ["real", "near", "donor", "perm", "near:ctrl_b"]
    diffs = [("real-near", "real@near", "near"), ("maskB", "near:real_drop", "near:ctrl_b")]

    res: dict = {"overall": crossed_summary(df, cols, diffs)}

    # 1. Stratify by sentence word count n_words (quartiles across the 303 test sentences)
    sent_nw = df.groupby("sid")["n_words"].first()
    q_nw = pd.qcut(sent_nw, q=4, duplicates="drop")
    nw_bins = {}
    for b in q_nw.cat.categories:
        sids_b = set(q_nw[q_nw == b].index)
        sub = df[df["sid"].isin(sids_b)]
        st = crossed_summary(sub, cols, diffs)
        st["n_words_min"] = int(sub["n_words"].min())
        st["n_words_max"] = int(sub["n_words"].max())
        st["mean_pool_size"] = float(sub.groupby("sid")["pool_size"].first().mean())
        nw_bins[str(b)] = st
    res["by_n_words_quartile"] = nw_bins

    # 2. Stratify by fixated word count |F| (quartiles across recordings)
    q_nf = pd.qcut(df["n_fix_words"], q=4, duplicates="drop")
    nf_bins = {}
    for b in q_nf.cat.categories:
        sub = df[q_nf == b]
        st = crossed_summary(sub, cols, diffs)
        st["n_fix_min"] = int(sub["n_fix_words"].min())
        st["n_fix_max"] = int(sub["n_fix_words"].max())
        nf_bins[str(b)] = st
    res["by_n_fix_quartile"] = nf_bins

    # 3. Stratify by total reading duration sum(TRT) (quartiles across recordings)
    q_trt = pd.qcut(df["sum_trt"], q=4, duplicates="drop")
    trt_bins = {}
    for b in q_trt.cat.categories:
        sub = df[q_trt == b]
        st = crossed_summary(sub, cols, diffs)
        st["sum_trt_min_ms"] = float(sub["sum_trt"].min())
        st["sum_trt_max_ms"] = float(sub["sum_trt"].max())
        trt_bins[str(b)] = st
    res["by_sum_trt_quartile"] = trt_bins

    # 4. Sentence-level & recording-level correlations with length/pool size
    sent_df = df.groupby("sid").agg(
        real=("real", "mean"),
        near=("near", "mean"),
        n_words=("n_words", "first"),
        char_len=("char_len", "first"),
        pool_size=("pool_size", "first"),
    )
    res["correlations"] = {
        "sent_real_vs_n_words": float(sent_df["real"].corr(sent_df["n_words"])),
        "sent_real_vs_char_len": float(sent_df["real"].corr(sent_df["char_len"])),
        "sent_real_vs_pool_size": float(sent_df["real"].corr(sent_df["pool_size"])),
        "rec_real_vs_n_fix_words": float(df["real"].corr(df["n_fix_words"])),
        "rec_real_vs_sum_trt": float(df["real"].corr(df["sum_trt"])),
    }

    # 5. Character-length-matched subpools within fixed n_words
    subpools = {}
    for label, mode, param in [
        ("char_delta_15", "delta", 15),
        ("char_delta_10", "delta", 10),
        ("char_delta_5", "delta", 5),
        ("char_closest_50pct", "half", 0.50),
    ]:
        sdf = eval_char_subpool(raw, char_len, mode, param)
        st = crossed_summary(
            sdf,
            ["real", "near", "ctrl_b"],
            [("real-near", "real@near", "near"), ("maskB", "real_drop", "ctrl_b")],
        )
        st["mean_pool_full"] = float(sdf["pool_size_full"].mean())
        st["mean_pool_sub"] = float(sdf["pool_size_sub"].mean())
        subpools[label] = st
    res["char_length_matched_subpools"] = subpools

    # 6. Pure duration->char_len heuristic baseline (what can sum(TRT) alone do inside same-n_words pools?)
    # Fit linear mapping char_len ~ sum_trt + n_words on DEV recordings per subject, evaluate -|pred - char_len(c)| on TEST
    w_dev = words_ok[words_ok["split"] == "dev"].groupby(["rec", "subject", "sid"]).agg(
        sum_trt=("TRT", "sum"), n_fix=("word_pos", "count")
    ).reset_index()
    w_dev["char_len"] = w_dev["sid"].map(cl_of)
    w_dev["n_words"] = w_dev["sid"].map(nw_of)
    # Global + per-subject linear fit of char_len from [1, sum_trt, n_fix, n_words]
    betas = {}
    Xg = np.column_stack([np.ones(len(w_dev)), w_dev["sum_trt"], w_dev["n_fix"], w_dev["n_words"]])
    beta_g, *_ = np.linalg.lstsq(Xg, w_dev["char_len"].to_numpy(), rcond=None)
    for subj, g in w_dev.groupby("subject"):
        Xs = np.column_stack([np.ones(len(g)), g["sum_trt"], g["n_fix"], g["n_words"]])
        betas[subj], *_ = np.linalg.lstsq(Xs, g["char_len"].to_numpy(), rcond=None)
    heur_rows = []
    for r in df.itertuples():
        d = raw[r.rec]
        pool = np.asarray(d["pool"], dtype=int)
        b = betas.get(r.subject, beta_g)
        pred_cl = float(b[0] + b[1] * r.sum_trt + b[2] * r.n_fix_words + b[3] * r.n_words)
        sc_h = -np.abs(char_len[pool] - pred_cl)
        val_h, top1_h = nra(sc_h, pool, int(r.sid))
        heur_rows.append({"rec": r.rec, "sid": int(r.sid), "heur_nra": val_h, "top1": top1_h})
    hdf = pd.DataFrame(heur_rows)
    res["duration_charlen_heuristic_in_same_nwords_pool"] = crossed_summary(hdf, ["heur_nra"], [])

    (OUT / "partA_trace.json").write_text(json.dumps(res, indent=2, default=float))

    print("\n================ PART A: TRACE LENGTH-BIAS & SUBPOOL AUDIT ================", flush=True)
    ov = res["overall"]
    print(f"OVERALL (303 sents, {ov['n_recs']} recs): Real={ov['real']['est']:.4f}, Near={ov['near']['est']:.4f}, "
          f"R-N=+{ov['real-near']['est']:.4f}, MaskB=+{ov['maskB']['est']:.4f}, Top1={ov['top1']:.3f}")

    print("\n--- 1. By sentence word count (n_words quartiles) ---")
    for k, v in res["by_n_words_quartile"].items():
        print(f"  n_words {v['n_words_min']:2d}-{v['n_words_max']:2d} (sents={v['n_sents']:2d}, |P|={v['mean_pool_size']:4.1f}): "
              f"Real={v['real']['est']:.4f} [{v['real']['ci_crossed'][0]:.3f},{v['real']['ci_crossed'][1]:.3f}]  "
              f"Near={v['near']['est']:.4f}  R-N={v['real-near']['est']:+.4f}  MaskB={v['maskB']['est']:+.4f}  Top1={v['top1']:.3f}")

    print("\n--- 2. By fixated word count (|F| quartiles) ---")
    for k, v in res["by_n_fix_quartile"].items():
        print(f"  |F| {v['n_fix_min']:2d}-{v['n_fix_max']:2d} (recs={v['n_recs']:4d}): "
              f"Real={v['real']['est']:.4f}  Near={v['near']['est']:.4f}  R-N={v['real-near']['est']:+.4f}  MaskB={v['maskB']['est']:+.4f}")

    print("\n--- 3. By total reading duration sum(TRT) quartiles ---")
    for k, v in res["by_sum_trt_quartile"].items():
        print(f"  TRT {v['sum_trt_min_ms']:5.0f}-{v['sum_trt_max_ms']:5.0f}ms (recs={v['n_recs']:4d}): "
              f"Real={v['real']['est']:.4f}  Near={v['near']['est']:.4f}  R-N={v['real-near']['est']:+.4f}  MaskB={v['maskB']['est']:+.4f}")

    print("\n--- 4. Character-length-matched subpools (within same n_words) ---")
    for k, v in res["char_length_matched_subpools"].items():
        print(f"  {k:20s} (sents={v['n_sents']:3d}, |P| {v['mean_pool_full']:4.1f}->{v['mean_pool_sub']:4.1f}): "
              f"Real={v['real']['est']:.4f} [{v['real']['ci_crossed'][0]:.3f},{v['real']['ci_crossed'][1]:.3f}]  "
              f"Near={v['near']['est']:.4f}  R-N={v['real-near']['est']:+.4f}  MaskB={v['maskB']['est']:+.4f}")

    h = res["duration_charlen_heuristic_in_same_nwords_pool"]
    print(f"\n--- 5. Pure (sum_TRT, |F|) -> char_len heuristic in same-n_words pool ---")
    print(f"  Heuristic NRA = {h['heur_nra']['est']:.4f} [{h['heur_nra']['ci_crossed'][0]:.4f}, {h['heur_nra']['ci_crossed'][1]:.4f}], Top1={h['top1']:.3f}")
    print("\nCorrelations:", json.dumps(res["correlations"], indent=2))


if __name__ == "__main__":
    main()
