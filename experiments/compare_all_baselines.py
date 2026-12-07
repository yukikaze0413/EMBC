"""Three-way paired comparison of TRACE vs. official GLIM vs. official Wang & Ji (AAAI 2022) EEG-To-Text
(BrainTranslator) on the complete ZuCo 1.0+2.0 locked test set (4,000 crossed sentence x reader bootstrap).

Reports TWO exact common-recording alignments:
  1. Pairwise TRACE vs. EEG-To-Text (all common test recordings between TRACE and E2T, ~4,796 recs)
  2. Strict 3-way intersection TRACE vs. GLIM vs. EEG-To-Text (exact common recordings across all three, ~4,100+ recs)

Includes: Real, Near, Donor, Noise (inference & retrain), Real - Near, paired TRACE - E2T and TRACE - GLIM
contrasts, @unseen pools, SR / WIKI strata, and Top-1 accuracy.

Usage:
  python experiments/compare_all_baselines.py -> experiments/runs/compare_all_baselines/results.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "experiments"
sys.path[:0] = [str(S), str(ROOT / "scripts"), str(ROOT)]
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.baselines import center_loo  # noqa: E402
from e2t.decode import make_pools  # noqa: E402
from trace_core import nra  # noqa: E402

OUT = S / "runs" / "compare_all_baselines"


def reader_of(rec: str) -> str:
    p = rec.split(":")[0]
    return p.split("_")[0] + "_" + p.split("_")[-1]


def build_e2t_df(e2t_pkl: dict, pools: dict, stratum: dict, test_sids: np.ndarray) -> pd.DataFrame:
    real_list = e2t_pkl["real"]
    recs_df = pd.DataFrame([{"rec": r["rec"], "sid": int(r["sid"])} for r in real_list])
    sid_of = dict(zip(recs_df["rec"], recs_df["sid"]))
    donor_sid = {r["rec"]: int(r["donor_sid"]) for r in real_list if r.get("donor_sid", -1) >= 0}

    score_maps = {}
    for cond in ("real", "near", "donor", "noise_infer", "noise"):
        if cond in e2t_pkl and e2t_pkl[cond]:
            score_maps[cond] = {r["rec"]: r["score"] for r in e2t_pkl[cond]}

    rows = []
    for mname, centre in (("E2T", True), ("E2T_raw", False)):
        cen = (lambda d: center_loo(d, recs_df, pools)) if centre else (lambda d: d)
        real_c = cen(score_maps["real"])
        near_c = cen(score_maps["near"]) if "near" in score_maps else {}
        donor_c = cen(score_maps["donor"]) if "donor" in score_maps else {}
        ninf_c = cen(score_maps["noise_infer"]) if "noise_infer" in score_maps else {}
        nret_c = cen(score_maps["noise"]) if "noise" in score_maps else {}

        for rec, s in real_c.items():
            q = int(sid_of[rec])
            pool = pools[q]
            if len(pool) < 2:
                continue
            r = {"method": mname, "rec": rec, "sid": q, "stratum": stratum[q]}
            for pk, allowed in (("", None), ("@unseen", test_sids)):
                r[f"real{pk}"], r[f"top1{pk}"] = nra(s, pool, q, allowed=allowed)
                if rec in near_c:
                    r[f"near{pk}"] = nra(near_c[rec], pool, q, allowed=allowed)[0]
                    r[f"real@near{pk}"] = r[f"real{pk}"]
                if rec in donor_c and rec in donor_sid:
                    ds = donor_sid[rec]
                    r[f"donor{pk}"] = nra(donor_c[rec], pool, q, drop=ds, allowed=allowed)[0]
                    r[f"real@donor{pk}"] = nra(s, pool, q, drop=ds, allowed=allowed)[0]
                if rec in ninf_c:
                    r[f"noise_infer{pk}"] = nra(ninf_c[rec], pool, q, allowed=allowed)[0]
                if rec in nret_c:
                    r[f"noise_retrain{pk}"] = nra(nret_c[rec], pool, q, allowed=allowed)[0]
            rows.append(r)
    return pd.DataFrame(rows)


def build_glim_df(g: dict, pools: dict, stratum: dict, test_sids: np.ndarray) -> pd.DataFrame:
    recs = g["test_recs"][["rec", "sid"]]
    sid_of = dict(zip(g["test_recs"]["rec"], g["test_recs"]["sid"]))
    rows = []
    for name, (creal, cnear, cdonor, centre) in {
        "GLIM": ("real", "near", "donor", True),
        "GLIM_raw": ("real", "near", "donor", False),
        "GLIM_nr": ("real_nr", "near_nr", None, True),
    }.items():
        cen = (lambda d: center_loo(d, recs, pools)) if centre else (lambda d: d)
        real, near = cen(g[creal]), cen(g[cnear])
        donor = cen(g[cdonor]) if cdonor else {}
        for rec, s in real.items():
            q = int(sid_of[rec])
            pool = pools[q]
            if len(pool) < 2:
                continue
            r = {"method": name, "rec": rec, "sid": q, "stratum": stratum[q]}
            for pk, allowed in (("", None), ("@unseen", test_sids)):
                r[f"real{pk}"], r[f"top1{pk}"] = nra(s, pool, q, allowed=allowed)
                if rec in near:
                    r[f"near{pk}"] = nra(near[rec], pool, q, allowed=allowed)[0]
                    r[f"real@near{pk}"] = r[f"real{pk}"]
                if rec in donor:
                    ds = g["donor_sid"][rec]
                    r[f"donor{pk}"] = nra(donor[rec], pool, q, drop=ds, allowed=allowed)[0]
                    r[f"real@donor{pk}"] = nra(s, pool, q, drop=ds, allowed=allowed)[0]
            rows.append(r)
    return pd.DataFrame(rows)


def eval_common(df: pd.DataFrame, methods: list[str], stratum: dict, pairs: list[tuple[str, str]]) -> dict:
    sents = sorted(df["sid"].unique())
    readers = sorted(df["rec"].map(reader_of).unique())
    cb = Crossed(sents, readers)
    piv = {m: g.reset_index(drop=True) for m, g in df.groupby("method")}
    X = lambda m, c: cb.matrix(piv[m], c)

    def safe(terms, ss=None):
        try:
            return cb.stat(terms, ss)
        except Exception:
            return None

    by_st = {"all": None, **{st: [s for s in sents if stratum[s] == st] for st in ("SR", "WIKI")}}
    res = {
        "n_recordings": int(len(piv[methods[0]])),
        "n_sentences": len(sents),
        "n_readers": len(readers),
    }
    for st, ss in by_st.items():
        for pk in ("", "@unseen"):
            for m in methods:
                if m not in piv:
                    continue
                res[f"level:{m}{pk}:{st}"] = safe([(1, X(m, f"real{pk}"))], ss)
                res[f"level:near:{m}{pk}:{st}"] = safe([(1, X(m, f"near{pk}"))], ss)
                res[f"real-near:{m}{pk}:{st}"] = safe([(1, X(m, f"real@near{pk}")), (-1, X(m, f"near{pk}"))], ss)
                for extra in ("donor", "noise_infer", "noise_retrain"):
                    col = f"{extra}{pk}"
                    if col in piv[m].columns and piv[m][col].notna().any():
                        res[f"level:{extra}:{m}{pk}:{st}"] = safe([(1, X(m, col))], ss)
                if f"donor{pk}" in piv[m].columns and piv[m][f"donor{pk}"].notna().any():
                    res[f"real-donor:{m}{pk}:{st}"] = safe([(1, X(m, f"real@donor{pk}")), (-1, X(m, f"donor{pk}"))], ss)
                sub_m = piv[m][piv[m]["sid"].isin(ss or sents)]
                res[f"top1:{m}{pk}:{st}"] = float(sub_m.groupby("sid")[f"top1{pk}"].mean().mean())
            for a, b in pairs:
                if a not in piv or b not in piv:
                    continue
                res[f"{a}-{b}{pk}:{st}"] = safe([(1, X(a, f"real{pk}")), (-1, X(b, f"real{pk}"))], ss)
                res[f"{a}-{b}:real-near{pk}:{st}"] = safe(
                    [
                        (1, X(a, f"real@near{pk}")),
                        (-1, X(a, f"near{pk}")),
                        (-1, X(b, f"real@near{pk}")),
                        (1, X(b, f"near{pk}")),
                    ],
                    ss,
                )
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    pools = make_pools(reg)
    stratum = dict(zip(reg["sid"], reg["stratum"]))
    test_sids = np.array(sorted(reg.loc[reg["split"] == "test", "sid"]))

    ours = pd.read_pickle(S / "runs/test_v2/per_recording.pkl")
    glim_raw = pickle.load(open(S / "runs/glim/glim_test.pkl", "rb"))
    e2t_raw = pickle.load(open(S / "runs/e2t/e2t_test.pkl", "rb"))

    df_glim = build_glim_df(glim_raw, pools, stratum, test_sids)
    df_e2t = build_e2t_df(e2t_raw, pools, stratum, test_sids)

    recs_v2 = set(ours.loc[ours.method == "V2", "rec"])
    recs_glim = set(df_glim.loc[df_glim.method == "GLIM", "rec"])
    recs_e2t = set(df_e2t.loc[df_e2t.method == "E2T", "rec"])

    common_2way = recs_v2 & recs_e2t
    common_3way = recs_v2 & recs_glim & recs_e2t

    df_2way = pd.concat([ours, df_e2t], ignore_index=True)
    df_2way = df_2way[df_2way["rec"].isin(common_2way)].reset_index(drop=True)

    df_3way = pd.concat([ours, df_glim, df_e2t], ignore_index=True)
    df_3way = df_3way[df_3way["rec"].isin(common_3way)].reset_index(drop=True)

    res = {
        "counts": {
            "trace_recs": len(recs_v2),
            "glim_recs": len(recs_glim),
            "e2t_recs": len(recs_e2t),
            "common_trace_e2t": len(common_2way),
            "common_3way": len(common_3way),
        },
        "pairwise_trace_e2t": eval_common(
            df_2way,
            ["V2", "V2_single", "V2_noSR", "E2T", "E2T_raw"],
            stratum,
            [("V2", "E2T"), ("V2_single", "E2T"), ("V2", "E2T_raw")],
        ),
        "three_way_common": eval_common(
            df_3way,
            ["V2", "V2_single", "V2_noSR", "GLIM", "GLIM_raw", "GLIM_nr", "E2T", "E2T_raw"],
            stratum,
            [("V2", "GLIM"), ("V2", "E2T"), ("V2_single", "GLIM"), ("V2_single", "E2T"), ("GLIM", "E2T")],
        ),
    }
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))

    print("\n================ PAIRWISE TRACE vs. OFFICIAL EEG-TO-TEXT ================")
    p2 = res["pairwise_trace_e2t"]
    print(f"Common recs: {p2['n_recordings']}, sents: {p2['n_sentences']}, readers: {p2['n_readers']}")
    for k in (
        "level:V2:all", "level:near:V2:all", "real-near:V2:all",
        "level:E2T:all", "level:near:E2T:all", "real-near:E2T:all",
        "level:donor:E2T:all", "level:noise_infer:E2T:all", "level:noise_retrain:E2T:all",
        "level:E2T_raw:all", "V2-E2T:all", "V2-E2T:real-near:all",
        "level:E2T@unseen:all", "real-near:E2T@unseen:all",
    ):
        v = p2.get(k)
        if v:
            print(f"  {k:28s}: {v['est']:+.4f}  95% CI [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]")

    print("\n================ 3-WAY COMMON: TRACE vs. GLIM vs. EEG-TO-TEXT ================")
    p3 = res["three_way_common"]
    print(f"Common recs: {p3['n_recordings']}, sents: {p3['n_sentences']}, readers: {p3['n_readers']}")
    for m in ("V2", "V2_single", "GLIM", "E2T", "E2T_raw"):
        lv = p3[f"level:{m}:all"]
        nr = p3[f"level:near:{m}:all"]
        rn = p3[f"real-near:{m}:all"]
        t1 = p3[f"top1:{m}:all"]
        print(
            f"  {m:10s}: Real={lv['est']:.4f} [{lv['ci_crossed'][0]:.4f},{lv['ci_crossed'][1]:.4f}]  "
            f"Near={nr['est']:.4f}  R-N={rn['est']:+.4f} [{rn['ci_crossed'][0]:+.4f},{rn['ci_crossed'][1]:+.4f}]  "
            f"Top1={100*t1:.1f}%"
        )
    for k in ("V2-GLIM:real-near:all", "V2-E2T:real-near:all", "GLIM-E2T:real-near:all"):
        v = p3[k]
        print(f"  {k:28s}: {v['est']:+.4f}  95% CI [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]")


if __name__ == "__main__":
    main()
