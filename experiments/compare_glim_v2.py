"""Paired comparison of TRACE-v2 (V2, V2_single, V2_noSR) + AH/A/L0 vs official GLIM on common full ZuCo 1.0+2.0 test recordings."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "experiments")]
from trace_core import nra  # noqa: E402
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.baselines import center_loo  # noqa: E402
from e2t.decode import make_pools  # noqa: E402

S = ROOT / "experiments"
OUT = S / "runs" / "compare_glim_v2"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    pools = make_pools(reg)
    stratum = dict(zip(reg["sid"], reg["stratum"]))
    test_sids = np.array(sorted(reg.loc[reg["split"] == "test", "sid"]))
    ours = pd.read_pickle(S / "runs/test_v2/per_recording.pkl")
    g = pickle.load(open(S / "runs/glim/glim_test.pkl", "rb"))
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

    glim = pd.DataFrame(rows)
    common = set(glim.loc[glim.method == "GLIM", "rec"]) & set(ours.loc[ours.method == "V2", "rec"])
    df = pd.concat([ours, glim], ignore_index=True)
    df = df[df["rec"].isin(common)].reset_index(drop=True)
    df.to_pickle(OUT / "per_recording.pkl")

    sents = sorted(df["sid"].unique())
    reader = lambda r: r.split(":")[0].split("_")[0] + "_" + r.split(":")[0].split("_")[-1]
    cb = Crossed(sents, sorted(df["rec"].map(reader).unique()))
    piv = {m: d for m, d in df.groupby("method")}
    X = lambda m, c: cb.matrix(piv[m], c)
    _stat = cb.stat

    def safe_stat(terms, ss=None):
        try:
            return _stat(terms, ss)
        except IndexError:
            return None

    cb.stat = safe_stat
    by_st = {"all": None, **{st: [s for s in sents if stratum[s] == st] for st in ("SR", "WIKI")}}
    methods = [m for m in ("V2", "V2_single", "V2_noSR", "AH", "A", "L0", "GLIM", "GLIM_raw", "GLIM_nr") if m in piv]
    res = {
        "n_common_recordings": len(common),
        "n_sentences": len(sents),
        "n_glim_test_recordings": int((glim.method == "GLIM").sum()),
        "n_ours_test_recordings": int((ours.method == "V2").sum()),
    }
    for st, ss in by_st.items():
        for pk in ("", "@unseen"):
            for m in methods:
                res[f"level:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}"))], ss)
                res[f"level:near:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"near{pk}"))], ss)
                res[f"real-near:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real@near{pk}")), (-1, X(m, f"near{pk}"))], ss)
                if f"donor{pk}" in piv[m] and piv[m][f"donor{pk}"].notna().any():
                    res[f"level:donor:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"donor{pk}"))], ss)
                    res[f"real-donor:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real@donor{pk}")), (-1, X(m, f"donor{pk}"))], ss)
                sub_m = piv[m][piv[m]["sid"].isin(ss or sents)]
                res[f"top1:{m}{pk}:{st}"] = float(sub_m.groupby("sid")[f"top1{pk}"].mean().mean())
            for m in ("V2", "V2_single", "V2_noSR", "AH", "A", "L0"):
                if m not in piv:
                    continue
                res[f"{m}-GLIM{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}")), (-1, X("GLIM", f"real{pk}"))], ss)
                res[f"{m}-GLIM:real-near{pk}:{st}"] = cb.stat(
                    [(1, X(m, f"real@near{pk}")), (-1, X(m, f"near{pk}")),
                     (-1, X("GLIM", f"real@near{pk}")), (1, X("GLIM", f"near{pk}"))], ss)
                if m in ("V2", "V2_single"):
                    res[f"{m}-GLIM_raw{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}")), (-1, X("GLIM_raw", f"real{pk}"))], ss)
                    res[f"{m}-GLIM_nr{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}")), (-1, X("GLIM_nr", f"real{pk}"))], ss)

    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"Common recordings: {len(common)}, sentences: {len(sents)}")
    for k in (
        "level:V2:all", "level:V2_single:all", "level:AH:all", "level:GLIM:all", "level:GLIM_raw:all", "level:GLIM_nr:all",
        "level:near:V2:all", "level:near:V2_single:all", "level:near:GLIM:all",
        "real-near:V2:all", "real-near:V2_single:all", "real-near:AH:all", "real-near:GLIM:all",
        "real-donor:V2:all", "real-donor:GLIM:all",
        "V2-GLIM:all", "V2_single-GLIM:all", "V2-GLIM_nr:all",
        "V2-GLIM:real-near:all", "V2-GLIM:real-near:SR", "V2-GLIM:real-near:WIKI", "V2-GLIM:real-near@unseen:all",
        "level:V2@unseen:all", "level:GLIM@unseen:all", "V2-GLIM@unseen:all",
    ):
        v = res.get(k)
        if v is not None:
            print(f"  {k:30s}: {v['est']:+.4f}  crossed 95% CI [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]")
    print("  Top-1 (common):", {m: round(res[f"top1:{m}:all"], 4) for m in ("V2", "V2_single", "AH", "GLIM", "GLIM_nr")})


if __name__ == "__main__":
    main()
