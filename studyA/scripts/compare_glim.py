"""Study A part 4 (post hoc): A, L0 (and A2, A3, L1) vs official GLIM on the same Study A test recordings.

A/L0 per-recording metrics come from the one-time test run (runs/test/per_recording.pkl). GLIM scores come from
runs/glim/glim_test.pkl and are candidate-centred label-free (center_loo, V3), as in the EMBC3 paper; raw and
<NR>-prompt variants are descriptive. Conditions per method: real; temporal neighbour (full pool); donor (donor
sentence removed from the pool in both arms). Comparison set: recordings scored by both A and GLIM.
CIs: crossed sentence x reader bootstrap (4,000).

  python studyA/scripts/compare_glim.py   -> studyA/runs/compare_glim/{results.json, per_recording.pkl}
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.baselines import center_loo  # noqa: E402
from e2t.decode import make_pools  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs" / "compare_glim"


def nra(s, pool, sid, drop=None, allowed=None):
    keep = np.ones(len(pool), bool)
    if allowed is not None:
        keep &= np.isin(pool, allowed)
    if drop is not None and drop >= 0 and drop != sid:
        keep &= pool != drop
    p, s = pool[keep], np.asarray(s)[keep]
    if len(p) < 2 or sid not in p:
        return np.nan, np.nan
    t = s[int(np.flatnonzero(p == sid)[0])]
    rank = 1 + (s > t).sum() + ((s == t).sum() - 1) / 2
    return (len(p) - rank) / (len(p) - 1), float(rank == 1)


def main():
    import argparse
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default=str(S / "runs/test_hier/per_recording.pkl"))   # L0, A, AH (= TRACE)
    ap.add_argument("--glim", default=str(S / "runs/glim/glim_test.pkl"))
    ap.add_argument("--out", default=str(OUT), help="code-path checks write elsewhere")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    pools = make_pools(reg)
    stratum = dict(zip(reg["sid"], reg["stratum"]))
    test_sids = np.array(sorted(reg.loc[reg["split"] == "test", "sid"]))
    ours = pd.read_pickle(args.ours)
    g = pickle.load(open(args.glim, "rb"))
    recs = g["test_recs"][["rec", "sid"]]
    sid_of = dict(zip(g["test_recs"]["rec"], g["test_recs"]["sid"]))

    rows = []
    for name, (creal, cnear, cdonor, centre) in {
            "GLIM": ("real", "near", "donor", True), "GLIM_raw": ("real", "near", "donor", False),
            "GLIM_nr": ("real_nr", "near_nr", None, True)}.items():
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
    common = set(glim.loc[glim.method == "GLIM", "rec"]) & set(ours.loc[ours.method == "AH", "rec"])
    df = pd.concat([ours, glim], ignore_index=True)
    df = df[df["rec"].isin(common)].reset_index(drop=True)
    df.to_pickle(OUT / "per_recording.pkl")

    sents = sorted(df["sid"].unique())
    reader = lambda r: r.split(":")[0].split("_")[0] + "_" + r.split(":")[0].split("_")[-1]
    cb = Crossed(sents, sorted(df["rec"].map(reader).unique()))
    piv = {m: d for m, d in df.groupby("method")}
    X = lambda m, c: cb.matrix(piv[m], c)
    _stat = cb.stat

    def safe_stat(terms, ss=None):                  # empty subsets (e.g. a stratum without data) -> None
        try:
            return _stat(terms, ss)
        except IndexError:
            return None
    cb.stat = safe_stat
    by_st = {"all": None, **{st: [s for s in sents if stratum[s] == st] for st in ("SR", "WIKI")}}
    methods = [m for m in ("AH", "A", "A2", "A3", "L0", "L1", "GLIM", "GLIM_raw", "GLIM_nr") if m in piv]
    res = {"n_common_recordings": len(common), "n_sentences": len(sents),
           "n_glim_test_recordings": int((glim.method == "GLIM").sum()),
           "n_ours_test_recordings": int((ours.method == "AH").sum())}
    for st, ss in by_st.items():
        for pk in ("", "@unseen"):
            for m in methods:
                res[f"level:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}"))], ss)
                res[f"level:near:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"near{pk}"))], ss)
                res[f"real-near:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real@near{pk}")), (-1, X(m, f"near{pk}"))], ss)
                if f"donor{pk}" in piv[m] and piv[m][f"donor{pk}"].notna().any():
                    res[f"level:donor:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"donor{pk}"))], ss)
                    res[f"real-donor:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real@donor{pk}")),
                                                             (-1, X(m, f"donor{pk}"))], ss)
                sub_m = piv[m][piv[m]["sid"].isin(ss or sents)]
                res[f"top1:{m}{pk}:{st}"] = float(sub_m.groupby("sid")[f"top1{pk}"].mean().mean())
            for m in ("AH", "A", "L0", "A3", "A2"):
                if m not in piv:
                    continue
                res[f"{m}-GLIM{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}")), (-1, X("GLIM", f"real{pk}"))], ss)
                res[f"{m}-GLIM:real-near{pk}:{st}"] = cb.stat(
                    [(1, X(m, f"real@near{pk}")), (-1, X(m, f"near{pk}")),
                     (-1, X("GLIM", f"real@near{pk}")), (1, X("GLIM", f"near{pk}"))], ss)
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: res[k] for k in list(res)[:4]}))
    for k in ("level:AH:all", "level:A:all", "level:L0:all", "level:GLIM:all", "level:GLIM_raw:all", "level:GLIM_nr:all",
              "level:near:AH:all", "level:near:GLIM:all", "real-near:AH:all", "real-near:GLIM:all",
              "real-donor:AH:all", "real-donor:GLIM:all", "AH-GLIM:all", "A-GLIM:all", "L0-GLIM:all",
              "AH-GLIM:real-near:all", "AH-GLIM:real-near:SR", "AH-GLIM:real-near:WIKI", "AH-GLIM:real-near@unseen:all",
              "level:GLIM@unseen:all", "level:near:GLIM@unseen:all", "real-near:GLIM@unseen:all"):
        v = res[k]
        if v is None:
            continue
        print(f"{k:28s} {v['est']:+.4f} crossed [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]")


if __name__ == "__main__":
    main()
