"""Study A locked-test evaluation. Runs ONCE, only with the SHA-256 of studyA/FINAL_CONFIG.json (finalize.py).

Trains L0, L1 and the selected deep configuration A on all development sentences with the development code
(deep_encoder.py, unchanged; its scorer is intercepted to obtain the evidence and candidate vectors), then
scores every test recording under: real EEG; temporal-neighbour EEG; same-subject same-length donor EEG;
fixation-mask matched controls ((a) intersection mask, (b) target mask); position shuffle (20x); and pools
restricted to test sentences. FRP and band are fused with the development weights in FINAL_CONFIG.json.
Endpoints E1-E3 (PROTOCOL.md part 2) use the crossed sentence x reader bootstrap (4,000 replicates).

  python studyA/scripts/test_eval.py --final-sha <sha256 of studyA/FINAL_CONFIG.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT), str(ROOT / "scripts")]
import deep_encoder as de  # noqa: E402
from crossed_bootstrap import Crossed  # noqa: E402
from e2t.decode import _seed  # noqa: E402
from e2t.features import TextFeaturizer, text_feature_table  # noqa: E402
from e2t.models import ForwardEEG  # noqa: E402

S = ROOT / "studyA"
OUT = S / "runs/test"
SIGNALS = ("frp", "band")
N_PERM = 20
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def nra(s, pool, sid, drop=None, allowed=None):
    keep = np.ones(len(pool), bool)
    if allowed is not None:
        keep &= np.isin(pool, allowed)
    if drop is not None and drop != sid:
        keep &= pool != drop
    p, s = pool[keep], np.asarray(s)[keep]
    if len(p) < 2:
        return np.nan, np.nan
    t = s[int(np.flatnonzero(p == sid)[0])]
    rank = 1 + (s > t).sum() + ((s == t).sum() - 1) / 2
    return (len(p) - rank) / (len(p) - 1), float(rank == 1)


def wsc(TC, pos, A):
    if len(pos) == 0:
        return np.zeros(TC.shape[0])
    return np.einsum("kmd,md->k", TC[:, pos], A - A.mean(0))


def linear(F, t, hid, families):
    feat = TextFeaturizer(t, hid[12], sorted(F.train_sids), n_pcs=16, families=families, quadratic=True)
    T = feat.rows(F.sid, F.pos)
    m = ForwardEEG(1.0, de.N_PCS, use_nuisance=False).fit(F.Z[F.tr], T[F.tr], None)
    E = np.zeros((len(F.wo), T.shape[1]))
    E[~F.tr] = m.evidence(F.Z[~F.tr], None)
    return E, feat.sentence, {"r2": float(m.r2_text)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-sha")
    ap.add_argument("--dry-run-dev", metavar="CONFIG_A",
                    help="pipeline check without test data: train on dev folds 0-3, evaluate fold 4, unit weights")
    ap.add_argument("--dry-a2", metavar="CONFIG_A2", help="second deep configuration for the dry run")
    ap.add_argument("--dry-a3", metavar="CONFIG_A3", help="third deep configuration for the dry run")
    args = ap.parse_args()
    global OUT
    if args.dry_run_dev:
        OUT = S / "runs/test_dryrun_dev"
        OUT.mkdir(parents=True, exist_ok=True)
        unit = {"frp_c": 1.0, "band_c": 1.0}
        fc = {"selected_A": args.dry_run_dev, "selected_A2": args.dry_a2, "selected_A3": args.dry_a3,
              "fusion_weights": {"L0": unit, "L1": unit, "A": unit, "A2": unit, "A3": unit}}
    else:
        fc_path = S / "FINAL_CONFIG.json"
        if sha(fc_path) != args.final_sha:
            raise SystemExit("FINAL_CONFIG.json hash mismatch")
        fc = json.loads(fc_path.read_text())
        bad = [p for p, h in fc["sha256"].items() if sha(S / p) != h]
        if bad:
            raise SystemExit(f"files changed since finalisation: {bad}")
        OUT.mkdir(parents=True, exist_ok=False)                # the test set is evaluated once
    cfg_A, cfg_A2, cfg_A3 = fc["selected_A"], fc.get("selected_A2"), fc.get("selected_A3")
    t0 = time.time()

    words = pd.read_pickle(S / "data/prepared/words.pkl")      # development AND locked-test words
    if args.dry_run_dev:
        words = words[words["split"] == "dev"].reset_index(drop=True)
    arrays = {k: np.load(S / f"data/prepared/{k}.npy", mmap_mode="r") for k in ("frp", "band_trt", "band_ffd")}
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    t, hid12, _ = text_feature_table(S / "data/textfeat/qwen25_7b.npz", reg)
    with np.load(S / "data/textfeat/qwen25_7b.npz") as d:
        hid = {12: hid12, 20: d["hidden_L20"].astype(np.float32)}
    stratum = dict(zip(reg["sid"], reg["stratum"]))
    n_words = dict(zip(reg["sid"], reg["n_words"]))
    reg2 = reg.copy()                                          # evaluation sentences become "fold 99"
    if args.dry_run_dev:
        reg2.loc[(reg2["split"] == "dev") & (reg2["fold"] == 4), "fold"] = 99
    else:
        reg2.loc[reg2["split"] == "test", "fold"] = 99
        reg2["split"] = "dev"
    test_sids = np.array(sorted(reg2.loc[(reg2["split"] == "dev") & (reg2["fold"] == 99), "sid"]))

    de.score_fold = lambda F, E, cf: (E, cf)                   # intercept: keep evidence + candidate vectors
    raw, info = {}, {}
    for sig in SIGNALS:
        F = de.Fold(99, sig, words, arrays, reg2, t)
        assert F.eval_sids == set(test_sids.tolist()) and not (F.train_sids & F.eval_sids)
        meta = F.meta.copy()
        meta["stratum"] = meta["sid"].map(stratum)
        meta["n_words"] = meta["sid"].map(n_words)
        by_group = {k: g.index.to_numpy() for k, g in meta.groupby(["subject", "stratum", "n_words"])}
        print(f"[{sig}] {len(F.wo)} EEG words; {len(meta)} test recordings; {time.time() - t0:.0f}s", flush=True)
        models = {}
        E, cf, inf = linear(F, t, hid, ("surface",))
        models["L0"] = (E, cf)
        info[f"L0:{sig}"] = inf
        E, cf, inf = linear(F, t, hid, ("surface", "semantic"))
        models["L1"] = (E, cf)
        info[f"L1:{sig}"] = inf
        (E, cf), inf = de.run_A(F, t, hid, cfg_A)
        models["A"] = (E, cf)
        info[f"A:{sig}"] = inf
        if cfg_A2:                                             # descriptive: best config of the other encoder
            (E, cf), inf = de.run_A(F, t, hid, cfg_A2)
            models["A2"] = (E, cf)
            info[f"A2:{sig}"] = inf
        if cfg_A3:                                             # descriptive: configuration of the simplicity rule
            (E, cf), inf = de.run_A(F, t, hid, cfg_A3)
            models["A3"] = (E, cf)
            info[f"A3:{sig}"] = inf
        print(f"[{sig}] models fitted: {json.dumps({k: v for k, v in info.items() if k.endswith(sig)}, default=str)[:400]}",
              flush=True)

        def obs(E, rec):
            ix = F.ev_rows.get(rec, np.array([], np.int64))
            return F.pos[ix], E[ix]

        for m, (E, cf) in models.items():
            cache = {}
            for rec, mt in meta.iterrows():
                q = int(mt["sid"])
                pool = F.pools[q]
                TC = np.stack([cache.setdefault(int(c), cf(int(c))) for c in pool])
                n_t = TC.shape[1]
                pt, At = obs(E, rec)
                d = raw.setdefault(m, {}).setdefault(rec, {"sid": q, "pool": pool, "subject": mt["subject"]})
                d.setdefault("real", {})[sig] = wsc(TC, pt, At)
                rng = np.random.default_rng(_seed(rec + sig))
                d.setdefault("perm", {})[sig] = [wsc(TC, pt, At[rng.permutation(len(At))]) for _ in range(N_PERM)]
                ctrl = {}
                nb = F.near.get(rec)
                if nb is not None:
                    ctrl["near"] = nb
                cands = [r for r in by_group[(mt["subject"], mt["stratum"], mt["n_words"])]
                         if meta.loc[r, "sid"] != q]
                if cands:
                    ctrl["donor"] = cands[np.random.default_rng(_seed(rec)).integers(len(cands))]
                for src, crec in ctrl.items():
                    pc, Ac = obs(E, crec)
                    keep = pc < n_t
                    pc, Ac = pc[keep], Ac[keep]
                    d[f"{src}_sid"] = int(meta.loc[crec, "sid"])
                    d.setdefault(src, {})[sig] = wsc(TC, pc, Ac)
                    both = np.intersect1d(pt, pc)
                    it = np.array([np.flatnonzero(pt == b)[0] for b in both], int)
                    ic = np.array([np.flatnonzero(pc == b)[0] for b in both], int)
                    d.setdefault(f"{src}:real_a", {})[sig] = wsc(TC, both, At[it])
                    d.setdefault(f"{src}:ctrl_a", {})[sig] = wsc(TC, both, Ac[ic])
                    if len(pc) and len(pt):
                        j = np.abs(pt[:, None] - pc[None, :]).argmin(1)
                        d.setdefault(f"{src}:ctrl_b", {})[sig] = wsc(TC, pt, Ac[j])
                    else:
                        d.setdefault(f"{src}:ctrl_b", {})[sig] = np.zeros(len(pool))
        del F, models

    # ------------------------------------------------ fuse with the development weights, per-recording rows
    rows = []
    for m, recs in raw.items():
        w = fc["fusion_weights"][m]
        fz = lambda v: w["frp_c"] * v["frp"] + w["band_c"] * v["band"]
        for rec, d in recs.items():
            q, pool = d["sid"], d["pool"]
            if len(pool) < 2:
                continue
            real = fz(d["real"])
            r = {"method": m, "rec": rec, "sid": q, "subject": d["subject"], "stratum": stratum[q]}
            for pk, allowed in (("", None), ("@unseen", test_sids)):
                r[f"real{pk}"], r[f"top1{pk}"] = nra(real, pool, q, allowed=allowed)
                perms = [fz({"frp": d["perm"]["frp"][i], "band": d["perm"]["band"][i]}) for i in range(N_PERM)]
                v = [nra(p, pool, q, allowed=allowed)[0] for p in perms]
                r[f"perm{pk}"] = np.nan if np.all(np.isnan(v)) else float(np.nanmean(v))
                for src in ("near", "donor"):
                    if src not in d:
                        continue
                    drop = d[f"{src}_sid"] if src == "donor" else None    # donor: exclude its sentence in both arms
                    r[f"{src}{pk}"] = nra(fz(d[src]), pool, q, drop=drop, allowed=allowed)[0]
                    r[f"real@{src}{pk}"] = nra(real, pool, q, drop=drop, allowed=allowed)[0]
                    cs = d[f"{src}_sid"]
                    r[f"{src}:real_drop{pk}"] = nra(real, pool, q, drop=cs, allowed=allowed)[0]
                    for nm in ("real_a", "ctrl_a", "ctrl_b"):
                        r[f"{src}:{nm}{pk}"] = nra(fz(d[f"{src}:{nm}"]), pool, q, drop=cs, allowed=allowed)[0]
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_pickle(OUT / "per_recording.pkl")
    with (OUT / "raw_scores.pkl").open("wb") as fh:
        pickle.dump(raw, fh)

    # ------------------------------------------------ endpoints (crossed sentence x reader bootstrap)
    piv = {m: g.set_index("rec") for m, g in df.groupby("method")}
    METHODS = [m for m in ("A", "L0", "L1", "A2", "A3") if m in piv]
    sents = sorted(df["sid"].unique())
    cb = Crossed(sents, sorted(df["rec"].map(lambda r: r.split(":")[0].split("_")[0] + "_" +
                                              r.split(":")[0].split("_")[-1]).unique()))
    X = lambda m, c: cb.matrix(piv[m].reset_index(), c)
    by_st = {st: [s for s in sents if stratum[s] == st] for st in ("SR", "WIKI")}
    res = {"final_config_sha256": args.final_sha, "dry_run_dev": bool(args.dry_run_dev), "selected_A": cfg_A,
           "selected_A2": cfg_A2, "selected_A3": cfg_A3, "info": info,
           "n_recordings": int(df[df.method == "A"].shape[0]), "n_sentences": len(sents),
           "minutes": (time.time() - t0) / 60}
    for st, ss in (("all", None), ("SR", by_st["SR"]), ("WIKI", by_st["WIKI"])):
        for pk in ("", "@unseen"):
            res[f"E1:A-L0{pk}:{st}"] = cb.stat([(1, X("A", f"real{pk}")), (-1, X("L0", f"real{pk}"))], ss)
            res[f"E2:A{pk}:{st}"] = cb.stat([(1, X("A", f"real{pk}"))], ss)
            for m in METHODS:
                res[f"level:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}"))], ss)
                res[f"real-near:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real@near{pk}")), (-1, X(m, f"near{pk}"))], ss)
                res[f"real-donor:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real@donor{pk}")), (-1, X(m, f"donor{pk}"))], ss)
                res[f"real-perm:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"real{pk}")), (-1, X(m, f"perm{pk}"))], ss)
                res[f"level:perm:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"perm{pk}"))], ss)
                for src in ("near", "donor"):
                    res[f"mask_a:{src}:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"{src}:real_a{pk}")),
                                                               (-1, X(m, f"{src}:ctrl_a{pk}"))], ss)
                    res[f"mask_b:{src}:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"{src}:real_drop{pk}")),
                                                               (-1, X(m, f"{src}:ctrl_b{pk}"))], ss)
                    res[f"level:{src}:ctrl_b:{m}{pk}:{st}"] = cb.stat([(1, X(m, f"{src}:ctrl_b{pk}"))], ss)
            res[f"E3:A{pk}:{st}"] = res[f"real-near:A{pk}:{st}"]
            res[f"E3:paired_A-L0{pk}:{st}"] = cb.stat([(1, X("A", f"real@near{pk}")), (-1, X("A", f"near{pk}")),
                                                     (-1, X("L0", f"real@near{pk}")), (1, X("L0", f"near{pk}"))], ss)
            res[f"L1-L0{pk}:{st}"] = cb.stat([(1, X("L1", f"real{pk}")), (-1, X("L0", f"real{pk}"))], ss)
            res[f"A-L1{pk}:{st}"] = cb.stat([(1, X("A", f"real{pk}")), (-1, X("L1", f"real{pk}"))], ss)
            if "A2" in METHODS:
                res[f"A2-L0{pk}:{st}"] = cb.stat([(1, X("A2", f"real{pk}")), (-1, X("L0", f"real{pk}"))], ss)
                res[f"A-A2{pk}:{st}"] = cb.stat([(1, X("A", f"real{pk}")), (-1, X("A2", f"real{pk}"))], ss)
            if "A3" in METHODS:
                res[f"A3-L0{pk}:{st}"] = cb.stat([(1, X("A3", f"real{pk}")), (-1, X("L0", f"real{pk}"))], ss)
                res[f"A-A3{pk}:{st}"] = cb.stat([(1, X("A", f"real{pk}")), (-1, X("A3", f"real{pk}"))], ss)
        for m in METHODS:
            res[f"top1:{m}:{st}"] = float(df[(df.method == m) & ((st == "all") | (df.stratum == st))]["top1"].mean())

    # multi-reader accumulation of the fused real score (sentence bootstrap over per-sentence means)
    rng = np.random.default_rng(0)
    for m in METHODS:
        w = fc["fusion_weights"][m]
        by_sid = {}
        for rec, d in raw[m].items():
            if len(d["pool"]) > 1:
                by_sid.setdefault(d["sid"], []).append(w["frp_c"] * d["real"]["frp"] + w["band_c"] * d["real"]["band"])
        for k in (1, 2, 4, 8):
            per_s = []
            for q, sc in by_sid.items():
                if k > len(sc):
                    continue
                pool = raw[m][next(r for r, d in raw[m].items() if d["sid"] == q)]["pool"]
                draws = [nra(sum(sc[i] for i in rng.choice(len(sc), k, replace=False)), pool, q)[0]
                         for _ in range(20 if k < len(sc) else 1)]
                per_s.append(np.mean(draws))
            v = np.array(per_s)
            b = v[np.random.default_rng(0).integers(0, len(v), (4000, len(v)))].mean(1)
            res[f"accum:{m}:k{k}"] = {"nra": float(v.mean()), "ci_sentence": np.quantile(b, [.025, .975]).tolist(),
                                     "n_sent": int(len(v))}
    (OUT / "results.json").write_text(json.dumps(res, indent=1, default=float))
    for k, v in res.items():
        if isinstance(v, dict) and "est" in v and (k.startswith("E") or k.startswith("level:") and ":perm" not in k):
            print(f"{k:34s} {v['est']:+.4f} crossed [{v['ci_crossed'][0]:+.4f}, {v['ci_crossed'][1]:+.4f}]")


if __name__ == "__main__":
    main()
