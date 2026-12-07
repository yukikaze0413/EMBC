"""full ZuCo 1.0+2.0 (PROTOCOL.md part 4): GLIM inputs for the full ZuCo 1.0+2.0 recordings and split.

Same EEG processing as scripts/glim_build_data.py (GLIM's official sentence-level preprocessing; its `process`
function is reused unchanged). Differences, all required by full ZuCo 1.0+2.0: TSR files are allowed (full ZuCo 1.0+2.0 only),
paths point to experiments/, and TSR recordings get GLIM's own task key 'task3' (prompt <TSR>), SR 'task1', NR 'task2'.
Recordings whose text is not in GLIM's label table keep their EEG (they can be scored) but are flagged
label_matched=False and are not used for training.

  python experiments/glim_build_data_zuco.py   -> experiments/data/glim/{eeg.npy, meta.pkl, summary.json}
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import glim_build_data as bd  # noqa: E402

bd.check_allowed = lambda path: None          # full ZuCo 1.0+2.0 uses TSR (user decision, PROTOCOL.md part 1)
S = ROOT / "experiments"
OUT = S / "data" / "glim"
TASK_KEY = {"task1-SR": "task1", "task2-NR": "task2", "task3-TSR": "task3"}


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    words = pd.read_pickle(S / "data/prepared/words.pkl")
    recs = words.groupby("rec").agg(file=("file", "first"), sent_idx=("sent_idx", "first"),
                                    subject=("subject", "first"), sid=("sid", "first"), split=("split", "first"),
                                    fold=("fold", "first"), dataset=("dataset", "first"), task=("task", "first"),
                                    stratum=("stratum", "first"), n_words=("n_words", "first")).reset_index()
    raw_text = {}
    for f in recs["file"].unique():
        with np.load(S / f"data/words/{f}.npz") as d:
            for i, t in enumerate(d["sent_text"]):
                raw_text[(f, i)] = str(t)
    recs["raw text"] = [raw_text[(f, i)] for f, i in zip(recs["file"], recs["sent_idx"])]
    jobs = [(f, sorted(g["sent_idx"].tolist())) for f, g in recs.groupby("file")]
    results, drops = {}, {}
    with Pool(8) as pool:
        for file, out, reasons in pool.imap_unordered(bd.process, jobs):
            results[file] = out
            drops.update({(file, k): v for k, v in reasons.items()})
            print(file, len(out), "kept,", len(reasons), "dropped", flush=True)
    recs["kept"] = [i in results[f] for f, i in zip(recs["file"], recs["sent_idx"])]
    recs["drop_reason"] = [drops.get((f, i), "") for f, i in zip(recs["file"], recs["sent_idx"])]
    meta = recs[recs["kept"]].reset_index(drop=True)
    eeg = np.lib.format.open_memmap(OUT / "eeg.npy", mode="w+", dtype=np.float32, shape=(len(meta), bd.MAXLEN, 104))
    lens = np.zeros(len(meta), np.int32)
    for j, (f, i) in enumerate(zip(meta["file"], meta["sent_idx"])):
        x, n = results[f][i]
        eeg[j, :n] = x
        lens[j] = n
    eeg.flush()
    meta["eeg_index"] = np.arange(len(meta))
    meta["eeg_len"] = lens
    meta["glim_dataset"] = np.where(meta["dataset"] == "zuco1.0", "ZuCo1", "ZuCo2")
    meta["glim_task"] = meta["task"].map(TASK_KEY)
    assert meta["glim_task"].notna().all()
    meta["glim_subject"] = meta["subject"].str.split(":").str[1]
    labels = pd.read_pickle(ROOT / "external/GLIM/data/tmp/zuco_label_8variants.df")
    targets = ["lexical simplification (v0)", "lexical simplification (v1)", "semantic clarity (v0)",
               "semantic clarity (v1)", "syntax simplification (v0)", "syntax simplification (v1)",
               "naive rewritten", "naive simplified"]
    rows = []
    for d, t, txt in zip(meta["glim_dataset"], meta["glim_task"], meta["raw text"]):
        sub = labels[(labels["dataset"] == d) & (labels["task"] == t)]
        hit = sub[sub["input text"] == bd.revise_typo(txt)]
        if hit.empty:
            hit = sub[sub["input text"].str.split().str.join(" ") == " ".join(bd.revise_typo(txt).split())]
        rows.append(None if hit.empty else hit.iloc[0])
    meta["label_matched"] = [r is not None for r in rows]
    for col in ["input text", "sentiment label", "relation label"] + targets:
        meta[col] = [r[col] if r is not None else None for r in rows]
    meta.to_pickle(OUT / "meta.pkl")
    summary = {"recordings_considered": len(recs), "kept": len(meta),
               "dropped_by_reason": recs.loc[~recs["kept"], "drop_reason"].value_counts().to_dict(),
               "kept_by_split": meta.groupby("split").size().to_dict(),
               "kept_by_task": meta.groupby("task").size().to_dict(),
               "label_unmatched_by_split_task": meta[~meta["label_matched"]].groupby(["split", "task"]).size()
                                                .rename(lambda k: f"{k[0]}:{k[1]}").to_dict(),
               "eeg_len_quantiles": np.quantile(lens, [0, .5, 1]).tolist()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
