"""Build GLIM inputs for OUR recordings and split (POSTHOC_PROTOCOL, GLIM addendum).

EEG processing reproduces GLIM's data/__STEP3_eeg_preproc.ipynb exactly: sentence-level
`rawData`, last (all-zero) channel removed -> 104 channels, records with non-finite values or
shorter than 0.5 s / longer than 10 s dropped, FFT resampling (scipy.signal.resample) from 500 to
128 Hz, zero-padding to 1280 samples x 128 channels with a validity mask. Eye tracking is not used.
Training targets (8 LLM rewrites) come from GLIM's label table, matched by GLIM's own typo book.

Outputs (data/glim/): eeg.npy  float32 memmap [n, 1280, 104] (channel padding to 128 is done at
load time); meta.pkl  one row per recording with our ids, split/fold, GLIM prompts and targets.
"""

from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.signal
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2t.io_zuco import _deref, _to_channels_first, check_allowed  # noqa: E402

ZUCO = Path("/media/user_datadisk/new/zuco")
OUT = Path("data/glim")
SRC, TGT, MAXLEN = 500, 128, 1280
TYPOBOOK = {  # copied verbatim from GLIM data/__STEP4_eeg_text_match_split.ipynb
    "emp11111ty": "empty", "film.1": "film.", "–": "-", "’s": "'s", "�s": "'s", "`s": "'s",
    "Maria": "Marić", "1Universidad": "Universidad", "1902—19": "1902 - 19",
    "Wuerttemberg": "Württemberg", "long -time": "long-time", "Jose": "José", "Bucher": "Bôcher",
    "1839 ? May": "1839 - May", "G�n�ration": "Generation", "Bragança": "Bragana",
    "1837?October": "1837 - October", "nVera-Ellen": "Vera-Ellen", "write Ethics": "wrote Ethics",
    "Adams-Onis": "Adams-Onís", "(40 km?)": "(40 km²)", "(40 km˝)": "(40 km²)",
    " (IPA: /?g?nz?b?g/) ": " ", '""Canes""': '"Canes"', "111Senator": "Senator",
    "Creteil": "Créteil", "Zoonomia": "Zoönomia", "1902�19": "1902 - 19", "nee Darwin": "née Darwin",
    "Ruthy": "Réthy", "Eidgenoessische": "Eidgenössische", "40 km�": "40 km²", "King Leopold": "King Léopold",
}


def revise_typo(text: str) -> str:
    for a, b in TYPOBOOK.items():
        if a in text:
            text = text.replace(a, b)
    return text


def mat_path(file: str) -> Path:
    version, task, subj = file.split("_")
    p = ZUCO / version / task / "Matlab_files" / f"results{subj}_{task.split('-')[1]}.mat"
    check_allowed(p)
    return p


def raw_list(path: Path):
    if h5py.is_hdf5(path):
        with h5py.File(path, "r") as h:
            sd = h["sentenceData"]
            out = []
            for idx in np.ndindex(sd["rawData"].shape):
                obj = _deref(h, sd["rawData"][idx])
                out.append(_to_channels_first(obj[()]) if isinstance(obj, h5py.Dataset) else None)
            return out
    data = loadmat(path, variable_names=["sentenceData"], squeeze_me=True, struct_as_record=False)["sentenceData"]
    return [_to_channels_first(s.rawData) if hasattr(s, "rawData") else None for s in np.atleast_1d(data).flat]


def process(job):
    file, wanted = job
    raws = raw_list(mat_path(file))
    out, reasons = {}, {}
    for si in wanted:
        x = raws[si] if si < len(raws) else None
        if x is None or not np.isfinite(x).all():
            reasons[si] = "nonfinite_or_missing"
            continue
        if x[-1].any():
            reasons[si] = "last_channel_not_empty"
            continue
        x = x[:-1].astype(np.float32)                      # (104, T)
        T = x.shape[1]
        if T < 0.5 * SRC or T > 10 * SRC:
            reasons[si] = "length_outside_0.5_10s"
            continue
        n = int(T * TGT / SRC)
        out[si] = (scipy.signal.resample(x, n, axis=1).T.astype(np.float32), n)   # (n, 104)
    return file, out, reasons


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    words = pd.read_pickle("data/prepared/words.pkl")
    recs = words.groupby("rec").agg(file=("file", "first"), sent_idx=("sent_idx", "first"),
                                    subject=("subject", "first"), sid=("sid", "first"), split=("split", "first"),
                                    fold=("fold", "first"), dataset=("dataset", "first"), task=("task", "first"),
                                    stratum=("stratum", "first"), n_words=("n_words", "first")).reset_index()
    # raw sentence text (GLIM matches on it) from the stage-1 word tables
    raw_text = {}
    for f in recs["file"].unique():
        with np.load(f"data/words/{f}.npz") as d:
            for i, t in enumerate(d["sent_text"]):
                raw_text[(f, i)] = str(t)
    recs["raw text"] = [raw_text[(f, i)] for f, i in zip(recs["file"], recs["sent_idx"])]
    jobs = [(f, sorted(g["sent_idx"].tolist())) for f, g in recs.groupby("file")]
    results, drops = {}, {}
    with Pool(8) as pool:
        for file, out, reasons in pool.imap_unordered(process, jobs):
            results[file] = out
            drops.update({(file, k): v for k, v in reasons.items()})
            print(file, len(out), "kept,", len(reasons), "dropped", flush=True)
    keep = [(f, i) in drops or i in results[f] for f, i in zip(recs["file"], recs["sent_idx"])]
    recs["kept"] = [i in results[f] for f, i in zip(recs["file"], recs["sent_idx"])]
    recs["drop_reason"] = [drops.get((f, i), "") for f, i in zip(recs["file"], recs["sent_idx"])]
    meta = recs[recs["kept"]].reset_index(drop=True)
    eeg = np.lib.format.open_memmap(OUT / "eeg.npy", mode="w+", dtype=np.float32, shape=(len(meta), MAXLEN, 104))
    lens = np.zeros(len(meta), np.int32)
    for j, (f, i) in enumerate(zip(meta["file"], meta["sent_idx"])):
        x, n = results[f][i]
        eeg[j, :n] = x
        lens[j] = n
    eeg.flush()
    meta["eeg_index"] = np.arange(len(meta))
    meta["eeg_len"] = lens
    # GLIM prompts and targets
    meta["glim_dataset"] = np.where(meta["dataset"] == "zuco1.0", "ZuCo1", "ZuCo2")
    meta["glim_task"] = np.where(meta["task"] == "task1-SR", "task1", "task2")
    meta["glim_subject"] = meta["subject"].str.split(":").str[1]
    labels = pd.read_pickle("external/GLIM/data/tmp/zuco_label_8variants.df")
    targets = ["lexical simplification (v0)", "lexical simplification (v1)", "semantic clarity (v0)",
               "semantic clarity (v1)", "syntax simplification (v0)", "syntax simplification (v1)",
               "naive rewritten", "naive simplified"]
    rows, unmatched = [], 0
    for d, t, txt in zip(meta["glim_dataset"], meta["glim_task"], meta["raw text"]):
        sub = labels[(labels["dataset"] == d) & (labels["task"] == t)]
        hit = sub[sub["input text"] == revise_typo(txt)]
        if hit.empty:
            hit = sub[sub["input text"].str.split().str.join(" ") == " ".join(revise_typo(txt).split())]
        if hit.empty:
            unmatched += 1
            rows.append(None)
        else:
            rows.append(hit.iloc[0])
    meta["label_matched"] = [r is not None for r in rows]
    for col in ["input text", "sentiment label", "relation label"] + targets:
        meta[col] = [r[col] if r is not None else None for r in rows]
    meta.to_pickle(OUT / "meta.pkl")
    summary = {"recordings_considered": len(recs), "kept": len(meta),
               "dropped_by_reason": recs.loc[~recs["kept"], "drop_reason"].value_counts().to_dict(),
               "kept_by_split": meta.groupby("split").size().to_dict(),
               "label_unmatched": unmatched, "eeg_len_quantiles": np.quantile(lens, [0, .5, 1]).tolist()}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
