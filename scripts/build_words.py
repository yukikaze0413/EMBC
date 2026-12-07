"""Stage 1: extract a word-level table (gaze, band power, fixation-locked FRP) per ZuCo file.

Scope: ZuCo 1.0 task1-SR, ZuCo 1.0 task2-NR, ZuCo 2.0 task2-NR (42 files). TSR is excluded.

Per output file `data/words/<version>_<task>_<subject>.npz`:
  sent_idx, word_pos, sent_nwords      int   per word
  content                              str   per word
  gaze [N, 7]                          float (samples / counts; NaN if absent), order io_zuco.GAZE
  band_FFD, band_TRT [N, 840]          float16, NaN rows for unfixated words
  frp [N, 105, 30]                     float16, first-fixation-locked, -100..500 ms, 20 ms bins,
                                       4th-order 20 Hz low-pass (zero phase) on the sentence EEG,
                                       baseline -100..0 ms; NaN if unavailable
  frp_valid                            bool
  fix_word, fix_k, fix_order          every fixation: word row, index within word, chronological index
  fix_onset, fix_len                   EEG sample onset in sentence rawData (-1 if not located), length
  fix_t0, fix_x, fix_y, fix_dur        eye-tracker start time (ms), mean gaze x/y (px), ET duration (ms)
  sent_text, sent_rawlen, sent_rawok   per sentence
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2t.io_zuco import GAZE, N_CHANNELS, SFREQ, iter_sentences, locate_segment  # noqa: E402

ZUCO = Path("/media/user_datadisk/new/zuco")
TASKS = (("zuco1.0", "task1-SR"), ("zuco1.0", "task2-NR"), ("zuco2.0", "task2-NR"))
PRE, POST, BIN = 50, 250, 10          # samples at 500 Hz -> -100..500 ms, 20 ms bins
NBINS = (PRE + POST) // BIN
SOS = butter(4, 20.0, btype="lowpass", fs=SFREQ, output="sos")


def epoch(filtered: np.ndarray, onset: int) -> np.ndarray | None:
    a, b = onset - PRE, onset + POST
    if a < 0 or b > filtered.shape[1]:
        return None
    seg = filtered[:, a:b]
    seg = seg - seg[:, :PRE].mean(axis=1, keepdims=True)
    return seg.reshape(N_CHANNELS, NBINS, BIN).mean(axis=2)


def process(job):
    version, task, path, out = job
    out = Path(out)
    if out.exists():
        return {"file": str(path), "skipped": "exists"}
    t0 = time.time()
    counts = Counter()
    rows = dict(sent_idx=[], word_pos=[], sent_nwords=[], content=[], gaze=[],
                band_FFD=[], band_TRT=[], frp=[], frp_valid=[])
    fx = {k: [] for k in ("word", "k", "order", "onset", "len", "t0", "x", "y", "dur")}
    sent_text, sent_rawlen, sent_rawok = [], [], []
    nan840 = np.full(840, np.nan, np.float16)
    nanfrp = np.full((N_CHANNELS, NBINS), np.nan, np.float16)
    for si, sent in enumerate(iter_sentences(path)):
        raw = sent.raw
        rawok = raw is not None and raw.shape[1] > 3 * PRE and bool(np.isfinite(raw).all())
        filtered = sosfiltfilt(SOS, raw.astype(np.float64), axis=1) if rawok else None
        sent_text.append(sent.text)
        sent_rawlen.append(0 if raw is None else raw.shape[1])
        sent_rawok.append(rawok)
        counts["sentences"] += 1
        counts["sentences_rawok"] += int(rawok)
        for wi, w in enumerate(sent.words):
            row = len(rows["sent_idx"])
            rows["sent_idx"].append(si)
            rows["word_pos"].append(wi)
            rows["sent_nwords"].append(len(sent.words))
            rows["content"].append(w.content)
            rows["gaze"].append([w.gaze[g] for g in GAZE])
            for m in ("FFD", "TRT"):
                v = w.bands.get(m)
                rows[f"band_{m}"].append(nan840 if v is None else v.astype(np.float16))
            counts["words"] += 1
            fixated = np.isfinite(w.gaze["nFixations"]) and w.gaze["nFixations"] > 0
            counts["fixated_words"] += int(fixated)
            onsets = []
            nfix = max(len(w.segments), len(w.et), len(w.fix_order)) if fixated else 0
            for k in range(nfix):
                seg = w.segments[k] if k < len(w.segments) else None
                et = w.et[k] if k < len(w.et) else None
                o = -1
                if rawok and seg is not None:
                    o = locate_segment(raw, seg)
                    counts["segments"] += 1
                    if o < 0:
                        counts["segments_unmatched"] += 1
                    else:
                        onsets.append(o)
                fx["word"].append(row)
                fx["k"].append(k)
                fx["order"].append(w.fix_order[k] if k < len(w.fix_order) else -1)
                fx["onset"].append(o)
                fx["len"].append(-1 if seg is None else seg.shape[1])
                if et is not None and et.shape[1]:
                    fx["t0"].append(et[0, 0]); fx["x"].append(np.nanmean(et[1])); fx["y"].append(np.nanmean(et[2]))
                    fx["dur"].append(et[0, -1] - et[0, 0])
                else:
                    fx["t0"].append(np.nan); fx["x"].append(np.nan); fx["y"].append(np.nan); fx["dur"].append(np.nan)
                    counts["fix_without_et"] += 1
            ep = epoch(filtered, min(onsets)) if onsets else None
            rows["frp"].append(nanfrp if ep is None else ep.astype(np.float16))
            rows["frp_valid"].append(ep is not None)
            counts["frp_valid"] += int(ep is not None)
    np.savez_compressed(
        out,
        sent_idx=np.asarray(rows["sent_idx"], np.int32),
        word_pos=np.asarray(rows["word_pos"], np.int16),
        sent_nwords=np.asarray(rows["sent_nwords"], np.int16),
        content=np.asarray(rows["content"], dtype=str),
        gaze=np.asarray(rows["gaze"], np.float32),
        band_FFD=np.stack(rows["band_FFD"]) if rows["band_FFD"] else np.empty((0, 840), np.float16),
        band_TRT=np.stack(rows["band_TRT"]) if rows["band_TRT"] else np.empty((0, 840), np.float16),
        frp=np.stack(rows["frp"]) if rows["frp"] else np.empty((0, N_CHANNELS, NBINS), np.float16),
        frp_valid=np.asarray(rows["frp_valid"], bool),
        fix_word=np.asarray(fx["word"], np.int32), fix_k=np.asarray(fx["k"], np.int16),
        fix_order=np.asarray(fx["order"], np.int32), fix_onset=np.asarray(fx["onset"], np.int32),
        fix_len=np.asarray(fx["len"], np.int32), fix_t0=np.asarray(fx["t0"], np.float64),
        fix_x=np.asarray(fx["x"], np.float32), fix_y=np.asarray(fx["y"], np.float32),
        fix_dur=np.asarray(fx["dur"], np.float32),
        sent_text=np.asarray(sent_text, dtype=str), sent_rawlen=np.asarray(sent_rawlen, np.int32),
        sent_rawok=np.asarray(sent_rawok, bool),
    )
    return {"file": str(path), "out": str(out), "seconds": round(time.time() - t0, 1),
            "counts": dict(counts)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/words"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="files per task (smoke test)")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for version, task in TASKS:
        files = sorted((ZUCO / version / task / "Matlab_files").glob("results*.mat"))
        files = files[: args.limit] if args.limit else files
        for f in files:
            subj = f.stem.removeprefix("results").rsplit("_", 1)[0]
            jobs.append((version, task, str(f), str(args.out / f"{version}_{task}_{subj}.npz")))
    # largest files first for better load balance
    jobs.sort(key=lambda j: -Path(j[2]).stat().st_size)
    log = args.out / "build_log.jsonl"
    with Pool(args.workers) as pool, log.open("a") as fh:
        for res in pool.imap_unordered(process, jobs):
            fh.write(json.dumps(res) + "\n")
            fh.flush()
            print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
