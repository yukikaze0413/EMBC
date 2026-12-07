"""Load the stage-1 word tables into one corpus and define canonical sentences."""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from .io_zuco import GAZE

FRP_EXCLUDE_UNMATCHED = 0.05   # fixed before any modelling (see PLAN.md, section 3)


def canonical_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text)).strip()


def group_key(text: str) -> str:
    """Conservative near-duplicate key: case, punctuation and spacing removed."""
    return re.sub(r"[^0-9a-z]+", "", canonical_text(text).lower())


def load_corpus(words_dir: Path, *, with_frp: bool = True, with_bands: bool = True):
    """Return (words DataFrame, sentences DataFrame, arrays dict, fixations DataFrame)."""
    words_dir = Path(words_dir)
    log = {Path(json.loads(l)["out"]).name: json.loads(l) for l in (words_dir / "build_log.jsonl").open()}
    wparts, sparts, fparts = [], [], []
    frp, band_ffd, band_trt = [], [], []
    offset = 0
    for path in sorted(words_dir.glob("*.npz")):
        version, task, subj = path.stem.split("_")
        c = log[path.name]["counts"]
        unmatched = c.get("segments_unmatched", 0) / max(c.get("segments", 1), 1)
        with np.load(path, allow_pickle=False) as d:
            n = len(d["sent_idx"])
            texts = [canonical_text(t) for t in d["sent_text"]]
            w = pd.DataFrame({
                "row": np.arange(offset, offset + n), "file": path.stem, "dataset": version,
                "task": task, "subject": f"{version}:{subj}", "sent_idx": d["sent_idx"],
                "word_pos": d["word_pos"], "sent_nwords": d["sent_nwords"], "content": d["content"],
                "frp_valid": d["frp_valid"] & (unmatched <= FRP_EXCLUDE_UNMATCHED),
            })
            g = d["gaze"]
            for j, name in enumerate(GAZE):
                w[name] = g[:, j]
            w["text"] = [texts[i] for i in d["sent_idx"]]
            s = pd.DataFrame({"file": path.stem, "dataset": version, "task": task,
                              "subject": f"{version}:{subj}", "sent_idx": np.arange(len(texts)),
                              "text": texts, "rawlen": d["sent_rawlen"], "rawok": d["sent_rawok"]})
            f = pd.DataFrame({k: d[f"fix_{k}"] for k in ("word", "k", "order", "onset", "len", "t0", "x", "y", "dur")})
            f["word"] = f["word"] + offset
            if with_frp:
                frp.append(d["frp"])
            if with_bands:
                band_ffd.append(d["band_FFD"])
                band_trt.append(d["band_TRT"])
        wparts.append(w); sparts.append(s); fparts.append(f)
        offset += n
    words = pd.concat(wparts, ignore_index=True)
    sents = pd.concat(sparts, ignore_index=True)
    fix = pd.concat(fparts, ignore_index=True)
    arrays = {}
    if with_frp:
        arrays["frp"] = np.concatenate(frp)
    if with_bands:
        arrays["band_FFD"] = np.concatenate(band_ffd)
        arrays["band_TRT"] = np.concatenate(band_trt)
    words["key"] = words["text"].map(group_key)
    sents["key"] = sents["text"].map(group_key)
    return words, sents, arrays, fix
