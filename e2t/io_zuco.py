"""Unified ZuCo 1.0 (classic MAT) / ZuCo 2.0 (MATLAB v7.3 HDF5) word-level reader.

For every sentence it yields the text, the sentence EEG (`rawData`, [105, T] at 500 Hz)
and, for every word, the gaze measures, the ZuCo band-power features and the raw EEG
segments of each fixation. Gaze durations are stored by ZuCo in samples (500 Hz) in both
versions; this module keeps samples and leaves unit conversion to the caller.

TSR files are deliberately not accepted: TSR EEG is reserved for the EMBC2 confirmatory
protocol and must not be read by this project.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from scipy.io import loadmat

N_CHANNELS = 105
SFREQ = 500.0
BANDS = ("t1", "t2", "a1", "a2", "b1", "b2", "g1", "g2")
GAZE = ("nFixations", "FFD", "SFD", "GD", "GPT", "TRT", "meanPupilSize")
BAND_MEASURES = ("FFD", "TRT")
FORBIDDEN_TASK_TOKENS = ("TSR",)


@dataclass
class Word:
    content: str
    gaze: dict                      # name -> float (NaN when absent)
    bands: dict                     # measure -> [840] float32 or None
    segments: list = field(default_factory=list)  # list of [105, n] fixation EEG arrays
    et: list = field(default_factory=list)        # list of [4, n] (time ms, x, y, pupil) per fixation
    fix_order: list = field(default_factory=list) # chronological fixation index per fixation


@dataclass
class Sentence:
    text: str
    raw: np.ndarray | None          # [105, T] or None
    words: list


def check_allowed(path: Path) -> None:
    if any(tok in path.name or tok in str(path.parent) for tok in FORBIDDEN_TASK_TOKENS):
        raise PermissionError(f"TSR data are reserved for the EMBC2 confirmatory test: {path}")


def _scalar(value) -> float:
    arr = np.asarray(value, dtype=np.float64).reshape(-1)
    if arr.size != 1 or not np.isfinite(arr[0]):
        return float("nan")
    return float(arr[0])


def _to_channels_first(arr) -> np.ndarray | None:
    arr = np.asarray(arr)
    if arr.dtype == object or arr.ndim != 2 or arr.size == 0:
        return None
    if arr.shape[0] == N_CHANNELS:
        return arr.astype(np.float32, copy=False)
    if arr.shape[1] == N_CHANNELS:
        return arr.T.astype(np.float32, copy=False)
    return None


def _band_vector(get, measure) -> np.ndarray | None:
    parts = []
    for band in BANDS:
        a = np.asarray(get(f"{measure}_{band}"), dtype=np.float64).reshape(-1)
        if a.size != N_CHANNELS:
            return None
        parts.append(a)
    vec = np.concatenate(parts).astype(np.float32)
    return vec if np.isfinite(vec).all() else None


def _et_array(arr) -> np.ndarray | None:
    arr = np.asarray(arr)
    if arr.dtype == object or arr.ndim != 2 or arr.size == 0:
        return None
    if arr.shape[0] == 4:
        return arr.astype(np.float64, copy=False)
    if arr.shape[1] == 4:
        return arr.T.astype(np.float64, copy=False)
    return None


def _classic_list(value, convert) -> list:
    if value is None:
        return []
    items = list(np.atleast_1d(value).flat) if (isinstance(value, np.ndarray) and value.dtype == object) else [value]
    out = []
    for item in items:
        conv = convert(item)
        if conv is not None:
            out.append(conv)
    return out


# --------------------------------------------------------------------------- classic MAT
def _iter_classic(path: Path):
    data = loadmat(path, variable_names=["sentenceData"], squeeze_me=True,
                   struct_as_record=False)["sentenceData"]
    for sent in np.atleast_1d(data).flat:
        text = sent.content if isinstance(sent.content, str) else ""
        raw = _to_channels_first(sent.rawData) if hasattr(sent, "rawData") else None
        words = []
        for w in np.atleast_1d(sent.word).flat:
            if not hasattr(w, "content"):
                continue
            get = lambda f, w=w: getattr(w, f)
            gaze = {g: _scalar(getattr(w, g, np.nan)) for g in GAZE}
            fixated = np.isfinite(gaze["nFixations"]) and gaze["nFixations"] > 0
            bands = {m: (_band_vector(get, m) if fixated else None) for m in BAND_MEASURES}
            segs, ets, order = [], [], []
            if fixated:
                segs = _classic_list(w.rawEEG, _to_channels_first)
                ets = _classic_list(getattr(w, "rawET", None), _et_array)
                order = [int(v) for v in np.atleast_1d(np.asarray(getattr(w, "fixPositions", []), dtype=float)).ravel() if np.isfinite(v)]
            words.append(Word(str(w.content), gaze, bands, segs, ets, order))
        yield Sentence(str(text), raw, words)


# --------------------------------------------------------------------------- HDF5 v7.3
def _deref(handle, value):
    if isinstance(value, h5py.Reference):
        return handle[value] if value else None
    return value


def _read(handle, obj):
    """Read a dataset (dereferencing a single reference) into numpy."""
    obj = _deref(handle, obj)
    if obj is None:
        return np.empty(0)
    if isinstance(obj, h5py.Dataset):
        return obj[()]
    return np.asarray(obj)


def _h5_text(arr) -> str:
    arr = np.asarray(arr)
    if arr.dtype.kind in "ui" and arr.size:
        return np.asarray(arr, dtype="<u2").tobytes(order="F").decode("utf-16-le")
    return ""


def _h5_segments(handle, ref, convert=None) -> list:
    convert = convert or _to_channels_first
    obj = _deref(handle, ref)
    if obj is None or not isinstance(obj, h5py.Dataset):
        return []
    val = obj[()]
    if val.dtype == object or val.dtype.kind == "O":       # cell array of references
        segs = []
        for r in val.flat:
            sub = _deref(handle, r)
            if isinstance(sub, h5py.Dataset):
                seg = convert(sub[()])
                if seg is not None:
                    segs.append(seg)
        return segs
    seg = convert(val)
    return [seg] if seg is not None else []


def _iter_hdf5(path: Path):
    with h5py.File(path, "r") as h:
        sd = h["sentenceData"]
        for idx in np.ndindex(sd["content"].shape):
            text = _h5_text(_read(h, sd["content"][idx]))
            raw = _to_channels_first(_read(h, sd["rawData"][idx]))
            wref = sd["word"][idx]
            wg = _deref(h, wref)
            words = []
            if isinstance(wg, h5py.Group) and "content" in wg:
                for widx in np.ndindex(wg["content"].shape):
                    def get(f, widx=widx):
                        return _read(h, wg[f][widx])
                    content = _h5_text(get("content"))
                    gaze = {g: (_scalar(get(g)) if g in wg else float("nan")) for g in GAZE}
                    fixated = np.isfinite(gaze["nFixations"]) and gaze["nFixations"] > 0
                    bands = {m: (_band_vector(get, m) if fixated else None) for m in BAND_MEASURES}
                    segs = _h5_segments(h, wg["rawEEG"][widx]) if fixated else []
                    ets = _h5_segments(h, wg["rawET"][widx], _et_array) if (fixated and "rawET" in wg) else []
                    order = []
                    if fixated and "fixPositions" in wg:
                        fp = np.asarray(get("fixPositions"), dtype=float).ravel()
                        order = [int(v) for v in fp if np.isfinite(v)]
                    words.append(Word(content, gaze, bands, segs, ets, order))
            yield Sentence(text, raw, words)


def iter_sentences(path: Path):
    path = Path(path)
    check_allowed(path)
    if h5py.is_hdf5(path):
        yield from _iter_hdf5(path)
    else:
        yield from _iter_classic(path)


# --------------------------------------------------------------------------- alignment
def locate_segment(raw: np.ndarray, seg: np.ndarray, start_hint: int = 0, tol: float = 1e-3) -> int:
    """Return the sample index in `raw` [105, T] where fixation segment `seg` [105, n] starts.

    Returns -1 if no exact (within `tol`) match exists. ZuCo stores fixation segments as
    copies of the sentence EEG, so a correct match reproduces the whole block.
    """
    if raw is None or seg is None or seg.shape[1] == 0:
        return -1
    first = seg[:, 0]
    if not np.isfinite(first).all():
        return -1
    diff = np.abs(raw - first[:, None]).max(axis=0)
    candidates = np.flatnonzero(diff <= tol)
    if candidates.size == 0:
        return -1
    n = seg.shape[1]
    # prefer candidates at/after the hint (reading proceeds forward), then earliest
    order = sorted(candidates.tolist(), key=lambda c: (c < start_hint, c))
    for c in order:
        # A fixation may continue after the sentence EEG ends: accept when the
        # overlapping part (>= min(n, 10) samples) reproduces the segment exactly.
        overlap = min(n, raw.shape[1] - c)
        if overlap < min(n, 10):
            continue
        if np.nanmax(np.abs(raw[:, c:c + overlap] - seg[:, :overlap])) <= tol:
            return int(c)
    return -1
