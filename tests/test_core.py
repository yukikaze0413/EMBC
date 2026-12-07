import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2t.io_zuco import check_allowed, locate_segment  # noqa: E402
from e2t.metrics import rank_metrics, rank_of_true  # noqa: E402
from e2t.models import ForwardEEG  # noqa: E402


def test_locate_segment_exact_and_tail_overrun():
    rng = np.random.default_rng(0)
    raw = rng.normal(size=(105, 400)).astype(np.float32)
    assert locate_segment(raw, raw[:, 120:170].copy()) == 120
    tail = np.c_[raw[:, 380:], rng.normal(size=(105, 15))].astype(np.float32)  # runs past the end
    assert locate_segment(raw, tail) == 380
    assert locate_segment(raw, rng.normal(size=(105, 30)).astype(np.float32)) == -1


def test_tsr_files_are_refused():
    with pytest.raises(PermissionError):
        check_allowed(Path("/x/zuco2.0/task3-TSR/Matlab_files/resultsYAC_TSR.mat"))


def test_rank_ties_are_averaged():
    s = np.array([1.0, 3.0, 3.0, 0.0])
    assert rank_of_true(s, 1) == 1.5
    m = rank_metrics(s, 3)
    assert m["nra"] == 0.0 and m["top1"] == 0.0


def _fit_synthetic(signal: float, seed=0, n=6000, d=4, D=20):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(d, D)) * signal
    T = rng.normal(size=(n, d))
    Y = T @ W + rng.normal(size=(n, D))
    return ForwardEEG(lam=0.1).fit(Y, T, np.zeros((n, 1))), W, rng


def test_forward_model_identifies_true_candidate_with_signal():
    m, W, rng = _fit_synthetic(signal=0.5)
    hits = 0
    for _ in range(200):
        TC = rng.normal(size=(10, 15, W.shape[0]))           # 10 candidates, 15 words
        Y = TC[0] @ W + rng.normal(size=(15, W.shape[1]))
        a = m.evidence(Y, np.zeros((15, 1)))
        hits += int(np.argmax(m.score(TC, a)) == 0)
    assert hits > 150


def test_centered_score_is_invariant_to_recording_level_offsets():
    m, W, rng = _fit_synthetic(signal=0.3)
    TC = rng.normal(size=(8, 12, W.shape[0]))
    a = m.evidence(rng.normal(size=(12, W.shape[1])), np.zeros((12, 1)))
    shift = rng.normal(size=a.shape[1])
    centered = lambda a_: m.score(TC, a_) - m.score(TC, np.broadcast_to(a_.mean(0), a_.shape))
    np.testing.assert_allclose(centered(a), centered(a + shift), atol=1e-9)


def test_centered_score_has_no_position_leak_under_null():
    """No EEG-text relation, but observed positions chosen by a text property of the true
    candidate: the raw score can be biased, the centered score must stay at chance."""
    rng = np.random.default_rng(1)
    d, D = 3, 10
    W = rng.normal(size=(d, D)) * 0.4
    T = rng.normal(size=(8000, d))
    m = ForwardEEG(lam=0.1).fit(T @ W + rng.normal(size=(8000, D)), T, np.zeros((8000, 1)))
    nra = []
    for _ in range(600):
        TC = rng.normal(size=(12, 20, d))
        pos = np.flatnonzero(TC[0, :, 0] > 0)                # "fixated" = long words of true c
        if len(pos) < 2:
            continue
        Y = rng.normal(size=(len(pos), D))                   # EEG unrelated to the text
        a = m.evidence(Y, np.zeros((len(pos), 1)))
        s = m.score(TC[:, pos], a) - m.score(TC[:, pos], np.broadcast_to(a.mean(0), a.shape))
        nra.append(rank_metrics(s, 0)["nra"])
    assert abs(np.mean(nra) - 0.5) < 0.035


def test_candidate_centering_removes_candidate_familiarity():
    import pandas as pd
    from e2t.baselines import center_by_candidate, nra_of
    rng = np.random.default_rng(3)
    sids = np.arange(12)
    pools = {int(s): sids for s in sids}
    familiarity = np.where(sids < 9, 5.0, 0.0)            # 9 "memorised" candidates, 3 unseen
    recs = pd.DataFrame([{"rec": f"r{s}_{k}", "sid": int(s)} for s in sids[9:] for k in range(20)])
    scores = {r.rec: familiarity + rng.normal(0, 0.1, len(sids)) for r in recs.itertuples()}
    assert nra_of(scores, recs, pools, center=False) < 0.3     # true (unseen) ranked low
    assert abs(nra_of(scores, recs, pools, center=True) - 0.5) < 0.1   # no EEG signal -> chance
