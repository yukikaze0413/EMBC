"""Stage 4: cache the canonical recording-word table and signal arrays for fast reloads."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2t.features import build_corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=Path, default=Path("data/words"))
    ap.add_argument("--registry", type=Path, default=Path("data/registry/sentences.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/prepared"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    c = build_corpus(args.words, args.registry)
    c.words.to_pickle(args.out / "words.pkl")
    np.save(args.out / "frp.npy", c.frp)
    np.save(args.out / "band_trt.npy", c.band_trt)
    np.save(args.out / "band_ffd.npy", c.band_ffd)
    w = c.words
    summary = {
        "recording_words": len(w), "recordings": w["rec"].nunique(),
        "recordings_by_split": w.groupby("split")["rec"].nunique().to_dict(),
        "fixated_words": int(w["fixated"].sum()), "eeg_ok_words": int(w["eeg_ok"].sum()),
        "eeg_ok_by_split": w[w["eeg_ok"]].groupby("split").size().to_dict(),
        "subjects": w["subject"].nunique(),
        "nuisance_nan_frac_among_eeg_ok": w.loc[w["eeg_ok"], ["dx_in", "dx_out", "log_dur1", "x_rel"]].isna().mean().to_dict(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
