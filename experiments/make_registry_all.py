"""full ZuCo 1.0+2.0, stage 2: canonical sentence registry and frozen split over the COMPLETE ZuCo corpus (SR, NR, TSR;
strata SR vs WIKI = NR+TSR Wikipedia sentences; seed 20261125; see README.md). Copied from
scripts/make_registry.py; only the seed, the paths, the import root and the stratum rule are changed.

Original description:

Sentences are grouped by a near-duplicate key (case/punctuation/space removed) across
datasets and tasks. 20% of groups (stratified by SR/NR) form the LOCKED test set, which
no model selection may touch; the remaining 80% are divided into 5 development folds.
The output must not already exist; the split is hashed and recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from e2t.corpus import load_corpus  # noqa: E402

SEED = 20261125
TEST_FRAC = 0.2
N_FOLDS = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--words", type=Path, default=Path("experiments/data/words"))
    ap.add_argument("--out", type=Path, default=Path("experiments/data/registry"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    words, sents, _, _ = load_corpus(args.words, with_frp=False, with_bands=False)

    rows, mismatch = [], Counter()
    for key, grp in words.groupby("key", sort=True):
        lists = Counter()
        for _, rec in grp.groupby(["file", "sent_idx"]):
            lists[tuple(rec.sort_values("word_pos")["content"].tolist())] += 1
        wl, count = lists.most_common(1)[0]
        if len(lists) > 1:
            mismatch["sentences_with_variant_wordlists"] += 1
            mismatch["recordings_with_variant_wordlists"] += sum(lists.values()) - count
        tasks = sorted(set(grp["task"].str.split("-").str[1]))
        rows.append({
            "key": key, "text": grp["text"].mode().iloc[0], "n_words": len(wl),
            "words_json": json.dumps(list(wl)), "tasks": "+".join(tasks),
            "datasets": "+".join(sorted(set(grp["dataset"]))),
            "n_recordings": grp.groupby(["file", "sent_idx"]).ngroups,
            "n_subjects": grp["subject"].nunique(),
        })
    reg = pd.DataFrame(rows)
    reg["stratum"] = np.where(reg["tasks"].str.split("+").apply(lambda t: "SR" in t), "SR", "WIKI")   # full ZuCo 1.0+2.0: SR vs Wikipedia (NR + TSR); exact task match ("TSR" contains "SR")
    rng = np.random.default_rng(SEED)
    reg["split"] = "dev"
    reg["fold"] = -1
    for stratum, idx in reg.groupby("stratum").groups.items():
        idx = np.array(sorted(idx))
        perm = rng.permutation(idx)
        n_test = int(round(TEST_FRAC * len(perm)))
        reg.loc[perm[:n_test], "split"] = "test"
        dev = perm[n_test:]
        reg.loc[dev, "fold"] = np.arange(len(dev)) % N_FOLDS
    reg = reg.sort_values("key").reset_index(drop=True)
    reg.to_csv(args.out / "sentences.csv", index=False)
    payload = "\n".join(f"{k}\t{s}\t{f}" for k, s, f in reg[["key", "split", "fold"]].itertuples(index=False))
    digest = hashlib.sha256(payload.encode()).hexdigest()
    summary = {
        "seed": SEED, "test_frac": TEST_FRAC, "n_folds": N_FOLDS, "split_sha256": digest,
        "n_sentences": len(reg), "by_split": reg["split"].value_counts().to_dict(),
        "by_split_stratum": {f"{a}/{b}": int(v) for (a, b), v in reg.groupby(["split", "stratum"]).size().items()},
        "wordlist_mismatch": dict(mismatch),
        "n_words_quantiles": reg["n_words"].quantile([0, .1, .25, .5, .75, .9, 1]).to_dict(),
    }
    (args.out / "split.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    lens = reg.groupby(["split", "n_words"]).size().unstack(0).fillna(0).astype(int)
    print(lens.to_string())


if __name__ == "__main__":
    main()
