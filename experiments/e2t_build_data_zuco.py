"""Build official Wang & Ji (AAAI 2022) EEG-To-Text (BrainTranslator) inputs for the complete ZuCo 1.0+2.0 corpus
(SR + NR + TSR; 1,534 canonical sentences, 30 readers).

Unmodified official preprocessing from external/EEG-To-Text:
  - ZuCo 1.0 (task1-SR, task2-NR, task3-TSR): external/EEG-To-Text/util/construct_dataset_mat_to_pickle_v1.py
  - ZuCo 2.0 (task2-NR, task3-TSR): external/EEG-To-Text/util/data_loading_helpers_modified.py
  - Word-level 840-d GD 8-band features & BART target IDs: external/EEG-To-Text/data.py (get_input_sample)

Usage:
  1. Export recording manifest from prepared words table (hsb-eeg2text env):
       python experiments/e2t_build_data_zuco.py --export-manifest
  2. Build official pickles (if missing) & aligned arrays (external/venv_e2t env):
       external/venv_e2t/bin/python experiments/e2t_build_data_zuco.py
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "experiments"
E2T_REPO = ROOT / "external" / "EEG-To-Text"
DATA = S / "data" / "e2t_official"
PICKLE_DIR = DATA / "pickles"

ZUCO_RAW = Path(os.environ.get("ZUCO_RAW_DIR", "/media/user_datadisk/new/zuco"))
EXISTING_HOME = ROOT / "external" / "e2t_home" / "datasets" / "ZuCo"


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def export_manifest():
    """Export per-recording metadata from experiments/data/prepared/words.pkl as CSV (numpy-version safe)."""
    DATA.mkdir(parents=True, exist_ok=True)
    words = pd.read_pickle(S / "data" / "prepared" / "words.pkl")
    recs = (
        words.groupby("rec")
        .agg(
            file=("file", "first"),
            subject=("subject", "first"),
            sent_idx=("sent_idx", "first"),
            sid=("sid", "first"),
            split=("split", "first"),
            fold=("fold", "first"),
            stratum=("stratum", "first"),
            n_words=("n_words", "first"),
            task=("task", "first"),
            dataset=("dataset", "first"),
        )
        .reset_index()
    )
    out_csv = DATA / "our_recs.csv"
    recs.to_csv(out_csv, index=False)
    print(f"Exported {len(recs)} canonical recordings to {out_csv} (tasks={recs['task'].value_counts().to_dict()})", flush=True)


def build_zuco1_tsr_pickle(out_pkl: Path):
    """Run unmodified external/EEG-To-Text/util/construct_dataset_mat_to_pickle_v1.py -t task3-TSR in sandbox HOME."""
    if out_pkl.exists():
        print(f"[pickle] reusing {out_pkl}", flush=True)
        return
    home_tsr = DATA / "home_tsr"
    mat_dir = home_tsr / "datasets" / "ZuCo" / "task3-TSR"
    mat_dir.mkdir(parents=True, exist_ok=True)
    link = mat_dir / "Matlab_files"
    if not link.exists():
        link.symlink_to(ZUCO_RAW / "zuco1.0" / "task3-TSR" / "Matlab_files")
    env = os.environ.copy()
    env["HOME"] = str(home_tsr)
    print("[pickle] running unmodified construct_dataset_mat_to_pickle_v1.py -t task3-TSR ...", flush=True)
    subprocess.run(
        [sys.executable, str(E2T_REPO / "util" / "construct_dataset_mat_to_pickle_v1.py"), "-t", "task3-TSR"],
        cwd=str(E2T_REPO),
        env=env,
        check=True,
    )
    built = home_tsr / "datasets" / "ZuCo" / "task3-TSR" / "pickle" / "task3-TSR-dataset.pickle"
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    built.rename(out_pkl)
    print(f"[pickle] saved {out_pkl}", flush=True)


def _extract_one_zuco2_tsr(path_str: str) -> tuple[str, list]:
    import h5py

    if str(E2T_REPO / "util") not in sys.path:
        sys.path.insert(0, str(E2T_REPO / "util"))
    import data_loading_helpers_modified as dh  # noqa: E402

    path = Path(path_str)
    subject = path.name.split("results")[1].split("_")[0]
    sents: list = []
    with h5py.File(str(path), "r") as f:
        sd = f["sentenceData"]
        mean_objs = {b: sd[f"mean_{b}"] for b in ("t1", "t2", "a1", "a2", "b1", "b2", "g1", "g2")}
        rawData = sd["rawData"]
        contentData = sd["content"]
        wordData = sd["word"]
        bands = ("t1", "t2", "a1", "a2", "b1", "b2", "g1", "g2")
        for idx in range(len(rawData)):
            sent_string = dh.load_matlab_string(f[contentData[idx][0]])
            sent_obj = {
                "content": sent_string,
                "sentence_level_EEG": {
                    f"mean_{b}": np.squeeze(f[mean_objs[b][idx][0]][()]) for b in mean_objs
                },
                "word": [],
            }
            word_data, word_tokens_all, word_tokens_has_fixation, word_tokens_with_mask = (
                dh.extract_word_level_data(f, f[wordData[idx][0]])
            )
            if word_data == {} or len(word_tokens_all) == 0:
                sents.append(None)
                continue
            for widx in range(len(word_data)):
                dd = word_data[widx]
                word_obj = {"content": dd["content"], "nFixations": dd["nFix"]}
                if "GD_EEG" in dd:
                    gd, ffd, trt = dd["GD_EEG"], dd["FFD_EEG"], dd["TRT_EEG"]
                    assert len(gd) == len(trt) == len(ffd) == 8
                    word_obj["word_level_EEG"] = {
                        "GD": {f"GD_{b}": gd[i] for i, b in enumerate(bands)},
                        "FFD": {f"FFD_{b}": ffd[i] for i, b in enumerate(bands)},
                        "TRT": {f"TRT_{b}": trt[i] for i, b in enumerate(bands)},
                    }
                    sent_obj["word"].append(word_obj)
            sent_obj["word_tokens_has_fixation"] = word_tokens_has_fixation
            sent_obj["word_tokens_with_mask"] = word_tokens_with_mask
            sent_obj["word_tokens_all"] = word_tokens_all
            sents.append(sent_obj)
    return subject, sents


def build_zuco2_tsr_pickle(out_pkl: Path):
    """Build ZuCo 2.0 task3-TSR pickle using unmodified external/EEG-To-Text/util/data_loading_helpers_modified.py."""
    if out_pkl.exists():
        print(f"[pickle] reusing {out_pkl}", flush=True)
        return
    from concurrent.futures import ProcessPoolExecutor

    rootdir = ZUCO_RAW / "zuco2.0" / "task3-TSR" / "Matlab_files"
    paths = [
        str(p)
        for p in sorted(rootdir.glob("*_TSR.mat"))
        if p.name.split("results")[1].split("_")[0] != "YMH"
    ]
    dataset_dict: dict = {}
    with ProcessPoolExecutor(max_workers=8) as ex:
        for subject, sents in ex.map(_extract_one_zuco2_tsr, paths):
            assert subject not in dataset_dict
            dataset_dict[subject] = sents
            print(f"  [zuco2 TSR] {subject}: {len(sents)} sents", flush=True)
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    with out_pkl.open("wb") as fh:
        pickle.dump(dataset_dict, fh, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[pickle] saved {out_pkl} ({len(dataset_dict)} subjects)", flush=True)


def build_aligned():
    """Convert all 5 ZuCo pickles via unmodified e2t_data.get_input_sample and align to our canonical split."""
    sys.path.insert(0, str(E2T_REPO))
    import data as e2t_data  # noqa: E402
    from transformers import BartTokenizer  # noqa: E402

    bart = str(sorted(Path.home().glob(".cache/huggingface/hub/models--facebook--bart-large/snapshots/*"))[0])
    tok = BartTokenizer.from_pretrained(bart)

    zuco1_tsr_pkl = PICKLE_DIR / "task3-TSR-dataset.pickle"
    zuco2_tsr_pkl = PICKLE_DIR / "task3-TSR-2.0-dataset.pickle"
    build_zuco1_tsr_pickle(zuco1_tsr_pkl)
    build_zuco2_tsr_pickle(zuco2_tsr_pkl)

    pickles = {
        "zuco1.0_task1-SR": EXISTING_HOME / "task1-SR/pickle/task1-SR-dataset.pickle",
        "zuco1.0_task2-NR": EXISTING_HOME / "task2-NR/pickle/task2-NR-dataset.pickle",
        "zuco1.0_task3-TSR": zuco1_tsr_pkl,
        "zuco2.0_task2-NR": EXISTING_HOME / "task2-NR-2.0/pickle/task2-NR-2.0-dataset.pickle",
        "zuco2.0_task3-TSR": zuco2_tsr_pkl,
    }
    for k, p in pickles.items():
        assert p.exists(), f"Missing official pickle for {k}: {p}"

    ours = pd.read_csv(DATA / "our_recs.csv").set_index("rec")
    reg = pd.read_csv(S / "data/registry/sentences.csv")
    reg["sid"] = np.arange(len(reg))
    text = {int(s): " ".join(json.loads(w)) for s, w in zip(reg["sid"], reg["words_json"])}

    rows, meta, offset = [], [], 0
    counts = {
        "official_samples": 0,
        "official_none": 0,
        "not_in_our_recordings": 0,
        "text_mismatch": 0,
        "kept": 0,
        "kept_by_prefix": {},
    }
    for prefix, path in pickles.items():
        d = pickle.load(open(path, "rb"))
        k_pre = 0
        for subj, lst in d.items():
            for idx, sent_obj in enumerate(lst):
                s = e2t_data.get_input_sample(sent_obj, tok)  # official defaults: GD, 8 bands, max_len 56
                if s is None:
                    counts["official_none"] += 1
                    continue
                counts["official_samples"] += 1
                rec = f"{prefix}_{subj}:{idx}"
                if rec not in ours.index:
                    counts["not_in_our_recordings"] += 1
                    continue
                o = ours.loc[rec]
                if norm_text(sent_obj["content"]) != norm_text(text[int(o["sid"])]):
                    counts["text_mismatch"] += 1
                    continue
                n = int(s["seq_len"])
                rows.append(s["input_embeddings"][:n].numpy().astype(np.float32))
                meta.append(
                    {
                        "rec": rec,
                        **{
                            k: o[k]
                            for k in ("file", "subject", "sent_idx", "sid", "split", "fold", "stratum", "n_words", "task", "dataset")
                        },
                        "seq_len": n,
                        "offset": offset,
                        "target_ids": s["target_ids"].numpy(),
                    }
                )
                offset += n
                counts["kept"] += 1
                k_pre += 1
        counts["kept_by_prefix"][prefix] = k_pre
        print(f"  [aligned] {prefix}: kept {k_pre}", flush=True)

    np.save(DATA / "rows.npy", np.concatenate(rows))
    meta_df = pd.DataFrame(meta)
    meta_df.to_pickle(DATA / "meta.pkl")
    counts.update(
        {
            "by_split": meta_df["split"].value_counts().to_dict(),
            "test_sentences": int(meta_df.loc[meta_df["split"] == "test", "sid"].nunique()),
            "our_canonical_recordings": int(len(ours)),
        }
    )
    (DATA / "summary.json").write_text(json.dumps(counts, indent=2, default=int))
    print(json.dumps(counts, indent=2, default=int), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-manifest", action="store_true")
    args = ap.parse_args()
    if args.export_manifest:
        export_manifest()
    else:
        build_aligned()


if __name__ == "__main__":
    main()
