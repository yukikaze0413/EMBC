# TRACE — Cross-Modal Subject-Adaptive Forward Encoding for Shortcut-Resistant Reading-EEG Sentence Identification

Official experiment codebase for **TRACE** evaluated on the complete **ZuCo 1.0 + 2.0** natural-reading EEG corpus (1,534 canonical sentences across SR/NR/TSR, 30 readers; 1,227 development / 307 locked test sentences with 303 scorable sentences and 5,125 test recordings).

## Method Overview

TRACE scores each length- and corpus-matched candidate sentence $c$ by aligning word-level EEG responses with a shared neural text representation through a strictly linear-in-EEG, subject-adaptive forward model:

1. **Multi-Stream Word-Level EEG Representations** (zero gaze-likelihood inputs; eye tracking used solely for word fixation segmentation):
   - **Joint 576-d** (`FRP` 256 PCs + `Band_TRT` 192 PCs + `Band_FFD` 128 PCs, per-subject z-scored) with 3-word (`w=3`) and 5-word (`w=5`) context windows.
   - **Recording-Centred Band 64-d** (`Band_TRT` 64 PCs) for session-drift robustness.
2. **Shared Contextual Text Encoder (Stages 1–2)**:
   - 3-block `ResMLP` over 15-d word features (orthographic/lexical surface features + Qwen2.5-7B surprisal & entropy) and pooled contextual windows, trained end-to-end with **word-centred InfoNCE** under exact same-length candidate pools.
3. **Closed-Form Subject Adaptation (Stage 3)**:
   - Block-wise within-recording ridge residuals $D_u$ and empirical-Bayes precision whitening $P_u$ shrinking each reader toward the population prior $(W_0, P_0)$, enabling both zero-shot (`k=0`) and few-shot unseen-reader transfer.
4. **Shortcut-Resistant Word-Centred Scoring**:
   - Every recording centres its projected EEG scores across fixated words ($\tilde{a}_{u,i} = a_{u,i} - \bar{a}_u$), algebraically cancelling recording-level baseline drift and session offsets.

## Repository Layout

```text
.
├── assets/
│   └── zuco_chanpos.csv              # 105-channel ZuCo sensor coordinates
├── e2t/                              # Core data, feature, decoding, and metric library
│   ├── io_zuco.py                    # ZuCo 1.0 (.mat) / 2.0 (.hdf5) reader & FRP extraction
│   ├── corpus.py                     # Canonical sentence normalization & near-duplicate keys
│   ├── features.py                   # Word-level text & nuisance feature tables
│   ├── models.py                     # Linear-Gaussian forward model primitives
│   ├── decode.py                     # Pool construction, signal matrices, and control helpers
│   ├── baselines.py                  # Candidate-centred LOO scoring & donor matching (GLIM)
│   └── metrics.py                    # Normalized rank accuracy (NRA), Top-1, bootstrap utils
├── scripts/                          # Shared pipeline & GLIM driver utilities
│   ├── build_words.py                # Word-level EEG/FRP extraction (SR/NR)
│   ├── text_features.py              # Qwen2.5-7B surprisal, entropy & hidden-state extraction
│   ├── prepare.py                    # Cached recording-word table & signal arrays
│   ├── crossed_bootstrap.py          # 4,000-replicate crossed sentence × reader bootstrap
│   ├── fusion_dev.py                 # Cross-fitted non-negative stream fusion
│   ├── glim_build_data.py            # Official GLIM sentence-level EEG preprocessing
│   └── glim_run.py                   # Official GLIM training & retrieval driver
├── experiments/                      # TRACE training, evaluation, baseline & audit entry points
│   ├── trace_core.py                 # Shared Fold4, ResEnc, train_res, scoring & text inputs
│   ├── build_words_tsr.py            # ZuCo TSR word extraction
│   ├── make_registry_all.py          # Canonical 1,534-sentence registry & frozen dev/test split
│   ├── dev_v2_cv.py                  # 5-fold development CV & 3-stream weight selection
│   ├── test_v2.py                    # Locked test-set evaluation (TRACE 3-stream + ablations)
│   ├── glim_build_data_zuco.py       # Full ZuCo sentence-level EEG preparation for GLIM
│   ├── glim_zuco.py                  # Official GLIM training & locked test scoring
│   ├── compare_glim_v2.py            # Paired TRACE vs. GLIM crossed-bootstrap comparison
│   ├── e2t_build_data_zuco.py        # Official Wang & Ji (2022) EEG-To-Text full-ZuCo prep
│   ├── e2t_zuco.py                   # Official BrainTranslator training & locked test scoring
│   ├── compare_all_baselines.py      # 3-way TRACE vs. GLIM vs. EEG-To-Text comparison
│   ├── loso_v2.py                    # 30-reader leave-one-subject-out (k = 0..all) transfer
│   ├── duration_v2.py                # Fixation-duration residualisation controls
│   ├── noise_v2.py                   # Pure-noise controls (zero, Gauss infer, Gauss retrain)
│   ├── opt_noeye.py                  # Eye-tracking-free unsegmented raw EEG dev probe
│   ├── oculomotor_decomp_v2.py       # 7-arm oculomotor/EOG/position decomp + causal LOSO k=0
│   ├── stress_test_v2.py             # 8-arm adversarial stress test (context orth, edge-pad)
│   ├── length_bias_trace.py          # Length-stratified & ±5-char matched subpool audit
│   └── length_bias_glim.py           # GLIM length-matched vs. full-window Gaussian noise audit
└── tests/
    └── test_core.py                  # Synthetic unit tests (no ZuCo data required)
```

## Environments

- **Primary TRACE environment** (`hsb-eeg2text`): Python 3.10, PyTorch 2.5+, NumPy, SciPy, Pandas, scikit-learn, `transformers`, `spaCy` (`en_core_web_sm`), `wordfreq`.
- **GLIM comparison environment** (`external/venv_glim`): isolated environment matching official [GLIM](https://github.com/CNC-Lab/GLIM) dependencies (`lightning`, `transformers`, local `flan-t5-large` snapshot).
- **EEG-To-Text comparison environment** (`external/venv_e2t`): isolated environment matching official [EEG-To-Text](https://github.com/MikeWangWZHL/EEG-To-Text) dependencies (`transformers`, `h5py`, local `facebook/bart-large` snapshot).

## Reproducing the Experiments

### 0. Unit Tests (no data required)
```bash
pytest -q tests/test_core.py
```

### 1. Data Preparation (requires local ZuCo 1.0/2.0 & Qwen2.5-7B-Instruct)
```bash
python scripts/build_words.py
python experiments/build_words_tsr.py
python experiments/make_registry_all.py
python scripts/text_features.py --model /path/to/Qwen2.5-7B-Instruct
python scripts/prepare.py
```

### 2. TRACE Development CV & Locked Test Evaluation
```bash
python experiments/dev_v2_cv.py        # 5-fold CV & stream fusion weights
python experiments/test_v2.py          # Locked test evaluation (303 sents, 5,125 recs)
```

### 3. Official GLIM & EEG-To-Text (BrainTranslator) Baseline Comparisons
```bash
# Official GLIM
python experiments/glim_build_data_zuco.py
external/venv_glim/bin/python experiments/glim_zuco.py
python experiments/compare_glim_v2.py

# Official Wang & Ji (AAAI 2022) EEG-To-Text (BrainTranslator)
python experiments/e2t_build_data_zuco.py --export-manifest
external/venv_e2t/bin/python experiments/e2t_build_data_zuco.py
external/venv_e2t/bin/python experiments/e2t_zuco.py --epochs 30 --skip-gen
python experiments/compare_all_baselines.py
```

### 4. Generalization, Shortcut & Length-Bias Audits
```bash
python experiments/loso_v2.py                 # 30-reader LOSO calibration curve
python experiments/noise_v2.py                # Zero / Gauss-infer / Gauss-retrain controls
python experiments/duration_v2.py             # Duration-residualised controls
python experiments/oculomotor_decomp_v2.py    # 7-arm oculomotor decomp + causal LOSO k=0
python experiments/stress_test_v2.py          # Surface vs. context orth & edge-pad detrend
python experiments/length_bias_trace.py       # Length-stratified & char-matched subpools
external/venv_glim/bin/python experiments/length_bias_glim.py  # GLIM length-matched noise
```

## Notes on Data & External Models

Raw ZuCo EEG datasets, derived binary caches (`experiments/data/`), training outputs (`experiments/runs/`), and pretrained LLM/T5 checkpoints (`external/`) are excluded via `.gitignore`.
