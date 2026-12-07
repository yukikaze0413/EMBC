"""Baseline decoders evaluated under the TRACE protocol (POSTHOC_PROTOCOL C1/C2).

Both receive the same per-word EEG information as TRACE (ZuCo 840-d TRT band power + 128 FRP
principal components, subject-z-scored on training rows) as the conventional sequence of fixated
words. C1 = contrastive retrieval against frozen sentence embeddings (GLIM / Brain-CLIPLM-style
retrieval). C2 = EEG-To-Text (Wang & Ji 2022 style) with a BART decoder; candidates are scored by
their conditional log-likelihood and free generation is decoded without teacher forcing.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decode import make_pools, _seed

DEV = "cuda"


# ----------------------------------------------------------------------------- data
@dataclass
class SeqData:
    feats: np.ndarray            # [n_ok_rows, F] float32
    recs: pd.DataFrame           # one row per recording: rec, subject, subj_idx, sid, stratum, n_words, file, sent_idx, idx (list of feat rows)
    rec_index: dict = None       # rec -> list of feat rows


def build_sequences(words: pd.DataFrame, arrays: dict, train_sids, n_pcs: int = 128) -> SeqData:
    """Per-word features for fixated words with FRP and finite band power; train-only fits."""
    ok = words["eeg_ok"].to_numpy() & np.isfinite(
        arrays["band_trt"][words["row"].to_numpy()].astype(np.float32)).all(1)
    w = words[ok].sort_values(["file", "sent_idx", "word_pos"]).reset_index(drop=True)
    rows = w["row"].to_numpy()
    tr = w["sid"].isin(set(map(int, train_sids))).to_numpy()
    subj_codes = {s: i for i, s in enumerate(sorted(words["subject"].unique()))}
    subj = w["subject"].map(subj_codes).to_numpy()
    band = np.log(np.clip(arrays["band_trt"][rows].astype(np.float32), 1e-4, None))
    frp = arrays["frp"][rows].reshape(len(rows), -1).astype(np.float32)
    mu = frp[tr].mean(0)
    _, _, vt = np.linalg.svd(frp[tr][:: max(1, tr.sum() // 30000)] - mu, full_matrices=False)
    frp = (frp - mu) @ vt[:n_pcs].T
    X = np.concatenate([band, frp], 1).astype(np.float32)
    for s in np.unique(subj):
        m = subj == s
        t = m & tr
        X[m] = (X[m] - X[t].mean(0)) / (X[t].std(0) + 1e-6)
    w["feat"] = np.arange(len(w))
    w["subj_idx"] = subj
    recs = w.groupby("rec", sort=True).agg(
        subject=("subject", "first"), subj_idx=("subj_idx", "first"), sid=("sid", "first"),
        stratum=("stratum", "first"), n_words=("n_words", "first"), file=("file", "first"),
        sent_idx=("sent_idx", "first"), idx=("feat", list)).reset_index()
    return SeqData(X, recs, dict(zip(recs["rec"], recs["idx"])))


def batch_tensor(data: SeqData, recs: pd.DataFrame, noise: bool, donor_map=None):
    """Pad sequences of word features; `noise` replaces values by N(0,1) with the same shape."""
    seqs = []
    for r in recs.itertuples():
        src = donor_map.get(r.rec, r.rec) if donor_map else r.rec
        idx = data.rec_index[src]
        x = data.feats[idx]
        if noise:
            x = np.random.default_rng(_seed(src)).standard_normal(x.shape).astype(np.float32)
        seqs.append(x)
    L = max(len(s) for s in seqs)
    X = np.zeros((len(seqs), L, data.feats.shape[1]), np.float32)
    M = np.zeros((len(seqs), L), bool)
    for i, s in enumerate(seqs):
        X[i, : len(s)] = s
        M[i, : len(s)] = True
    return torch.from_numpy(X).to(DEV), torch.from_numpy(M).to(DEV)


class EEGEncoder(nn.Module):
    def __init__(self, f_in: int, d: int, n_subj: int, layers: int = 2, heads: int = 4, max_len: int = 80):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(f_in, d), nn.LayerNorm(d), nn.Dropout(0.1))
        self.pos = nn.Embedding(max_len, d)
        self.subj = nn.Embedding(n_subj, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)

    def forward(self, X, M, subj):
        pos = torch.arange(X.shape[1], device=X.device)
        h = self.inp(X) + self.pos(pos)[None] + self.subj(subj)[:, None]
        return self.enc(h, src_key_padding_mask=~M)


# ----------------------------------------------------------------------------- C1
class ContrastiveRetriever(nn.Module):
    def __init__(self, f_in, n_subj, d=256, d_text=768):
        super().__init__()
        self.enc = EEGEncoder(f_in, d, n_subj)
        self.head = nn.Linear(d, d_text)
        self.text_head = nn.Linear(d_text, d_text)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))

    def eeg(self, X, M, subj):
        h = self.enc(X, M, subj)
        h = (h * M[..., None]).sum(1) / M.sum(1, keepdim=True).clamp(min=1)
        return F.normalize(self.head(h), dim=-1)

    def text(self, T):
        return F.normalize(self.text_head(T), dim=-1)


def train_contrastive(data, recs_tr, text_emb, n_subj, epochs, noise, seed=0, val=None, log=print):
    torch.manual_seed(seed)
    model = ContrastiveRetriever(data.feats.shape[1], n_subj).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-2)
    T_all = torch.from_numpy(text_emb).to(DEV)
    rng = np.random.default_rng(seed)
    history = []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(recs_tr))
        for b in range(0, len(order), 64):
            rb = recs_tr.iloc[order[b:b + 64]]
            X, M = batch_tensor(data, rb, noise)
            subj = torch.from_numpy(rb["subj_idx"].to_numpy()).to(DEV)
            sids = rb["sid"].to_numpy()
            uniq, lab = np.unique(sids, return_inverse=True)
            e = model.eeg(X, M, subj)
            t = model.text(T_all[torch.from_numpy(uniq).to(DEV)])
            loss = F.cross_entropy(model.logit_scale.exp().clamp(max=100) * e @ t.T,
                                   torch.from_numpy(lab).to(DEV))
            opt.zero_grad(); loss.backward(); opt.step()
        if val is not None:
            nra = val(model)
            history.append(nra)
            log(f"    C1 epoch {ep + 1} val nra {nra:.4f}")
    return model, history


@torch.no_grad()
def score_contrastive(model, data, recs, text_emb, pools, noise, donor_map=None):
    model.eval()
    T = model.text(torch.from_numpy(text_emb).to(DEV)).cpu().numpy()
    out = {}
    for b in range(0, len(recs), 256):
        rb = recs.iloc[b:b + 256]
        X, M = batch_tensor(data, rb, noise, donor_map)
        e = model.eeg(X, M, torch.from_numpy(rb["subj_idx"].to_numpy()).to(DEV)).cpu().numpy()
        for r, v in zip(rb.itertuples(), e):
            out[r.rec] = T[pools[r.sid]] @ v
    return out


# ----------------------------------------------------------------------------- C2
class EEGBart(nn.Module):
    def __init__(self, bart, f_in, n_subj):
        super().__init__()
        self.bart = bart
        d = bart.config.d_model
        self.pre = EEGEncoder(f_in, d, n_subj, layers=2, heads=8)

    def encode(self, X, M, subj):
        return self.bart.model.encoder(inputs_embeds=self.pre(X, M, subj), attention_mask=M.long())


def train_bart(data, recs_tr, sent_text, tok, bart_dir, n_subj, epochs, noise, seed=0, val=None, log=print):
    from transformers import BartForConditionalGeneration
    torch.manual_seed(seed)
    bart = BartForConditionalGeneration.from_pretrained(bart_dir, local_files_only=True)
    model = EEGBart(bart, data.feats.shape[1], n_subj).to(DEV)
    opt = torch.optim.AdamW([{"params": model.pre.parameters(), "lr": 1e-4},
                             {"params": model.bart.parameters(), "lr": 2e-5}], weight_decay=1e-2)
    rng = np.random.default_rng(seed)
    history = []
    for ep in range(epochs):
        model.train()
        order = rng.permutation(len(recs_tr))
        for b in range(0, len(order), 32):
            rb = recs_tr.iloc[order[b:b + 32]]
            X, M = batch_tensor(data, rb, noise)
            subj = torch.from_numpy(rb["subj_idx"].to_numpy()).to(DEV)
            lab = tok([sent_text[s] for s in rb["sid"]], return_tensors="pt", padding=True,
                      truncation=True, max_length=96).input_ids.to(DEV)
            lab[lab == tok.pad_token_id] = -100
            enc = model.encode(X, M, subj)
            loss = model.bart(encoder_outputs=enc, attention_mask=M.long(), labels=lab).loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if val is not None:
            nra = val(model)
            history.append(nra)
            log(f"    C2 epoch {ep + 1} val nra {nra:.4f}")
    return model, history


@torch.no_grad()
def score_bart(model, data, recs, sent_text, tok, pools, noise, donor_map=None, chunk=4):
    """Sum of token log-probabilities of each candidate given the EEG (candidate scoring)."""
    model.eval()
    cand_ids = {}
    out = {}
    for b in range(0, len(recs), chunk):
        rb = recs.iloc[b:b + chunk]
        X, M = batch_tensor(data, rb, noise, donor_map)
        enc = model.encode(X, M, torch.from_numpy(rb["subj_idx"].to_numpy()).to(DEV)).last_hidden_state
        reps, mask_rep, texts, owners = [], [], [], []
        for i, r in enumerate(rb.itertuples()):
            for c in pools[r.sid]:
                reps.append(i); texts.append(sent_text[c]); owners.append(r.rec)
        lab = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=96).input_ids.to(DEV)
        idx = torch.tensor(reps, device=DEV)
        from transformers.modeling_outputs import BaseModelOutput
        logits = model.bart(encoder_outputs=BaseModelOutput(last_hidden_state=enc[idx]),
                            attention_mask=M[idx].long(), labels=lab).logits
        lp = torch.log_softmax(logits.float(), -1).gather(2, lab.clamp(min=0)[..., None])[..., 0]
        lp = (lp * (lab != tok.pad_token_id)).sum(1).cpu().numpy()
        k = 0
        for r in rb.itertuples():
            n = len(pools[r.sid])
            out[r.rec] = lp[k:k + n]
            k += n
    return out


@torch.no_grad()
def generate_bart(model, data, recs, tok, noise, donor_map=None, beams=4):
    model.eval()
    out = {}
    for b in range(0, len(recs), 32):
        rb = recs.iloc[b:b + 32]
        X, M = batch_tensor(data, rb, noise, donor_map)
        enc = model.encode(X, M, torch.from_numpy(rb["subj_idx"].to_numpy()).to(DEV))
        gen = model.bart.generate(encoder_outputs=enc, attention_mask=M.long(), num_beams=beams,
                                  max_new_tokens=64)
        for r, g in zip(rb.itertuples(), tok.batch_decode(gen, skip_special_tokens=True)):
            out[r.rec] = g.strip()
    return out


# ----------------------------------------------------------------------------- shared
def donors_for(recs: pd.DataFrame) -> dict:
    """Same subject, stratum and length, different sentence, within the given recordings."""
    out = {}
    for _, g in recs.groupby(["subject", "stratum", "n_words"]):
        for r in g.itertuples():
            c = g[g["sid"] != r.sid]["rec"].tolist()
            if c:
                out[r.rec] = c[np.random.default_rng(_seed(r.rec)).integers(len(c))]
    return out


def center_by_candidate(scores: dict, recs: pd.DataFrame, pools) -> dict:
    """Subtract, for every candidate sentence, its mean score over evaluation recordings of OTHER
    sentences (removes candidate familiarity / hubness, e.g. memorised training sentences).

    NOTE (POSTHOC_PROTOCOL addendum 5.2): this is NOT label-free - deciding which recordings are
    "of other sentences" uses each evaluation recording's true sentence. Legitimate for epoch
    selection on development folds; for test-set reporting use `center_loo` (label-free)."""
    sums, cnts = {}, {}
    for r in recs.itertuples():
        if r.rec not in scores:
            continue
        for c, v in zip(pools[r.sid], scores[r.rec]):
            if c != r.sid:
                sums[c] = sums.get(c, 0.0) + float(v)
                cnts[c] = cnts.get(c, 0) + 1
    out = {}
    for r in recs.itertuples():
        if r.rec in scores:
            mu = np.array([sums.get(c, 0.0) / max(cnts.get(c, 0), 1) for c in pools[r.sid]])
            out[r.rec] = scores[r.rec] - mu
    return out


def center_loo(scores: dict, recs: pd.DataFrame, pools) -> dict:
    """Label-free candidate centring (addendum 5.2, variant V3): subtract, for every candidate c,
    its mean score over all OTHER evaluation recordings whose pool contains c (leave-one-recording-
    out). Uses no information about which sentence any recording read."""
    sums, cnts = {}, {}
    for r in recs.itertuples():
        if r.rec not in scores:
            continue
        for c, v in zip(pools[r.sid], scores[r.rec]):
            sums[c] = sums.get(c, 0.0) + float(v)
            cnts[c] = cnts.get(c, 0) + 1
    out = {}
    for r in recs.itertuples():
        if r.rec in scores:
            s = np.asarray(scores[r.rec], float)
            mu = np.array([(sums[c] - v) / (cnts[c] - 1) if cnts[c] > 1 else 0.0
                           for c, v in zip(pools[r.sid], s)])
            out[r.rec] = s - mu
    return out


def nra_of(scores: dict, recs: pd.DataFrame, pools, center: bool = True) -> float:
    if center:
        scores = center_by_candidate(scores, recs, pools)
    vals = []
    for r in recs.itertuples():
        pool = pools[r.sid]
        if len(pool) < 2 or r.rec not in scores:
            continue
        s = scores[r.rec]
        t = s[int(np.flatnonzero(pool == r.sid)[0])]
        rank = 1 + (s > t).sum() + ((s == t).sum() - 1) / 2
        vals.append((r.sid, (len(s) - rank) / (len(s) - 1)))
    v = pd.DataFrame(vals, columns=["sid", "nra"]).groupby("sid")["nra"].mean()
    return float(v.mean())
