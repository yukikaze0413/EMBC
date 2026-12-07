"""Stage 3: candidate-side text features from an LLM (no EEG involved).

For every registry sentence, the displayed ZuCo word list is joined with spaces and scored by
a causal LM. Per word: surprisal (bits, summed over its tokens), entropy of the predictive
distribution at word onset (bits), letter count, Zipf frequency, coarse POS/content flag,
clause-final punctuation, and mean hidden states (two layers) over the word's tokens.
Per sentence: total log2-probability (the language-model prior).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from wordfreq import zipf_frequency

CONTENT_POS = {"NOUN", "VERB", "ADJ", "ADV", "PROPN", "NUM"}
LN2 = float(np.log(2.0))


def clean(word: str) -> str:
    return re.sub(r"[^\w'-]+", "", word).lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", type=Path, default=Path("data/registry/sentences.csv"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--layers", type=int, nargs="+", default=[12, 20])
    ap.add_argument("--out", type=Path, default=Path("data/textfeat/qwen25_7b.npz"))
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite {args.out}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(args.registry)
    import spacy
    from spacy.tokens import Doc
    nlp = spacy.load("en_core_web_sm")

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 local_files_only=True).cuda().eval()
    bos = tok.convert_tokens_to_ids("<|endoftext|>")
    print(f"loaded {args.model} in {time.time() - t0:.0f}s; bos={bos}", flush=True)

    cols = {k: [] for k in ("sent", "pos", "length", "zipf", "surp", "ent", "content", "punct",
                            "n_tokens")}
    hidden = {l: [] for l in args.layers}
    sent_logprob = np.zeros(len(reg))
    for si, row in reg.iterrows():
        words = json.loads(row["words_json"])
        text = " ".join(words)
        enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = [bos] + enc["input_ids"]
        offsets = [(-1, -1)] + enc["offset_mapping"]
        with torch.no_grad():
            out = model(torch.tensor([ids], device="cuda"), output_hidden_states=True)
        logp = torch.log_softmax(out.logits[0].float(), dim=-1)            # [T, V]
        tgt = torch.tensor(ids[1:], device="cuda")
        tok_surp = (-logp[:-1].gather(1, tgt[:, None])[:, 0] / LN2).cpu().numpy()  # token j+1
        ent = (-(logp.exp() * logp).sum(-1) / LN2).cpu().numpy()            # predicting next
        hs = {l: out.hidden_states[l][0].float().cpu().numpy() for l in args.layers}
        # word char spans in `text`
        spans, cur = [], 0
        for w in words:
            a = text.index(w, cur)
            spans.append((a, a + len(w)))
            cur = a + len(w)
        tok_word = []
        for (a, b) in offsets[1:]:
            first = a
            while first < b and text[first] == " ":
                first += 1
            wi = next((i for i, (x, y) in enumerate(spans) if x <= first < y), -1)
            tok_word.append(wi)
        tok_word = np.asarray(tok_word)
        doc = Doc(nlp.vocab, words=[w if w else "_" for w in words])
        for _, proc in nlp.pipeline:
            doc = proc(doc)
        for wi, w in enumerate(words):
            idx = np.flatnonzero(tok_word == wi)          # positions in ids[1:]
            if idx.size == 0:
                raise RuntimeError(f"no tokens for word {w!r} in {text!r}")
            cols["sent"].append(si)
            cols["pos"].append(wi)
            cols["length"].append(sum(ch.isalnum() for ch in w))
            cw = clean(w)
            cols["zipf"].append(zipf_frequency(cw, "en") if cw else 0.0)
            cols["surp"].append(float(tok_surp[idx].sum()))
            cols["ent"].append(float(ent[idx[0]]))        # distribution that predicted 1st token
            cols["content"].append(doc[wi].pos_ in CONTENT_POS)
            cols["punct"].append(bool(re.search(r"[.,;:!?]$", w)))
            cols["n_tokens"].append(int(idx.size))
            for l in args.layers:
                hidden[l].append(hs[l][idx + 1].mean(0).astype(np.float16))
        sent_logprob[si] = -float(tok_surp.sum())
        if si % 100 == 0:
            print(f"{si}/{len(reg)} {time.time() - t0:.0f}s", flush=True)
    np.savez_compressed(
        args.out, keys=reg["key"].to_numpy(dtype=str), sent_logprob2=sent_logprob,
        **{k: np.asarray(v) for k, v in cols.items()},
        **{f"hidden_L{l}": np.stack(v) for l, v in hidden.items()},
        model=np.asarray(args.model))
    print(f"done {len(cols['sent'])} words in {time.time() - t0:.0f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
