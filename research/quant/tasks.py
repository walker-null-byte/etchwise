"""Zero-shot multiple-choice accuracy with lm-evaluation-harness (v0.4) prompt formats and metrics, scored by our own
loglikelihood code (no lm_eval dependency, works with the layer-by-layer models of big.py).

Tasks (same data, splits, prompts, target delimiter and metrics as lm_eval's task YAMLs):
  arc_easy / arc_challenge  allenai/ai2_arc test       "Question: {question}\\nAnswer:" + " {choice}"    acc, acc_norm
  hellaswag                 Rowan/hellaswag validation  preprocessed "{activity}: {ctx_a} {Ctx_b}" + " {ending}" acc, acc_norm
  piqa                      baber/piqa validation       "Question: {goal}\\nAnswer:" + " {sol}"           acc, acc_norm
  winogrande                allenai/winogrande xl val.  partial scoring: ctx = sentence[:_] + option, cont = " " + rest  acc
acc_norm divides the summed loglikelihood by the character length of the choice (lm_eval's acc_norm).
Context / continuation are tokenized as in lm_eval's HFLM._encode_pair (trailing context spaces move to the
continuation; continuation tokens = tokens(context + continuation)[len(tokens(context)):]); no BOS is added.
Stderr = sqrt(p (1 - p) / (n - 1)) as in lm_eval.  ``limits[task] = n`` evaluates a fixed random subset of n documents
(numpy seed 1234, identical for every method, so differences between methods are paired).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import torch

TASKS = ["arc_easy", "arc_challenge", "hellaswag", "piqa", "winogrande"]
SRC = {"arc_easy": ("allenai/ai2_arc", "ARC-Easy/test-00000-of-00001.parquet"),
       "arc_challenge": ("allenai/ai2_arc", "ARC-Challenge/test-00000-of-00001.parquet"),
       "hellaswag": ("Rowan/hellaswag", "data/validation-00000-of-00001.parquet"),
       "piqa": ("baber/piqa", "piqa_validation.parquet"),
       "winogrande": ("allenai/winogrande", "winogrande_xl/validation-00000-of-00001.parquet")}


def _load(task: str) -> pd.DataFrame:
    from huggingface_hub import hf_hub_download
    repo, f = SRC[task]
    return pd.read_parquet(hf_hub_download(repo, f, repo_type="dataset"))


def _hs_pre(text: str) -> str:
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    return text.replace("  ", " ")


def docs(task: str) -> list:
    """-> list of (contexts [one per choice], continuations [one per choice], gold, choice strings for acc_norm)."""
    df = _load(task)
    out = []
    for d in df.to_dict("records"):
        if task.startswith("arc"):
            labels = list(d["choices"]["label"])
            texts = list(d["choices"]["text"])
            ctx = f"Question: {d['question']}\nAnswer:"
            out.append(([ctx] * len(texts), [" " + t for t in texts], labels.index(d["answerKey"]), texts))
        elif task == "hellaswag":
            ctx = d["ctx_a"] + " " + d["ctx_b"].capitalize()
            q = _hs_pre(d["activity_label"] + ": " + ctx)
            ch = [_hs_pre(e) for e in d["endings"]]
            out.append(([q] * len(ch), [" " + c for c in ch], int(d["label"]), ch))
        elif task == "piqa":
            ctx = f"Question: {d['goal']}\nAnswer:"
            ch = [d["sol1"], d["sol2"]]
            out.append(([ctx] * 2, [" " + c for c in ch], int(d["label"]), ch))
        elif task == "winogrande":
            i = d["sentence"].index("_")
            cont = " " + d["sentence"][i + 1:].strip()
            ctxs = [d["sentence"][:i] + d["option1"], d["sentence"][:i] + d["option2"]]
            out.append((ctxs, [cont, cont], {"1": 0, "2": 1}[d["answer"]], None))
        else:
            raise ValueError(task)
    return out


def encode_pair(tok, context: str, continuation: str):
    n_sp = len(context) - len(context.rstrip())
    if n_sp:
        continuation = context[-n_sp:] + continuation
        context = context[:-n_sp]
    whole = tok(context + continuation, add_special_tokens=False).input_ids
    ctx = tok(context, add_special_tokens=False).input_ids
    return ctx, whole[len(ctx):]


def _stderr(x):
    x = np.asarray(x, dtype=np.float64)
    return float(np.sqrt(x.var(ddof=1) / len(x))) if len(x) > 1 else 0.0


def evaluate(scorer, model_name: str, tasks: list, limits: dict | None = None, max_len: int = 2048) -> dict:
    """scorer(list of (ctx_ids, cont_ids)) -> list of summed continuation log-probs."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    res = {}
    for task in tasks:
        ds = docs(task)
        n_all = len(ds)
        lim = (limits or {}).get(task)
        if lim and lim < n_all:
            pick = np.sort(np.random.default_rng(1234).choice(n_all, lim, replace=False))
            ds = [ds[i] for i in pick]
        reqs, owner = [], []
        for k, (ctxs, conts, gold, ch) in enumerate(ds):
            for c, x in zip(ctxs, conts):
                a, b = encode_pair(tok, c, x)
                whole = (a + b)[-(max_len + 1):]
                reqs.append((whole[:len(whole) - len(b)], b))
                owner.append(k)
        lls = np.asarray(scorer(reqs), dtype=np.float64)
        acc, accn, pos = [], [], 0
        for ctxs, conts, gold, ch in ds:
            ll = lls[pos:pos + len(conts)]
            pos += len(conts)
            acc.append(float(np.argmax(ll) == gold))
            if ch is not None:
                accn.append(float(np.argmax(ll / np.array([len(c) for c in ch], dtype=np.float64)) == gold))
        r = {"n": len(ds), "n_total": n_all, "acc": float(np.mean(acc)), "acc_stderr": _stderr(acc),
             "correct": [int(v) for v in acc]}
        if accn:
            r.update(acc_norm=float(np.mean(accn)), acc_norm_stderr=_stderr(accn), correct_norm=[int(v) for v in accn])
        res[task] = r
        print(f"   {task}: acc={r['acc']:.4f}" + (f" acc_norm={r['acc_norm']:.4f}" if accn else "")
              + f" (n={len(ds)})", flush=True)
    return res


def _batches(reqs, tok_budget: int):
    """Indices sorted by length (longest first), grouped so that n * max_len <= tok_budget."""
    order = sorted(range(len(reqs)), key=lambda i: -(len(reqs[i][0]) + len(reqs[i][1])))
    i = 0
    while i < len(order):
        L = len(reqs[order[i]][0]) + len(reqs[order[i]][1]) - 1
        n = max(1, tok_budget // max(L, 1))
        yield order[i:i + n], L
        i += n


@torch.no_grad()
def score_hidden(head_fn, hidden, reqs, idx, L, dev):
    """hidden [n, L, d] (final-norm output) for requests idx -> summed log-prob of each continuation."""
    rows, cols, tgt, seg = [], [], [], []
    for j, i in enumerate(idx):
        a, b = reqs[i]
        for t in range(len(b)):
            rows.append(j)
            cols.append(len(a) - 1 + t)
            tgt.append(b[t])
            seg.append(j)
    rows, cols = torch.tensor(rows, device=dev), torch.tensor(cols, device=dev)
    tgt, seg = torch.tensor(tgt, device=dev), torch.tensor(seg, device=dev)
    out = torch.zeros(len(idx), dtype=torch.float64, device=dev)
    for a in range(0, len(rows), 512):
        h = hidden[rows[a:a + 512], cols[a:a + 512]]
        lp = torch.log_softmax(head_fn(h).float(), -1)
        out.index_add_(0, seg[a:a + 512], lp.gather(1, tgt[a:a + 512, None])[:, 0].double())
    return out.cpu().tolist()


def pad_batch(reqs, idx, L, dev):
    x = torch.zeros(len(idx), L, dtype=torch.long)
    for j, i in enumerate(idx):
        a, b = reqs[i]
        s = (a + b)[:-1]
        x[j, :len(s)] = torch.tensor(s)
    return x.to(dev)  # right padding: causal attention keeps the real positions unaffected


def full_model_scorer(model, dev="cuda", tok_budget: int = 16384):
    """Whole model on the GPU."""
    head = model.get_output_embeddings()

    @torch.no_grad()
    def scorer(reqs):
        out = [0.0] * len(reqs)
        for idx, L in _batches(reqs, tok_budget):
            h = model.model(input_ids=pad_batch(reqs, idx, L, dev)).last_hidden_state
            for i, v in zip(idx, score_hidden(head, h, reqs, idx, L, dev)):
                out[i] = v
        return out
    return scorer
