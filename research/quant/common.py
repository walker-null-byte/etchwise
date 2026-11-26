"""Shared plumbing for the weight-quantization study: data, models, Hessians, perplexity, bit accounting."""
from __future__ import annotations

import gc
import glob
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
RESULTS = HERE / "results.json"  # run.py --results overrides

MODELS = {"qwen2.5-0.5b": "Qwen/Qwen2.5-0.5B", "smollm2-360m": "HuggingFaceTB/SmolLM2-360M"}
SEQLEN = 2048
NCAL = 128
SEED = 0
LINEARS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
# which Hessian (input activation) each linear consumes; q/k/v and gate/up share their input
HGROUP = {"self_attn.q_proj": "attn_in", "self_attn.k_proj": "attn_in", "self_attn.v_proj": "attn_in",
          "self_attn.o_proj": "o_in", "mlp.gate_proj": "mlp_in", "mlp.up_proj": "mlp_in",
          "mlp.down_proj": "down_in"}
HOOK = {"attn_in": "self_attn.q_proj", "o_in": "self_attn.o_proj", "mlp_in": "mlp.gate_proj",
        "down_in": "mlp.down_proj"}
DEV = "cuda"


def wikitext(split: str) -> str:
    import pandas as pd
    from huggingface_hub import snapshot_download
    p = snapshot_download("Salesforce/wikitext", repo_type="dataset", allow_patterns=["wikitext-2-raw-v1/*"])
    df = pd.read_parquet(glob.glob(f"{p}/wikitext-2-raw-v1/{split}-*.parquet")[0])
    return "\n\n".join(df["text"])


def c4_validation(n_docs: int = 3000) -> str:
    """First n_docs documents of the C4 'en' validation shard 0, joined with blank lines."""
    import gzip
    from huggingface_hub import hf_hub_download
    p = hf_hub_download("allenai/c4", "en/c4-validation.00000-of-00008.json.gz", repo_type="dataset")
    docs = []
    with gzip.open(p, "rt") as fh:
        for line in fh:
            docs.append(json.loads(line)["text"])
            if len(docs) >= n_docs:
                break
    return "\n\n".join(docs)


def tokens(model_key: str, split: str) -> torch.Tensor:
    """split: 'train' / 'test' (WikiText-2 raw) or 'c4val' (C4 validation, first 128 x 2048 tokens)."""
    f = CACHE / model_key / f"{split}_ids.pt"
    if f.exists():
        return torch.load(f)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODELS[model_key])
    if split == "c4val":
        ids = torch.tensor(tok(c4_validation()).input_ids[:128 * SEQLEN], dtype=torch.long)
    else:
        ids = torch.tensor(tok(wikitext(split)).input_ids, dtype=torch.long)
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ids, f)
    return ids


def hess_dir(model_key: str) -> Path:
    """Hessian cache of the current calibration seed (seed 0 keeps the original 'hess' directory)."""
    return CACHE / model_key / ("hess" if SEED == 0 else f"hess_s{SEED}")


def set_seed(seed: int):
    """Seed of the calibration draw (and, in run.py / big.py, of the Hadamard signs)."""
    global SEED
    SEED = int(seed)


def calib_segments(model_key: str) -> torch.Tensor:
    ids = tokens(model_key, "train")
    g = torch.Generator().manual_seed(SEED)
    starts = torch.randint(0, ids.numel() - SEQLEN - 1, (NCAL,), generator=g)
    return torch.stack([ids[s:s + SEQLEN] for s in starts])


def load_model(model_key: str):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(MODELS[model_key], dtype=torch.bfloat16)
    m.eval()
    m.config.use_cache = False
    return m


def get_mod(layer, name):
    for p in name.split("."):
        layer = getattr(layer, p)
    return layer


@torch.no_grad()
def eval_ppl(model, model_key: str, split: str = "test") -> float:
    """Perplexity over non-overlapping 2048-token chunks (remainder dropped); default WikiText-2 test."""
    ids = tokens(model_key, split)
    n = ids.numel() // SEQLEN
    if os.environ.get("OT_EVAL_CHUNKS"):  # smoke tests only
        n = min(n, int(os.environ["OT_EVAL_CHUNKS"]))
    model.to(DEV)
    nll, cnt = 0.0, 0
    head = model.get_output_embeddings()
    for i in range(n):
        x = ids[i * SEQLEN:(i + 1) * SEQLEN][None].to(DEV)
        h = model.model(input_ids=x).last_hidden_state[0]
        for a in range(0, SEQLEN - 1, 512):
            b = min(a + 512, SEQLEN - 1)
            logits = head(h[a:b]).float()
            nll += torch.nn.functional.cross_entropy(logits, x[0, a + 1:b + 1], reduction="sum").item()
            cnt += b - a
    return float(np.exp(nll / cnt))


@torch.no_grad()
def collect_hessians(model_key: str):
    """H = X^T X / n_tokens for the inputs of every block linear, from the FULL-PRECISION model
    (non-sequential GPTQ: every method sees the same Hessians). Saved per layer to cache/<model>/hess/."""
    out = hess_dir(model_key)
    from transformers import AutoConfig
    L = AutoConfig.from_pretrained(MODELS[model_key]).num_hidden_layers
    if out.exists() and len(list(out.glob("*.pt"))) == L:
        return
    model = load_model(model_key)
    out.mkdir(parents=True, exist_ok=True)
    cal = calib_segments(model_key)
    layers = model.model.layers
    model.model.embed_tokens.to(DEV)
    model.model.rotary_emb.to(DEV)
    layers[0].to(DEV)
    inps = torch.zeros(NCAL, SEQLEN, model.config.hidden_size, dtype=torch.bfloat16, device=DEV)
    cache = {"i": 0, "kw": None}

    class Catcher(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x, **kw):
            inps[cache["i"]] = x[0]
            cache["i"] += 1
            cache["kw"] = kw
            raise ValueError

    layers[0] = Catcher(layers[0])
    for s in cal:
        try:
            model.model(input_ids=s[None].to(DEV))
        except ValueError:
            pass
    layers[0] = layers[0].m
    kw = cache["kw"]
    model.model.embed_tokens.cpu()
    torch.cuda.empty_cache()
    outs = torch.zeros_like(inps)
    for li in range(L):
        layer = layers[li].to(DEV)
        H = {}
        hooks = []
        for g, name in HOOK.items():
            def hook(mod, inp, outp, g=g):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                H[g] = H.get(g, 0) + x.T @ x
            hooks.append(get_mod(layer, name).register_forward_hook(hook))
        for j in range(NCAL):
            outs[j] = layer(inps[j:j + 1], **kw)[0]
        for h in hooks:
            h.remove()
        torch.save({g: (v / (NCAL * SEQLEN)).cpu() for g, v in H.items()}, out / f"layer{li:02d}.pt")
        layers[li].cpu()
        del H
        inps, outs = outs, inps
        torch.cuda.empty_cache()
        print(f"hessians layer {li}", flush=True)


def load_hessians(model_key: str, li: int) -> dict:
    return torch.load(hess_dir(model_key) / f"layer{li:02d}.pt")


# ------------------------------------------------------------------ results
def load_results(path: Path | None = None) -> list:
    path = path or RESULTS
    if path.exists():
        return json.loads(path.read_text())
    return []


def save_result(rec: dict, path: Path | None = None):
    path = path or RESULTS
    res = [r for r in load_results(path) if not (r["model"] == rec["model"] and r["label"] == rec["label"])]
    res.append(rec)
    path.write_text(json.dumps(res, indent=1))


def clear_mem():
    gc.collect()
    torch.cuda.empty_cache()


def now():
    return time.time()
