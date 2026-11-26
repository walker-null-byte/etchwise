"""Scale check on a >= 1 B model with a 4 GB GPU / ~6 GB free RAM: layer-by-layer everything.

    .venv/bin/python research/quant/big.py --configs bf16 nvfp4 "ecsq:alpha=0.55,gptq=1,had=1"
    .venv/bin/python research/quant/big.py --suite main
    .venv/bin/python research/quant/big.py --configs "ecsq:alpha=0.55,gptq=1,had=1,seq=1"   # sequential GPTQ

Differences from run.py (same quantizers / bit accounting, imported from run.py):
* model kept in CPU RAM (bf16); original weights re-read from the safetensors file (mmap), no second copy;
* perplexity computed layer by layer: all sequences' hidden states live on the GPU, one decoder layer at a time is
  moved over, LM-head loss in 512-token chunks;
* calibration: 64 x 2048 tokens of C4 'en' train shard 00000 + 64 x 2048 tokens of WikiText-2 train (seed 0);
* Hessians (from the full-precision model, non-sequential as before) stored compactly: fp32 diagonal + fp16
  lower Cholesky factor of the correlation matrix D^-1/2 H D^-1/2 (fp16 H itself goes indefinite; checked in
  hess_check.json), ~2.4 GB for Qwen2.5-1.5B instead of 9 GB fp32;
* ``seq=1``: sequential GPTQ, Hessians recomputed from the already-quantized prefix (layer by layer, and inside a
  layer qkv -> o -> gate/up -> down), with the full-precision embedding;
* every config is evaluated on WikiText-2 test and on the C4 validation slice (--no-c4 skips it); per-tensor bit
  counts are stored;
* --model picks the checkpoint (qwen2.5-1.5b default; qwen2.5-7b / llama-3.1-8b for the cloud kit), --seed redraws the
  calibration set and Hadamard signs, --a8 / --tasks add hardware-arithmetic and zero-shot evaluations (layer by layer),
  ealpha=... quantizes the LM head (tied embedding) with ECSQ, as in run.py.
Results go to research/quant/results_1p5b.json (or --results).
"""
from __future__ import annotations

import argparse
import glob
import os
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import run as R  # noqa: E402
from opentalas.ecsq import RandomizedHadamard, affine_params, affine_quant, hessian_weighted_error  # noqa: E402

KEY = "qwen2.5-1.5b"
C.MODELS.update({"qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B", "qwen2.5-7b": "Qwen/Qwen2.5-7B",
                 "llama-3.1-8b": "meta-llama/Llama-3.1-8B"})
RESULTS = C.HERE / "results_1p5b.json"
DEV = C.DEV
C4_TRAIN = "en/c4-train.00000-of-01024.json.gz"
CHECK_LAYERS = (0, 2, 26)  # 2 and 26 have the largest down_proj input outliers
N_C4_DOCS = 1500  # random documents drawn from the shard (more than enough for 64 x 2048 tokens)


# ------------------------------------------------------------------ calibration data
def calib_segments(key: str | None = None) -> torch.Tensor:
    """[128, 2048]: rows 0..63 = consecutive 2048-token segments of the '\\n\\n'-joined concatenation of documents
    drawn in random order (numpy seed 0, without replacement) from C4 'en' train shard 00000; rows 64..127 =
    2048-token windows of WikiText-2 train at random starts (torch seed 0)."""
    key = key or KEY
    sfx = f"_s{C.SEED}" if C.SEED else ""
    f = C.CACHE / key / f"calib_mixed{sfx}.pt"
    if f.exists():
        return torch.load(f)
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C.MODELS[key])
    p = hf_hub_download("allenai/c4", C4_TRAIN, repo_type="dataset")
    with gzip.open(p, "rt") as fh:
        n_docs = sum(1 for _ in fh)
    pick = np.random.default_rng(C.SEED).choice(n_docs, N_C4_DOCS, replace=False)
    want = {int(i): k for k, i in enumerate(pick)}
    docs = [None] * N_C4_DOCS
    with gzip.open(p, "rt") as fh:
        for i, line in enumerate(fh):
            if i in want:
                docs[want[i]] = json.loads(line)["text"]
    ids = torch.tensor(tok("\n\n".join(docs)).input_ids, dtype=torch.long)
    half = C.NCAL // 2
    assert ids.numel() >= half * C.SEQLEN, ids.numel()
    c4 = ids[:half * C.SEQLEN].view(half, C.SEQLEN)
    wt = C.tokens(key, "train")
    g = torch.Generator().manual_seed(C.SEED)
    starts = torch.randint(0, wt.numel() - C.SEQLEN - 1, (half,), generator=g)
    wk = torch.stack([wt[s:s + C.SEQLEN] for s in starts])
    cal = torch.cat([c4, wk])
    f.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cal, f)
    (C.CACHE / key / f"calib_mixed{sfx}.json").write_text(json.dumps(
        {"c4_file": C4_TRAIN, "c4_docs_in_shard": n_docs, "c4_docs_drawn": N_C4_DOCS,
         "c4_tokens_available": int(ids.numel()), "wikitext_starts": starts.tolist()}))
    return cal


# ------------------------------------------------------------------ compact Hessians
def pack_h(H: torch.Tensor) -> dict:
    """fp32 diagonal d + fp16 lower Cholesky factor L of the correlation matrix C = D^-1/2 H D^-1/2 (+ jitter*I).
    Storing L instead of C keeps the reconstruction D^1/2 L L^T D^1/2 positive semidefinite: an fp16-rounded C was
    indefinite for several o_proj / down_proj Hessians (rounding errors on outlier channels exceed GPTQ's 1 % damping)."""
    d = torch.diagonal(H).clone()
    s = torch.where(d > 0, d.clamp(min=1e-30).rsqrt(), torch.zeros_like(d))
    n = H.shape[0]
    Cm = H * s[:, None] * s[None, :]
    dead = d <= 0
    Cm[dead, dead] = 1.0
    jit = 0.0
    for nxt in (0.0, 1e-6, 1e-5, 1e-4, 1e-3):
        Cm.diagonal().add_(nxt - jit)  # in place: no second n x n buffer
        jit = nxt
        Lc, info = torch.linalg.cholesky_ex(Cm)
        if info.item() == 0:
            break
        del Lc
    else:
        raise RuntimeError("correlation matrix not factorizable")
    del Cm
    Lh = Lc.half()
    del Lc
    tri = torch.cat([Lh[r, :r + 1] for r in range(n)])
    return {"d": d.cpu(), "L": tri.cpu(), "jitter": jit}


def unpack_h(p: dict, dev=DEV) -> torch.Tensor:
    d = p["d"].to(dev)
    tri = p["L"].to(dev)
    n = d.numel()
    Lm = torch.zeros(n, n, dtype=torch.float32, device=dev)
    off = 0
    for r in range(n):
        Lm[r, :r + 1] = tri[off:off + r + 1]
        off += r + 1
    Lm.mul_(d.clamp(min=0).sqrt()[:, None])
    return Lm @ Lm.T


def load_hessians(li: int, key: str | None = None, dev=DEV) -> dict:
    raw = torch.load(C.hess_dir(key or KEY) / f"layer{li:02d}.pt")
    return {g: unpack_h(p, dev) for g, p in raw.items()}


# ------------------------------------------------------------------ model plumbing
def safetensors_file(key: str | None = None):
    from huggingface_hub import snapshot_download
    from safetensors import safe_open
    p = snapshot_download(C.MODELS[key or KEY], allow_patterns=["*.json", "*.safetensors", "*.txt"])
    files = sorted(glob.glob(f"{p}/*.safetensors"))
    handles = [safe_open(f, "pt") for f in files]
    index = {k: h for h in handles for k in h.keys()}
    return index


def orig_weight(index, li: int, name: str) -> torch.Tensor:
    k = f"model.layers.{li}.{name}.weight"
    return index[k].get_tensor(k)


def restore(model, index):
    for li, layer in enumerate(model.model.layers):
        for name in C.LINEARS:
            C.get_mod(layer, name).weight.data.copy_(orig_weight(index, li, name))
    k = "model.embed_tokens.weight"
    model.get_input_embeddings().weight.data.copy_(index[k].get_tensor(k))
    if not model.config.tie_word_embeddings:
        model.get_output_embeddings().weight.data.copy_(index["lm_head.weight"].get_tensor("lm_head.weight"))


def to_dev(mod) -> dict:
    """Move a module's parameters to the GPU by swapping .data, keeping the CPU tensors (no CPU re-allocation:
    module.to('cpu') allocates fresh host memory each time, which fragmented the heap and pushed the run into swap)."""
    saved = {}
    for n, p in mod.named_parameters():
        saved[n] = p.data
        p.data = p.data.to(DEV, non_blocking=False)
    return saved


def to_host(mod, saved: dict, copy_back: bool = False):
    for n, p in mod.named_parameters():
        if copy_back:
            saved[n].copy_(p.data)
        p.data = saved[n]


def layer_out(layer, x, kw):
    o = layer(x, **kw)
    return o[0] if isinstance(o, tuple) else o


@torch.no_grad()
def capture_kw(model, T: int = C.SEQLEN):
    """Run a dummy T-token batch to the first layer and return the kwargs it receives (rotary, mask, ...)."""
    layers = model.model.layers
    model.model.rotary_emb.to(DEV)
    box = {}

    class Catcher(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
            self.attention_type = getattr(m, "attention_type", "full_attention")

        def forward(self, x, **kw):
            box["kw"] = kw
            raise ValueError

    layers[0] = Catcher(layers[0])
    try:
        model.model(inputs_embeds=torch.zeros(1, T, model.config.hidden_size, dtype=torch.bfloat16, device=DEV))
    except ValueError:
        pass
    layers[0] = layers[0].m
    C.clear_mem()
    return box["kw"]


@torch.no_grad()
def embed(model, ids: torch.Tensor) -> torch.Tensor:
    emb = model.model.embed_tokens
    sv = to_dev(emb)
    h = torch.empty(ids.shape[0], ids.shape[1], model.config.hidden_size, dtype=torch.bfloat16, device=DEV)
    for j in range(ids.shape[0]):
        h[j] = emb(ids[j].to(DEV))
    to_host(emb, sv)
    return h


@torch.no_grad()
def run_layers(model, kw, h):
    """h [n, T, d] on the GPU, in place through every decoder layer (one sequence at a time)."""
    for layer in model.model.layers:
        sv = to_dev(layer)
        for j in range(h.shape[0]):
            h[j] = layer_out(layer, h[j:j + 1], kw)[0]
        to_host(layer, sv)
    return h


@torch.no_grad()
def eval_ppl(model, kw, split: str, key: str | None = None) -> float:
    ids = C.tokens(key or KEY, split)
    n = ids.numel() // C.SEQLEN
    if os.environ.get("OT_EVAL_CHUNKS"):  # smoke tests only
        n = min(n, int(os.environ["OT_EVAL_CHUNKS"]))
    X = ids[:n * C.SEQLEN].view(n, C.SEQLEN)
    h = embed(model, X)
    run_layers(model, kw, h)
    head = model.get_output_embeddings()
    svn, svh = to_dev(model.model.norm), to_dev(head)
    nll, cnt = 0.0, 0
    for j in range(n):
        hn = model.model.norm(h[j:j + 1])[0]
        y = X[j].to(DEV)
        for a in range(0, C.SEQLEN - 1, 512):
            b = min(a + 512, C.SEQLEN - 1)
            logits = head(hn[a:b]).float()
            nll += torch.nn.functional.cross_entropy(logits, y[a + 1:b + 1], reduction="sum").item()
            cnt += b - a
    to_host(head, svh)
    to_host(model.model.norm, svn)
    del h
    C.clear_mem()
    return float(np.exp(nll / cnt))


@torch.no_grad()
def collect_hessians(model, kw, key: str | None = None, check: bool = True):
    key = key or KEY
    out = C.hess_dir(key)
    L = len(model.model.layers)
    if out.exists() and len(list(out.glob("*.pt"))) == L:
        return
    out.mkdir(parents=True, exist_ok=True)
    cal = calib_segments(key)
    inps = embed(model, cal)
    outs = torch.empty_like(inps)
    check_h = {}
    for li, layer in enumerate(model.model.layers):
        sv = to_dev(layer)
        H = {}
        hooks = []
        for g, name in C.HOOK.items():
            def hook(mod, inp, outp, g=g):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                H[g] = H.get(g, 0) + x.T @ x
            hooks.append(C.get_mod(layer, name).register_forward_hook(hook))
        for j in range(C.NCAL):
            outs[j] = layer_out(layer, inps[j:j + 1], kw)[0]
        for h in hooks:
            h.remove()
        H = {g: v / (C.NCAL * C.SEQLEN) for g, v in H.items()}
        if check and li in CHECK_LAYERS:  # keep fp32 Hessians for a precision check of the stored ones
            check_h[li] = {g: v.cpu() for g, v in H.items()}
        packed = {}
        for g in list(H):
            packed[g] = pack_h(H.pop(g))
            C.clear_mem()
        print(f"  jitter {[p['jitter'] for p in packed.values()]}", flush=True) if any(
            p["jitter"] for p in packed.values()) else None
        torch.save(packed, out / f"layer{li:02d}.pt")
        to_host(layer, sv)
        del H, packed
        inps, outs = outs, inps
        C.clear_mem()
        print(f"hessians layer {li}", flush=True)
    del inps, outs
    C.clear_mem()
    # does the stored (fp16 factor) Hessian change GPTQ? same quantizer with the fp32 vs the stored Hessian
    checks = []
    index = safetensors_file(key)
    tests = [{"method": "ecsq", "alpha": 0.55, "gptq": 1, "had": 1},
             {"method": "affine", "bits": 3, "group": 64, "gptq": 1, "had": 0}]
    for li, Hs32 in check_h.items():
        Hst = load_hessians(li, key)
        for g, name in C.HOOK.items():
            Hd = Hs32[g].to(DEV)
            W = orig_weight(index, li, name).to(DEV).float()
            rh = RandomizedHadamard(W.shape[1], seed=R.had_seed(li, g))
            rec = {"layer": li, "group": g, "rel_fro_err": float((Hd - Hst[g]).norm() / Hd.norm())}
            for cfg in tests:
                e = []
                for Hx in (Hd, Hst[g]):
                    try:
                        What, _ = R._q_tensor(W, Hx, cfg, rh if cfg["had"] else None)
                        e.append(hessian_weighted_error(W, What, Hd) / hessian_weighted_error(W, 0 * W, Hd))
                        del What
                    except Exception as ex:  # noqa: BLE001
                        e.append(repr(ex)[:80])
                rec[cfg["method"]] = e
            checks.append(rec)
            print(f"  hess check {rec}", flush=True)
            del Hd, W
        del Hst
        C.clear_mem()
    if checks:
        (C.CACHE / key / f"hess_check{'_s%d' % C.SEED if C.SEED else ''}.json").write_text(json.dumps(checks, indent=1))


# ------------------------------------------------------------------ quantization
def sensitivity_select(index, L: int, cfg):
    """Same rule as run.sensitivity_select: rank by relative Hessian-weighted error of 3-bit RTN (g64; rotated first if
    had=1), 6 bits for the worst until >= 15 % of block weights (never exceeding 20 %)."""
    grp = cfg.get("group", 64)
    scores, sizes = {}, {}
    for li in range(L):
        Hs = load_hessians(li)
        for name in C.LINEARS:
            W = orig_weight(index, li, name).to(DEV).float()
            H = Hs[C.HGROUP[name]]
            rh = R.make_rh(W.shape[1], li, C.HGROUP[name], cfg)
            if rh is not None:
                W, H = rh.apply(W), rh.rotate_hessian(H)
            s, z = affine_params(W, 3, grp)
            Q = affine_quant(W, s, z, 3)
            scores[(li, name)] = hessian_weighted_error(W, Q, H) / hessian_weighted_error(W, 0 * W, H)
            sizes[(li, name)] = W.numel()
        del Hs
        C.clear_mem()
    tot = sum(sizes.values())
    sel, cum = set(), 0
    for k in sorted(scores, key=scores.get, reverse=True):
        if cum >= 0.15 * tot:
            break
        if cum + sizes[k] <= 0.20 * tot:
            sel.add(k)
            cum += sizes[k]
    return sel, cum / tot


def quant_one(li, name, W, H, cfg, rhs, sel, m):
    g = C.HGROUP[name]
    if g not in rhs:
        rhs[g] = R.make_rh(W.shape[1], li, g, cfg)
    bo = (6 if (li, name) in sel else 3) if m == "mix36" else None
    return R.q_tensor(W, H, cfg, rhs[g], bits_override=bo)


@torch.no_grad()
def quantize_parallel(model, index, cfg, sel, tstats):
    """Non-sequential: Hessians from the full-precision model (cached), same for every method."""
    m = cfg["method"]
    for li, layer in enumerate(model.model.layers):
        Hs = load_hessians(li) if cfg.get("gptq") or m not in ("nvfp4", "mxfp4", "fp4") else {}
        rhs = {}
        for name in C.LINEARS:
            W = orig_weight(index, li, name).to(DEV).float()
            What, info = quant_one(li, name, W, Hs.get(C.HGROUP[name]), cfg, rhs, sel, m)
            C.get_mod(layer, name).weight.data.copy_(What.to(torch.bfloat16).cpu())
            tstats.append({"layer": li, "name": name.split(".")[-1], "n": W.numel(), **info})
            del W, What
        del Hs
        C.clear_mem()
        print(f"  quant layer {li}", flush=True)


class _Stop(Exception):
    pass


SEQ_GROUPS = [["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], ["self_attn.o_proj"],
              ["mlp.gate_proj", "mlp.up_proj"], ["mlp.down_proj"]]


@torch.no_grad()
def quantize_sequential(model, index, cfg, kw, sel, tstats):
    """Sequential GPTQ: the Hessian of each group is collected from the model whose earlier layers (and earlier
    groups of the same layer) are already quantized. Full-precision embedding, same mixed calibration set."""
    m = cfg["method"]
    cal = calib_segments()
    inps = embed(model, cal)
    outs = torch.empty(inps.shape, dtype=inps.dtype, pin_memory=True)  # CPU: GPU also holds H + GPTQ buffers
    for li, layer in enumerate(model.model.layers):
        sv = to_dev(layer)
        rhs = {}
        for grp in SEQ_GROUPS:
            Hacc = {}

            def hook(mod, inp):
                x = inp[0].reshape(-1, inp[0].shape[-1]).float()
                Hacc["H"] = Hacc.get("H", 0) + x.T @ x
                raise _Stop  # the rest of the layer is not needed for this group's Hessian
            hk = C.get_mod(layer, grp[0]).register_forward_pre_hook(hook)
            for j in range(C.NCAL):
                try:
                    layer_out(layer, inps[j:j + 1], kw)
                except _Stop:
                    pass
            hk.remove()
            H = Hacc.pop("H") / (C.NCAL * C.SEQLEN)
            for name in grp:
                W = orig_weight(index, li, name).to(DEV).float()
                What, info = quant_one(li, name, W, H, cfg, rhs, sel, m)
                C.get_mod(layer, name).weight.data.copy_(What.to(torch.bfloat16))
                tstats.append({"layer": li, "name": name.split(".")[-1], "n": W.numel(), **info})
                del W, What
            del H
            C.clear_mem()
        for j in range(C.NCAL):
            outs[j].copy_(layer_out(layer, inps[j:j + 1], kw)[0])
        inps.copy_(outs)
        to_host(layer, sv, copy_back=True)
        C.clear_mem()
        print(f"  seq-quant layer {li}", flush=True)
    del inps, outs
    C.clear_mem()


def load_results() -> list:
    return json.loads(RESULTS.read_text()) if RESULTS.exists() else []


def save_result(rec: dict):
    res = [r for r in load_results() if not (r["label"] == rec["label"] and r.get("model", KEY) == rec["model"])]
    res.append(rec)
    RESULTS.write_text(json.dumps(res, indent=1))


def label(cfg):
    return R.label(cfg) + (" seqGPTQ" if cfg.get("seq") else "")


def family(cfg):
    return R.family(cfg) + (" seqGPTQ" if cfg.get("seq") else "")


@torch.no_grad()
def norm_hidden_iter(model, kw, ids):
    """Normed final hidden states of ids [N, T] (layer by layer), one sequence at a time."""
    h = run_layers(model, kw, embed(model, ids))
    svn = to_dev(model.model.norm)
    for j in range(h.shape[0]):
        yield model.model.norm(h[j:j + 1])[0]
    to_host(model.model.norm, svn)
    del h
    C.clear_mem()


def layerwise_scorer(model, tok_budget: int = 16384, chunk_tokens: int = 1 << 18):
    """tasks.py scorer for a model kept in CPU RAM: requests are bucketed by length, a chunk of up to chunk_tokens
    tokens lives on the GPU and goes through the model one decoder layer at a time."""
    import tasks as T
    kws = {}

    def kw_for(L):
        if L not in kws:
            kws[L] = capture_kw(model, L)
        return kws[L]

    @torch.no_grad()
    def scorer(reqs):
        out = [0.0] * len(reqs)
        batches = list(T._batches(reqs, tok_budget))
        groups, cur, tot = [], [], 0
        for bt in batches:
            t = len(bt[0]) * bt[1]
            if cur and tot + t > chunk_tokens:
                groups.append(cur)
                cur, tot = [], 0
            cur.append(bt)
            tot += t
        if cur:
            groups.append(cur)
        emb = model.model.embed_tokens
        for grp in groups:
            grp = [(idx, -(-L // 16) * 16) for idx, L in grp]  # fewer distinct lengths -> fewer captured kwargs
            sv = to_dev(emb)
            hs = [emb(T.pad_batch(reqs, idx, L, DEV)) for idx, L in grp]
            to_host(emb, sv)
            for layer in model.model.layers:
                svl = to_dev(layer)
                for (idx, L), h in zip(grp, hs):
                    h.copy_(layer_out(layer, h, kw_for(L)))
                to_host(layer, svl)
            head = model.get_output_embeddings()
            svn, svh = to_dev(model.model.norm), to_dev(head)
            for (idx, L), h in zip(grp, hs):
                for i, v in zip(idx, T.score_hidden(head, model.model.norm(h), reqs, idx, L, DEV)):
                    out[i] = v
            to_host(head, svh)
            to_host(model.model.norm, svn)
            del hs
            C.clear_mem()
        return out
    return scorer


def run(cfgs: list[dict], key: str | None = None, c4: bool = True, a8: list | None = None,
        tasks: list | None = None, tasks_limit: dict | None = None):
    key = key or KEY
    model = C.load_model(key)
    index = safetensors_file(key)
    kw = capture_kw(model)
    collect_hessians(model, kw, key, check=(C.SEED == 0 and key == "qwen2.5-1.5b"))
    layers = model.model.layers
    L = len(layers)
    n_total = sum(p.numel() for p in model.parameters())
    n_block = sum(C.get_mod(layers[li], n).weight.numel() for li in range(L) for n in C.LINEARS)
    tied = model.config.tie_word_embeddings
    n_emb = model.get_input_embeddings().weight.numel() * (1 if tied else 2)
    Hhead = None
    if any("ealpha" in c for c in cfgs):
        restore(model, index)
        Hhead = R.head_hessian(model, key, lambda: norm_hidden_iter(model, kw, calib_segments(key)))
    for cfg in cfgs:
        t0 = C.now()
        lab = label(cfg)
        print(f"== {key} {lab}", flush=True)
        restore(model, index)
        m = cfg["method"]
        rec = {"model": key, "label": lab, "family": family(cfg), "cfg": cfg, "seed": C.SEED}
        rots = {(li, g): R.make_rh(C.get_mod(layers[li], C.HOOK[g]).weight.shape[1], li, g,
                                   cfg if m != "bf16" else {"had": cfg.get("ahad", 0)})
                for li in range(L) for g in C.HOOK}
        rots[("head",)] = (RandomizedHadamard(model.config.hidden_size, seed=777 + 100003 * C.SEED)
                           if cfg.get("ehad") else None)
        tstats = []
        if m == "bf16":
            block_bits, emb_bits = 16 * n_block, 16 * n_emb
        else:
            sel = set()
            if m == "mix36":
                sel, frac = sensitivity_select(index, L, cfg)
                rec["mix_frac_6bit"] = frac
                rec["mix_selected"] = sorted(f"{li}.{n.split('.')[-1]}" for li, n in sel)
            if cfg.get("seq"):
                quantize_sequential(model, index, cfg, kw, sel, tstats)
            else:
                quantize_parallel(model, index, cfg, sel, tstats)
            block_bits = sum(t["bits"] for t in tstats)
            emb_bits, est = R.quant_embeddings(model, cfg, Hhead, rots[("head",)])
            if est:
                rec["emb_stats"] = est
            rec["emb_bpw"] = emb_bits / n_emb
            if m == "ecsq":
                rec["block_bpw_entropy"] = sum(t["bits_entropy"] for t in tstats) / n_block
                rec["max_code_len"] = max(t["max_code_len"] for t in tstats)
                rec["max_alphabet"] = max(t["alphabet"] for t in tstats)
                rec["mean_alphabet"] = float(np.mean([t["alphabet"] for t in tstats]))
                rec["q_range"] = [min(t["qmin"] for t in tstats), max(t["qmax"] for t in tstats)]
                rec["p_zero"] = float(sum(t["p0"] * t["n"] for t in tstats) / n_block)
                rec["block_bpw_huff_pairs"] = sum(t.get("bits_huff2", 0) for t in tstats) / n_block
            by = {}
            for t in tstats:
                d = by.setdefault(t["name"], [0, 0])
                d[0] += t["bits"]
                d[1] += t["n"]
            rec["bpw_by_type"] = {k: v[0] / v[1] for k, v in by.items()}
            if "herr" in tstats[0]:
                rec["mean_rel_herr"] = float(np.mean([t["herr"] for t in tstats]))
            keep = ("layer", "name", "n", "bits", "bits_entropy", "alphabet", "max_code_len", "qmin", "qmax", "herr",
                    "row_bpw_q")
            rec["tensors"] = [{k: t[k] for k in keep if k in t} for t in tstats]
        other_bits = 16 * (n_total - n_block - model.get_input_embeddings().weight.numel() * (1 if tied else 2))
        rec["block_bpw"] = block_bits / n_block
        rec["total_bpw"] = (block_bits + emb_bits + other_bits) / n_total
        rec["n_block"], rec["n_total"] = n_block, n_total
        t1 = C.now()
        rec["ppl"] = eval_ppl(model, kw, "test", key)
        if c4:
            rec["ppl_c4"] = eval_ppl(model, kw, "c4val", key)
        rec["quant_s"], rec["eval_s"] = t1 - t0, C.now() - t1
        if a8:
            def ppl_fn():
                d = {"ppl": eval_ppl(model, kw, "test", key)}
                if c4:
                    d["ppl_c4"] = eval_ppl(model, kw, "c4val", key)
                return d

            def calib_fn(n):
                head = model.get_output_embeddings()
                svh = to_dev(head)
                for hn in norm_hidden_iter(model, kw, calib_segments(key)[:n]):
                    for a in range(0, C.SEQLEN, 512):
                        head(hn[a:a + 512])
                to_host(head, svh)
            rec["hw"] = R.hw_evals(model, rots, a8, ppl_fn, calib_fn)
        if tasks:
            import tasks as T
            t2 = C.now()
            rec["tasks"] = T.evaluate(layerwise_scorer(model), C.MODELS[key], tasks, tasks_limit or {})
            rec["tasks_s"] = C.now() - t2
        rec["seqlen"] = C.SEQLEN
        rec["calib"] = f"mixed: 64x2048 C4 en train shard 0 + 64x2048 WikiText-2 train, seed {C.SEED}"
        save_result(rec)
        ent = f" ent={rec['block_bpw_entropy']:.3f}" if "block_bpw_entropy" in rec else ""
        c4s = f" c4={rec['ppl_c4']:.3f}" if "ppl_c4" in rec else ""
        print(f"   block_bpw={rec['block_bpw']:.3f}{ent} total_bpw={rec['total_bpw']:.3f} ppl={rec['ppl']:.3f}"
              f"{c4s} ({rec['quant_s']:.0f}s quant, {rec['eval_s']:.0f}s eval)", flush=True)


SUITES = {
    "main": ["bf16", "nvfp4", "mxfp4", "mix36:gptq=1,group=64", "affine:bits=3,group=64,gptq=1,had=1",
             "affine:bits=4,group=0,gptq=1,had=1"]
    + [f"ecsq:alpha={a},gptq=1,had=1" for a in (0.55, 0.67, 0.81, 0.97, 0.47, 0.39)]
    + ["ecsq:alpha=0.55,gptq=0,had=1"],
    "seq": ["ecsq:alpha=0.55,gptq=1,had=1,seq=1", "ecsq:alpha=0.67,gptq=1,had=1,seq=1"],
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=KEY, choices=["qwen2.5-1.5b", "qwen2.5-7b", "llama-3.1-8b"])
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--suite", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--results", default="")
    ap.add_argument("--no-c4", action="store_true", help="skip the C4 validation perplexity")
    ap.add_argument("--a8", nargs="*", default=[])
    ap.add_argument("--tasks", nargs="*", default=[])
    ap.add_argument("--tasks-limit", nargs="*", default=[])
    a = ap.parse_args()
    KEY = a.model
    C.set_seed(a.seed)
    if a.results:
        RESULTS = Path(a.results) if Path(a.results).is_absolute() else C.HERE / a.results
    cfgs = [R.parse(s) for s in a.configs] + [R.parse(s) for su in a.suite for s in SUITES[su]]
    lim = {k: int(v) for k, v in (x.split("=") for x in a.tasks_limit)}
    run(cfgs, a.model, not a.no_c4, a.a8, a.tasks, lim)
