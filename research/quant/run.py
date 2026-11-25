"""Quantize the block linears of a small LLM with one or more methods and measure WikiText-2 perplexity.

    python research/quant/run.py --model qwen2.5-0.5b --configs bf16 nvfp4 "ecsq:alpha=0.53,gptq=1,had=1"
    python research/quant/run.py --model qwen2.5-0.5b --suite main

Config syntax: ``method[:k=v,k=v...]``. Methods (all keep embeddings / tied LM head at 8-bit per-row RTN,
except ``bf16`` which keeps everything in bf16):
  bf16 | emb8                     reference (emb8 = bf16 blocks, 8-bit embedding)
  nvfp4 | mxfp4 | int4g128        RTN with opentalas.formats
  affine:bits=3,group=64,gptq=1,had=0     asymmetric b-bit grid, fp16 scale + b-bit zero per group
                                  (group=0 -> one group per row), MSE clipping search
  mix36:gptq=1,group=64           3-bit g64 with the most sensitive matrices (15-20 % of weights) at 6-bit
  ecsq:alpha=0.5,gptq=1,had=1,qmax=31     uniform grid Delta = alpha*std(row), Huffman-coded
  vq2:b=5,gptq=1,had=1            2-D k-means VQ on consecutive pairs, fixed-rate b bits per pair
Results are appended (replaced by label) to research/quant/results.json.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from opentalas import formats  # noqa: E402
from opentalas.ecsq import (AffineGrid, RandomizedHadamard, UniformGrid, VQ2Grid, affine_params,  # noqa: E402
                            affine_quant, code_stats, gptq, hessian_weighted_error, kmeans2d, row_steps)

HGIDS = {"attn_in": 0, "o_in": 1, "mlp_in": 2, "down_in": 3}


def parse(s: str) -> dict:
    m, _, rest = s.partition(":")
    cfg = {"method": m}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        cfg[k] = float(v) if "." in v else int(v)
    return cfg


def label(cfg: dict) -> str:
    m = cfg["method"]
    g, h = cfg.get("gptq", 0), cfg.get("had", 0)
    tail = (" +Had" if h else "") + (" +GPTQ" if g else " RTN")
    if m == "affine":
        grp = cfg.get("group", 0)
        return f"INT{cfg['bits']} {'g' + str(grp) if grp else 'per-row'}" + tail
    if m == "mix36":
        return f"3/6-bit mix g{cfg.get('group', 64)}" + tail
    if m == "ecsq":
        qm = f" qmax={cfg['qmax']}" if cfg.get("qmax", 31) != 31 else ""
        return f"ECSQ a={cfg['alpha']:.3f}" + tail + qm
    if m == "vq2":
        return f"VQ2 b={cfg['b']}" + tail
    return {"bf16": "BF16", "emb8": "BF16 blocks + 8-bit emb", "nvfp4": "NVFP4 RTN", "mxfp4": "MXFP4 RTN",
            "int4g128": "INT4 g128 RTN"}[m]


def family(cfg: dict) -> str:
    m = cfg["method"]
    if m == "ecsq":
        qm = f" qmax={cfg['qmax']}" if cfg.get("qmax", 31) != 31 else ""
        return "ECSQ" + (" +Had" if cfg.get("had") else "") + (" +GPTQ" if cfg.get("gptq") else " RTN") + qm
    if m == "vq2":
        return "VQ2" + (" +Had" if cfg.get("had") else "") + (" +GPTQ" if cfg.get("gptq") else " RTN")
    if m == "affine":
        return ("INT g64" if cfg.get("group") else "INT per-row") + (" +Had" if cfg.get("had") else "") + \
            (" +GPTQ" if cfg.get("gptq") else " RTN")
    return label(cfg)


# ------------------------------------------------------------------ per-tensor quantizers
def q_tensor(W, H, cfg, rh, bits_override=None):
    """W float32 [out,in] on GPU -> (W_hat float32, info dict with 'bits' and extras, 'herr' =
    relative Hessian-weighted error tr(E H E^T)/tr(W H W^T))."""
    What, info = _q_tensor(W, H, cfg, rh, bits_override)
    if H is not None:
        info["herr"] = hessian_weighted_error(W, What, H) / max(hessian_weighted_error(W, 0 * W, H), 1e-30)
    return What, info


def _q_tensor(W, H, cfg, rh, bits_override=None):
    m = cfg["method"]
    n = W.numel()
    if m in ("nvfp4", "mxfp4", "int4g128"):
        fmt, bs = {"nvfp4": ("nvfp4", 16), "mxfp4": ("mxfp4", 32), "int4g128": ("int4", 128)}[m]
        qt = formats.quantize(W.double().cpu().numpy(), fmt, bs)
        bits = qt.bits_per_weight * n + (32 if fmt == "nvfp4" else 0)
        return torch.tensor(qt.dequantize(), dtype=torch.float32, device=W.device), {"bits": bits}
    Wr = rh.apply(W) if rh is not None else W
    Hr = None
    if cfg.get("gptq"):
        Hr = rh.rotate_hessian(H) if rh is not None else H
    info = {}
    if m in ("affine", "mix36"):
        b = bits_override or cfg["bits"]
        grp = cfg.get("group", 0) or W.shape[1]
        s, z = affine_params(Wr, b, grp)
        Q = gptq(Wr, Hr, AffineGrid(s, z, b, grp)) if cfg.get("gptq") else affine_quant(Wr, s, z, b)
        info["bits"] = n * b + s.numel() * (16 + b)
    elif m == "ecsq":
        steps, _ = row_steps(Wr, cfg["alpha"])
        st = torch.tensor(steps, dtype=torch.float32, device=W.device)
        qz = UniformGrid(steps, qmax=cfg.get("qmax", 31))
        Q = gptq(Wr, Hr, qz) if cfg.get("gptq") else qz(None, Wr)
        codes = torch.round(Q / st[:, None]).to(torch.int64).cpu().numpy()
        cs = code_stats(codes, max_len=12)
        # variant: one Huffman code over PAIRS of consecutive codes (closer to entropy at low rates)
        if codes.shape[1] % 2 == 0:
            span = cs.qmax - cs.qmin + 1
            pairs = (codes[:, 0::2] - cs.qmin) * span + (codes[:, 1::2] - cs.qmin)
            cs2 = code_stats(pairs, max_len=12, extra_bits=4 * span * span - 4 * (pairs.max() - pairs.min() + 1))
            info["bits_huff2"] = cs2.total_bits
            info["max_code_len2"] = cs2.max_code_len
        info.update(bits=cs.total_bits, bits_entropy=cs.bpw_entropy * n, max_code_len=cs.max_code_len,
                    alphabet=cs.alphabet, qmin=cs.qmin, qmax=cs.qmax, huff=cs.huffman, ent=cs.entropy,
                    p0=float((codes == 0).mean()))
        # per-row Huffman payload (bits/weight within the row): spread seen by row-parallel decoders
        lut = np.zeros(cs.qmax - cs.qmin + 1, dtype=np.int64)
        for sym, ln in cs.lengths.items():
            lut[sym - cs.qmin] = ln
        rb = lut[codes - cs.qmin].sum(1) / codes.shape[1]
        info["row_bpw_q"] = [float(v) for v in np.percentile(rb, [0, 1, 50, 99, 100])]
    elif m == "vq2":
        b = cfg["b"]
        K = 2 ** b
        steps, _ = row_steps(Wr, 1.0)
        sig = torch.tensor(steps, dtype=torch.float32, device=W.device)
        U = (Wr / sig[:, None]).reshape(-1, 2)
        cb = kmeans2d(U, K, seed=0).half().float()
        if cfg.get("gptq"):
            vq = VQ2Grid(cb, sig)
            Q = gptq(Wr, Hr, vq, act_order=False)
            idx = torch.stack([vq.assign[j] for j in sorted(vq.assign)], 1).cpu().numpy()
        else:
            idx = torch.cdist(U, cb).argmin(1)
            Q = (cb[idx].reshape(W.shape)) * sig[:, None]
            idx = idx.reshape(W.shape[0], -1).cpu().numpy()
        info["bits"] = (n // 2) * b + W.shape[0] * 8 + 32 + K * 32
        cs = code_stats(idx, max_len=12, extra_bits=K * 32)
        info["bits_huff_idx"] = cs.total_bits
    else:
        raise ValueError(m)
    What = rh.apply_t(Q) if rh is not None else Q
    return What, info


def quant_embedding(model):
    """8-bit symmetric per-row RTN (fp16 scale) on the input embedding (tied LM head shares it)."""
    bits = 0
    mods = [model.get_input_embeddings()]
    if not model.config.tie_word_embeddings:
        mods.append(model.get_output_embeddings())
    for mod in mods:
        Wt = mod.weight.data
        for a in range(0, Wt.shape[0], 16384):
            w = Wt[a:a + 16384].float()
            s = (w.abs().amax(1, keepdim=True) / 127).half().float().clamp(min=1e-8)
            Wt[a:a + 16384] = (torch.clamp(torch.round(w / s), -127, 127) * s).to(Wt.dtype)
        bits += Wt.numel() * 8 + Wt.shape[0] * 16
    return bits


def sensitivity_select(model, model_key, orig, cfg):
    """Rank block matrices by relative Hessian-weighted error of 3-bit RTN, tr(E H E^T)/tr(W H W^T);
    greedily give 6 bits to the worst ones until >= 15 % of block weights (never exceeding 20 %)."""
    grp = cfg.get("group", 64)
    scores, sizes = {}, {}
    for li in range(len(model.model.layers)):
        Hs = C.load_hessians(model_key, li)
        for name in C.LINEARS:
            W = orig[(li, name)].to(C.DEV).float()
            H = Hs[C.HGROUP[name]].to(C.DEV)
            s, z = affine_params(W, 3, grp)
            Q = affine_quant(W, s, z, 3)
            scores[(li, name)] = hessian_weighted_error(W, Q, H) / hessian_weighted_error(W, 0 * W, H)
            sizes[(li, name)] = W.numel()
    tot = sum(sizes.values())
    sel, cum = set(), 0
    for k in sorted(scores, key=scores.get, reverse=True):
        if cum >= 0.15 * tot:
            break
        if cum + sizes[k] <= 0.20 * tot:
            sel.add(k)
            cum += sizes[k]
    return sel, cum / tot, scores


def run(model_key: str, cfgs: list[dict], tag: str = "", c4: bool = False):
    model = C.load_model(model_key).to(C.DEV)
    layers = model.model.layers
    orig = {(li, n): C.get_mod(layers[li], n).weight.data.cpu().clone()
            for li in range(len(layers)) for n in C.LINEARS}
    emb_orig = model.get_input_embeddings().weight.data.cpu().clone()
    n_total = sum(p.numel() for p in model.parameters())
    n_block = sum(w.numel() for w in orig.values())
    n_emb = emb_orig.numel() * (1 if model.config.tie_word_embeddings else 2)
    for cfg in cfgs:
        t0 = C.now()
        lab = label(cfg)
        print(f"== {model_key} {lab}", flush=True)
        for (li, n), w in orig.items():
            C.get_mod(layers[li], n).weight.data.copy_(w)
        model.get_input_embeddings().weight.data.copy_(emb_orig)
        rec = {"model": model_key, "label": lab, "family": family(cfg), "cfg": cfg}
        m = cfg["method"]
        if m == "bf16":
            block_bits, emb_bits = 16 * n_block, 16 * n_emb
        else:
            block_bits = 0.0
            extra = {"bits_entropy": 0.0, "bits_huff_idx": 0.0, "bits_huff2": 0.0}
            tstats = []
            sel = set()
            if m == "mix36":
                sel, frac, _ = sensitivity_select(model, model_key, orig, cfg)
                rec["mix_frac_6bit"] = frac
                rec["mix_selected"] = sorted(f"{li}.{n.split('.')[-1]}" for li, n in sel)
            if m != "emb8":
                for li in range(len(layers)):
                    Hs = C.load_hessians(model_key, li)  # also used for the herr diagnostic
                    rhs, Hdev = {}, {}
                    for name in C.LINEARS:
                        g = C.HGROUP[name]
                        W = orig[(li, name)].to(C.DEV).float()
                        if g not in Hdev:
                            Hdev[g] = Hs[g].to(C.DEV)
                            rhs[g] = RandomizedHadamard(W.shape[1], seed=1000 * li + HGIDS[g]) if cfg.get("had") else None
                        bo = (6 if (li, name) in sel else 3) if m == "mix36" else None
                        What, info = q_tensor(W, Hdev[g], cfg, rhs[g], bits_override=bo)
                        C.get_mod(layers[li], name).weight.data.copy_(What.to(torch.bfloat16))
                        block_bits += info["bits"]
                        for k in extra:
                            extra[k] += info.get(k, 0.0)
                        tstats.append({"layer": li, "name": name.split(".")[-1], "n": W.numel(),
                                       **{k: v for k, v in info.items() if k not in ("bits_entropy",)}})
                    del Hdev, Hs
                    C.clear_mem()
            else:
                block_bits = 16 * n_block
            emb_bits = quant_embedding(model)
            if m == "ecsq":
                rec["block_bpw_entropy"] = extra["bits_entropy"] / n_block
                rec["max_code_len"] = max(t["max_code_len"] for t in tstats)
                rec["max_alphabet"] = max(t["alphabet"] for t in tstats)
                rec["mean_alphabet"] = float(np.mean([t["alphabet"] for t in tstats]))
                rec["q_range"] = [min(t["qmin"] for t in tstats), max(t["qmax"] for t in tstats)]
                rec["p_zero"] = float(sum(t["p0"] * t["n"] for t in tstats) / n_block)
                rec["block_bpw_huff_pairs"] = extra["bits_huff2"] / n_block
                rec["max_code_len_pairs"] = max(t.get("max_code_len2", 0) for t in tstats)
            if m == "vq2":
                rec["block_bpw_huffman_idx"] = extra["bits_huff_idx"] / n_block
            if tstats:
                by = {}
                for t in tstats:
                    d = by.setdefault(t["name"], [0, 0])
                    d[0] += t["bits"]
                    d[1] += t["n"]
                rec["bpw_by_type"] = {k: v[0] / v[1] for k, v in by.items()}
                if "herr" in tstats[0]:
                    rec["mean_rel_herr"] = float(np.mean([t["herr"] for t in tstats]))
        other_bits = 16 * (n_total - n_block - (emb_orig.numel() if model.config.tie_word_embeddings else n_emb))
        rec["block_bpw"] = block_bits / n_block
        rec["total_bpw"] = (block_bits + emb_bits + other_bits) / n_total
        rec["n_block"], rec["n_total"] = n_block, n_total
        t1 = C.now()
        rec["ppl"] = C.eval_ppl(model, model_key)
        if c4:
            rec["ppl_c4"] = C.eval_ppl(model, model_key, "c4val")
        rec["quant_s"], rec["eval_s"] = t1 - t0, C.now() - t1
        rec["seqlen"] = C.SEQLEN
        if tag:
            rec["tag"] = tag
        C.save_result(rec)
        extra_s = f" ent={rec['block_bpw_entropy']:.3f}" if "block_bpw_entropy" in rec else ""
        print(f"   block_bpw={rec['block_bpw']:.3f}{extra_s} total_bpw={rec['total_bpw']:.3f} ppl={rec['ppl']:.3f}"
              f"  ({rec['quant_s']:.0f}s quant, {rec['eval_s']:.0f}s eval)", flush=True)


SUITES = {
    "baselines": ["bf16", "emb8", "nvfp4", "mxfp4", "int4g128"],
    "fixed": ["affine:bits=3,group=64,gptq=0", "affine:bits=3,group=64,gptq=1", "mix36:gptq=1,group=64",
              "affine:bits=3,group=0,gptq=1", "affine:bits=4,group=0,gptq=1"],
    # alphas picked to land near 2.0 / 2.25 / 2.5 / 2.75 / 3.0 / 3.5 Huffman bpw
    "ecsq": [f"ecsq:alpha={a},gptq=1,had=1" for a in (1.2, 0.97, 0.81, 0.67, 0.55, 0.39)],
    "vq": [f"vq2:b={b},gptq=1,had=1" for b in (4, 5, 6)] + ["vq2:b=5,gptq=0,had=1"],
    "ablation": [f"ecsq:alpha={a},gptq=0,had=1" for a in (0.97, 0.67, 0.55, 0.39)]
    + [f"ecsq:alpha={a},gptq=1,had=0" for a in (0.97, 0.67, 0.39)]
    + [f"ecsq:alpha={a},gptq=0,had=0" for a in (0.67, 0.39)],
    # is it the entropy coding, or just rotation + GPTQ? fixed-rate grids with the same rotation
    "hadfixed": ["affine:bits=3,group=0,gptq=1,had=1", "affine:bits=4,group=0,gptq=1,had=1",
                 "affine:bits=3,group=64,gptq=1,had=1", "affine:bits=2,group=64,gptq=1,had=1"],
    # no rotation but (almost) no clipping: does a wide alphabet rescue the un-rotated grid?
    "noclip": [f"ecsq:alpha={a},gptq=1,had=0,qmax=1023" for a in (0.97, 0.67, 0.39)],
    # out-of-domain check (calibration is WikiText-2 train): rerun key points with --c4
    "c4check": ["bf16", "nvfp4", "affine:bits=3,group=64,gptq=1", "mix36:gptq=1,group=64",
                "affine:bits=3,group=64,gptq=1,had=1", "ecsq:alpha=0.67,gptq=1,had=1", "ecsq:alpha=0.55,gptq=1,had=1",
                "ecsq:alpha=0.39,gptq=1,had=1"],
    # reduced set for the second model
    "second": ["bf16", "nvfp4", "mxfp4", "affine:bits=3,group=64,gptq=0", "affine:bits=3,group=64,gptq=1",
               "mix36:gptq=1,group=64", "affine:bits=4,group=0,gptq=1"]
    + [f"ecsq:alpha={a},gptq=1,had=1" for a in (1.2, 0.97, 0.81, 0.67, 0.55, 0.47, 0.39)]
    + [f"ecsq:alpha={a},gptq=0,had=1" for a in (0.97, 0.55)] + [f"ecsq:alpha={a},gptq=1,had=0" for a in (0.97, 0.55)]
    + [f"ecsq:alpha={a},gptq=1,had=0,qmax=1023" for a in (0.97, 0.55)]
    + ["vq2:b=5,gptq=1,had=1", "affine:bits=3,group=0,gptq=1,had=1", "affine:bits=3,group=64,gptq=1,had=1"],
}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen2.5-0.5b", choices=list(C.MODELS))
    ap.add_argument("--configs", nargs="*", default=[])
    ap.add_argument("--suite", nargs="*", default=[])
    ap.add_argument("--tag", default="")
    ap.add_argument("--c4", action="store_true", help="also evaluate C4-validation perplexity (out-of-domain check)")
    a = ap.parse_args()
    C.collect_hessians(a.model)
    cfgs = [parse(s) for s in a.configs] + [parse(s) for su in a.suite for s in SUITES[su]]
    run(a.model, cfgs, a.tag, a.c4)
