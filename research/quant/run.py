"""Quantize the block linears of a small LLM with one or more methods and measure WikiText-2 perplexity.

    python research/quant/run.py --model qwen2.5-0.5b --configs bf16 nvfp4 "ecsq:alpha=0.53,gptq=1,had=1"
    python research/quant/run.py --model qwen2.5-0.5b --suite main

Config syntax: ``method[:k=v,k=v...]``. Methods (all keep embeddings / tied LM head at 8-bit per-row RTN,
except ``bf16`` which keeps everything in bf16):
  bf16 | emb8                     reference (emb8 = bf16 blocks, 8-bit embedding)
  nvfp4 | mxfp4 | int4g128        RTN with opentalas.formats
  affine:bits=3,group=64,gptq=1,had=0     asymmetric b-bit grid, fp16 scale + b-bit zero per group
                                  (group=0 -> one group per row), MSE clipping search
  mix36:gptq=1,group=64,had=0    3-bit g64 with the most sensitive matrices (15-20 % of weights) at 6-bit
                                  (had=1: rotated, the selection then ranks the rotated matrices)
  fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1   NVFP4 (fmt=nv) / MXFP4 (fmt=mx) grid with static block scales from the
                                  (rotated) weights, GPTQ on the FP4 grid (MR-GPTQ-style); hb caps the Hadamard block,
                                  mse=1 picks each block scale by MSE among a few candidates
  ecsq:alpha=0.5,gptq=1,had=1,qmax=31     uniform grid Delta = alpha*std(row), Huffman-coded
  vq2:b=5,gptq=1,had=1            2-D k-means VQ on consecutive pairs, fixed-rate b bits per pair
Extra keys for any quantized method: ealpha=0.55,egptq=1,ehad=1 quantizes the embedding / tied LM head with ECSQ
(Hessian of the LM-head input; default: 8-bit per-row RTN). --seed s (s > 0) redraws the calibration set and the
Hadamard signs; --a8 adds hardware-arithmetic evaluations (hwsim.py); --tasks adds zero-shot accuracies (tasks.py).
Results are appended (replaced by label) to research/quant/results.json (or --results).
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from opentalas import formats  # noqa: E402
from opentalas.ecsq import (AffineGrid, RandomizedHadamard, UniformGrid, VQ2Grid, affine_params,  # noqa: E402
                            affine_quant, code_stats, entropy_bits, gptq, hessian_weighted_error,
                            huffman_code_lengths, kmeans2d, row_steps)
from opentalas.formats import E4M3_MAX, e4m3_round  # noqa: E402

HGIDS = {"attn_in": 0, "o_in": 1, "mlp_in": 2, "down_in": 3}


def had_seed(li: int, g: str) -> int:
    """Hadamard sign seed of layer li, input group g; seed 0 reproduces the original study."""
    return 1000 * li + HGIDS[g] + 100003 * C.SEED


def make_rh(n: int, li: int, g: str, cfg: dict):
    if not cfg.get("had"):
        return None
    return RandomizedHadamard(n, seed=had_seed(li, g), max_block=cfg.get("hb") or None)


def parse(s: str) -> dict:
    m, _, rest = s.partition(":")
    cfg = {"method": m}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        try:
            cfg[k] = float(v) if "." in v else int(v)
        except ValueError:
            cfg[k] = v
    return cfg


def emb_label(cfg: dict) -> str:
    if "ealpha" not in cfg:
        return ""
    return (f" | emb ECSQ a={cfg['ealpha']:.2f}" + (" +Had" if cfg.get("ehad") else "")
            + (" +GPTQ" if cfg.get("egptq") else " RTN"))


def seed_label() -> str:
    return f" s{C.SEED}" if C.SEED else ""


def label(cfg: dict) -> str:
    return _label(cfg) + emb_label(cfg) + seed_label()


def _label(cfg: dict) -> str:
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
    if m == "fp4":
        hb = f"{cfg['hb']}" if cfg.get("had") and cfg.get("hb") else ""
        return ({"nv": "NVFP4", "mx": "MXFP4"}[cfg["fmt"]] + (f" +Had{hb}" if cfg.get("had") else "")
                + (" +GPTQ" if cfg.get("gptq") else " RTN") + (" mse" if cfg.get("mse") else ""))
    return {"bf16": "BF16", "emb8": "BF16 blocks + 8-bit emb", "nvfp4": "NVFP4 RTN", "mxfp4": "MXFP4 RTN",
            "int4g128": "INT4 g128 RTN"}[m]


def family(cfg: dict) -> str:
    return _family(cfg) + emb_label(cfg)


def _family(cfg: dict) -> str:
    m = cfg["method"]
    if m == "ecsq":
        qm = f" qmax={cfg['qmax']}" if cfg.get("qmax", 31) != 31 else ""
        return "ECSQ" + (" +Had" if cfg.get("had") else "") + (" +GPTQ" if cfg.get("gptq") else " RTN") + qm
    if m == "vq2":
        return "VQ2" + (" +Had" if cfg.get("had") else "") + (" +GPTQ" if cfg.get("gptq") else " RTN")
    if m == "affine":
        return ("INT g64" if cfg.get("group") else "INT per-row") + (" +Had" if cfg.get("had") else "") + \
            (" +GPTQ" if cfg.get("gptq") else " RTN")
    return _label(cfg)


# ------------------------------------------------------------------ FP4 grids for GPTQ (MR-GPTQ-style baselines)
FP4_GRID = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_MID = (FP4_GRID[1:] + FP4_GRID[:-1]) / 2


def e2m1_round(v):
    """Nearest E2M1 value (saturating at +-6)."""
    a = v.abs()
    idx = torch.bucketize(a, FP4_MID.to(v.device))
    return torch.sign(v) * FP4_GRID.to(v.device)[idx]


def e4m3_round_t(x):
    a = x.abs().clamp(max=E4M3_MAX)
    e = torch.floor(torch.log2(torch.where(a > 0, a, torch.ones_like(a)))).clamp(min=-6)
    step = torch.exp2(e - 3)
    return torch.sign(x) * torch.clamp(torch.round(a / step) * step, max=E4M3_MAX)


def fp4_scales(Wr, fmt: str, mse: bool):
    """Static per-block scales [rows, n_blocks] from the (rotated) weights, before GPTQ.
    nv: block 16, E4M3 block scale x fp32 tensor scale (amax / 6 rule; mse: best of 0.70..1.00 x amax/6 after E4M3
    rounding); mx: block 32, power-of-two E8M0 scale 2^(floor(log2 amax) - 2) (OCP rule; mse: best of k-1, k, k+1)."""
    bs = 16 if fmt == "nv" else 32
    rows, cols = Wr.shape
    Wb = Wr.reshape(rows, cols // bs, bs)
    amax = Wb.abs().amax(-1)
    if fmt == "nv":
        g = float(np.float32(float(Wr.abs().max()) / (6.0 * E4M3_MAX))) or 1.0
        cands = [e4m3_round_t(c * amax / (6.0 * g)) * g for c in ((1.0,) if not mse else
                                                                   np.linspace(1.0, 0.70, 13))]
    else:
        k = torch.floor(torch.log2(amax.clamp(min=1e-30))) - 2
        cands = [torch.exp2(k + d) for d in ((0,) if not mse else (0, -1, 1))]
    best, best_e = None, None
    for s in cands:
        s = torch.where(s > 0, s, torch.full_like(s, 1e-30))
        e = ((e2m1_round(Wb / s[..., None]) * s[..., None] - Wb) ** 2).sum(-1)
        if best is None:
            best, best_e = s, e
        else:
            m = e < best_e
            best, best_e = torch.where(m, s, best), torch.where(m, e, best_e)
    return best, bs


class FP4Grid:
    """GPTQ column quantizer on the E2M1 grid with static block scales (blocks along the input dim)."""
    dim = 1

    def __init__(self, scale, bs):
        self.scale, self.bs = scale, bs

    def __call__(self, cols, w):
        s = self.scale[:, cols[0] // self.bs][:, None].to(w.dtype)
        return e2m1_round(w / s) * s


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
    elif m == "fp4":
        sc, bs = fp4_scales(Wr, cfg["fmt"], bool(cfg.get("mse")))
        if cfg.get("gptq"):
            Q = gptq(Wr, Hr, FP4Grid(sc, bs))
        else:
            Q = (e2m1_round(Wr.reshape(sc.shape[0], -1, bs) / sc[..., None]) * sc[..., None]).reshape(Wr.shape)
        info["bits"] = n * 4 + sc.numel() * 8 + (32 if cfg["fmt"] == "nv" else 0)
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


def stats_from_counts(counts, qmin: int, rows: int, max_len: int = 12) -> dict:
    """Same bit budget as opentalas.ecsq.code_stats, from a symbol histogram (for tensors too big to hold the codes)."""
    counts = np.asarray(counts, dtype=np.int64)
    nz = np.flatnonzero(counts)
    lo, hi = nz.min(), nz.max()
    c = counts[lo:hi + 1]
    n = int(c.sum())
    L = huffman_code_lengths(c, max_len)
    huff = int((c * L).sum())
    side = rows * 8 + 32 + 8 + 4 * (hi - lo + 1)
    return {"bits": float(huff + side), "bits_entropy": entropy_bits(c) * n + side, "max_code_len": int(L.max()),
            "alphabet": int((c > 0).sum()), "qmin": int(lo + qmin), "qmax": int(hi + qmin), "n": n}


@torch.no_grad()
def head_hessian(model, model_key: str, forward_hidden=None) -> torch.Tensor:
    """H = X^T X / n of the LM-head input (final-norm output) on the calibration set, full-precision model.
    Cached per seed. ``forward_hidden(ids [N, T]) -> iterator of normed hidden [T, d]`` overrides the full-model
    forward (big.py passes its layer-by-layer version)."""
    f = C.CACHE / model_key / f"head_hess_s{C.SEED}.pt"
    if f.exists():
        return torch.load(f)
    cal = C.calib_segments(model_key) if forward_hidden is None else None
    H, cnt = 0, 0
    if forward_hidden is None:
        model.to(C.DEV)
        it = (model.model(input_ids=s[None].to(C.DEV)).last_hidden_state[0] for s in cal)
    else:
        it = forward_hidden()
    for h in it:
        x = h.float()
        H = H + x.T @ x
        cnt += x.shape[0]
    H = (H / cnt).cpu()
    torch.save(H, f)
    return H


@torch.no_grad()
def quant_embedding_ecsq(model, cfg, Hhead, rh, chunk: int = 16384) -> dict:
    """ECSQ (Delta_r = ealpha * std(row of E R)) on the LM head = tied embedding; GPTQ with the LM-head Hessian if
    egptq=1. Writes E_hat = Q(E R) R^T in place (the embedding lookup then needs one inverse FWHT per token)."""
    E = model.get_output_embeddings().weight.data
    V, d = E.shape
    alpha = cfg["ealpha"]
    sd = torch.empty(V, dtype=torch.float64)
    for a in range(0, V, chunk):
        w = E[a:a + chunk].to(C.DEV).float()
        wr = rh.apply(w) if rh is not None else w
        sd[a:a + chunk] = wr.std(1, unbiased=False).double().cpu() * alpha
    sd = sd.numpy()
    sd = np.where(sd > 0, sd, sd.max())
    g = float(np.float32(sd.max() / E4M3_MAX))
    steps = e4m3_round(sd / g) * g
    steps = np.where(steps > 0, steps, g * 2.0 ** -9)
    qmax = cfg.get("qmax", 31)
    Hr = None
    if cfg.get("egptq"):
        Hd = Hhead.to(C.DEV)
        Hr = rh.rotate_hessian(Hd) if rh is not None else Hd
    counts = np.zeros(2 * qmax + 1, dtype=np.int64)
    herr = [0.0, 0.0]
    for a in range(0, V, chunk):
        w = E[a:a + chunk].to(C.DEV).float()
        wr = rh.apply(w) if rh is not None else w
        st = torch.tensor(steps[a:a + chunk], dtype=torch.float32, device=C.DEV)
        qz = UniformGrid(st, qmax=qmax)
        Q = gptq(wr, Hr, qz) if Hr is not None else qz(None, wr)
        codes = torch.round(Q / st[:, None]).to(torch.int64)
        counts += torch.bincount((codes + qmax).flatten(), minlength=2 * qmax + 1).cpu().numpy()
        What = rh.apply_t(Q) if rh is not None else Q
        if Hhead is not None:
            Hd = Hhead.to(C.DEV)
            herr[0] += hessian_weighted_error(w, What, Hd)
            herr[1] += hessian_weighted_error(w, 0 * w, Hd)
        E[a:a + chunk] = What.to(E.dtype).to(E.device)
        del w, wr, Q, What, codes
    st = stats_from_counts(counts, -qmax, V)
    st["rel_herr"] = herr[0] / max(herr[1], 1e-30)
    return st


def quant_embeddings(model, cfg, Hhead=None, rh=None) -> tuple[float, dict]:
    """Embedding / LM-head bits and info. Default 8-bit RTN; with 'ealpha' the LM head (= tied embedding) is ECSQ.
    For untied models the input embedding stays 8-bit RTN and only the LM head gets ECSQ."""
    if "ealpha" not in cfg:
        return quant_embedding(model), {}
    st = quant_embedding_ecsq(model, cfg, Hhead, rh)
    bits = st["bits"]
    if not model.config.tie_word_embeddings:
        Wt = model.get_input_embeddings().weight.data
        for a in range(0, Wt.shape[0], 16384):
            w = Wt[a:a + 16384].float()
            s = (w.abs().amax(1, keepdim=True) / 127).half().float().clamp(min=1e-8)
            Wt[a:a + 16384] = (torch.clamp(torch.round(w / s), -127, 127) * s).to(Wt.dtype)
        bits += Wt.numel() * 8 + Wt.shape[0] * 16
    return bits, st


def sensitivity_select(model, model_key, orig, cfg):
    """Rank block matrices by relative Hessian-weighted error of 3-bit RTN, tr(E H E^T)/tr(W H W^T);
    greedily give 6 bits to the worst ones until >= 15 % of block weights (never exceeding 20 %).
    With had=1 the matrices are ranked after the same rotation they are quantized with."""
    grp = cfg.get("group", 64)
    scores, sizes = {}, {}
    for li in range(len(model.model.layers)):
        Hs = C.load_hessians(model_key, li)
        for name in C.LINEARS:
            W = orig[(li, name)].to(C.DEV).float()
            H = Hs[C.HGROUP[name]].to(C.DEV)
            rh = make_rh(W.shape[1], li, C.HGROUP[name], cfg)
            if rh is not None:
                W, H = rh.apply(W), rh.rotate_hessian(H)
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


@torch.no_grad()
def hw_evals(model, rots: dict, modes: list, ppl_fn, calib_fn) -> dict:
    """Hardware-arithmetic evaluations (hwsim.py). modes: 'static', 'mse', 'dyn', 'none', each optionally '+kv'.
    ppl_fn() -> {'ppl': ..} of the current model; calib_fn() runs the calibration forward (blocks + LM head)."""
    import hwsim
    out = {}
    for mode in modes:
        am, _, kv = mode.partition("+")  # "+kv" (max rule), "+kvmse", "+kvnoq"
        kvm = {"": False, "kv": True, "kvmse": "mse", "kvnoq": "noq", "kvch": "ch"}[kv]
        sim = hwsim.HWSim(model, rots, mode=am, kv=kvm)
        t0 = C.now()
        if any(x in am for x in ("static", "mse", "s16")) or kv:
            sim.start_calibration()
            calib_fn(hwsim.N_CAL)
            if kvm == "mse":  # second pass: per-head MSE over candidate scales below the max
                sim.kv_pass = 2
                calib_fn(hwsim.N_CAL)
            sim.finish_calibration()
        sim.install()
        try:
            res = ppl_fn()
        finally:
            sim.remove()
        out[mode] = {**res, **sim.summary(), "s": C.now() - t0}
        print(f"   hw {mode}: " + " ".join(f"{k}={v:.3f}" for k, v in res.items()), flush=True)
    return out


def run(model_key: str, cfgs: list[dict], tag: str = "", c4: bool = False, a8: list | None = None,
        tasks: list | None = None, tasks_limit: dict | None = None):
    model = C.load_model(model_key).to(C.DEV)
    layers = model.model.layers
    orig = {(li, n): C.get_mod(layers[li], n).weight.data.cpu().clone()
            for li in range(len(layers)) for n in C.LINEARS}
    emb_orig = model.get_input_embeddings().weight.data.cpu().clone()
    n_total = sum(p.numel() for p in model.parameters())
    n_block = sum(w.numel() for w in orig.values())
    n_emb = emb_orig.numel() * (1 if model.config.tie_word_embeddings else 2)
    Hhead = head_hessian(model, model_key) if any("ealpha" in c for c in cfgs) else None
    for cfg in cfgs:
        t0 = C.now()
        lab = label(cfg)
        print(f"== {model_key} {lab}", flush=True)
        for (li, n), w in orig.items():
            C.get_mod(layers[li], n).weight.data.copy_(w)
        model.get_input_embeddings().weight.data.copy_(emb_orig)
        rec = {"model": model_key, "label": lab, "family": family(cfg), "cfg": cfg, "seed": C.SEED}
        m = cfg["method"]
        # rotations the chip would apply to each linear input (also used by the A8 simulation)
        rots = {(li, g): make_rh(C.get_mod(layers[li], C.HOOK[g]).weight.shape[1], li, g,
                                 cfg if m != "bf16" else {"had": cfg.get("ahad", 0)})
                for li in range(len(layers)) for g in C.HOOK}
        rots[("head",)] = (RandomizedHadamard(model.config.hidden_size, seed=777 + 100003 * C.SEED)
                           if cfg.get("ehad") else None)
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
                    Hdev = {}
                    for name in C.LINEARS:
                        g = C.HGROUP[name]
                        W = orig[(li, name)].to(C.DEV).float()
                        if g not in Hdev:
                            Hdev[g] = Hs[g].to(C.DEV)
                        bo = (6 if (li, name) in sel else 3) if m == "mix36" else None
                        What, info = q_tensor(W, Hdev[g], cfg, rots[(li, g)], bits_override=bo)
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
            emb_bits, est = quant_embeddings(model, cfg, Hhead, rots[("head",)])
            if est:
                rec["emb_stats"] = est
            rec["emb_bpw"] = emb_bits / n_emb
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
        if a8:
            def ppl_fn():
                d = {"ppl": C.eval_ppl(model, model_key)}
                if c4:
                    d["ppl_c4"] = C.eval_ppl(model, model_key, "c4val")
                return d

            def calib_fn(n):
                head = model.get_output_embeddings()
                for s in C.calib_segments(model_key)[:n]:
                    h = model.model(input_ids=s[None].to(C.DEV)).last_hidden_state[0]
                    for a in range(0, C.SEQLEN, 512):
                        head(h[a:a + 512])
            rec["hw"] = hw_evals(model, rots, a8, ppl_fn, calib_fn)
        if tasks:
            import tasks as T
            t2 = C.now()
            rec["tasks"] = T.evaluate(T.full_model_scorer(model), C.MODELS[model_key], tasks, tasks_limit or {})
            rec["tasks_s"] = C.now() - t2
        rec["seqlen"] = C.SEQLEN
        if tag:
            rec["tag"] = tag
        C.save_result(rec)
        extra_s = f" ent={rec['block_bpw_entropy']:.3f}" if "block_bpw_entropy" in rec else ""
        emb_s = f" emb_bpw={rec['emb_bpw']:.3f}" if "emb_bpw" in rec else ""
        print(f"   block_bpw={rec['block_bpw']:.3f}{extra_s}{emb_s} total_bpw={rec['total_bpw']:.3f} "
              f"ppl={rec['ppl']:.3f}  ({rec['quant_s']:.0f}s quant, {rec['eval_s']:.0f}s eval)", flush=True)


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
    ap.add_argument("--seed", type=int, default=0, help="calibration draw + Hadamard signs (0 = original study)")
    ap.add_argument("--results", default="", help="results JSON (default research/quant/results.json)")
    ap.add_argument("--a8", nargs="*", default=[], help="hardware-arithmetic evals, e.g. static static+kv dyn+kv")
    ap.add_argument("--tasks", nargs="*", default=[], help="zero-shot tasks (tasks.py), e.g. arc_easy piqa")
    ap.add_argument("--tasks-limit", nargs="*", default=[], help="task=n subsampling, e.g. hellaswag=2000")
    a = ap.parse_args()
    C.set_seed(a.seed)
    if a.results:
        C.RESULTS = Path(a.results) if Path(a.results).is_absolute() else C.HERE / a.results
    C.collect_hessians(a.model)
    cfgs = [parse(s) for s in a.configs] + [parse(s) for su in a.suite for s in SUITES[su]]
    lim = {k: int(v) for k, v in (x.split("=") for x in a.tasks_limit)}
    run(a.model, cfgs, a.tag, a.c4, a.a8, a.tasks, lim)
