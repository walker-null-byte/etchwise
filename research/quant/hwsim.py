"""Simulate the hardware's activation arithmetic on top of fake-quantized weights (review item M2).

* **A8**: every linear input (q/k/v share one, o, gate/up share one, down, and the LM head) is rotated with the same
  randomized block Hadamard R the weights were quantized with (the chip applies R online), quantized to int8
  (codes in [-127, 127]) and multiplied with the stored Q(W R).  In fake quant this is
  ``x -> Q8(x R) R^T`` followed by the unchanged module (whose weight is Q(W R) R^T).  Scale modes:
    - ``static``  per-tensor power-of-two scale, one per input site, chosen like the RTL compiler
                  (``opentalas/transformer/compiler.calibrate_shifts``): 2^ceil(log2(max|x R| * 1.15 / 127)) over the
                  calibration tokens, i.e. no clipping;
    - ``mse``     per-tensor power-of-two scale that minimizes the calibration MSE (saturating clip allowed);
    - ``dyn``     per-token dynamic power-of-two scale 2^ceil(log2(max_token|x R| / 127)) (a max-reduction + shift);
    - ``s16``     like ``static`` but int16 codes (a wider datapath for one site);
    - ``none``    leave the site in bf16.
  A mode string may override single sites: ``static;down_in=dyn;head=none`` (sites: attn_in, o_in, mlp_in,
  down_in, head).
* **KV8** (``kv=True``): K (after RoPE) and V per kv head and Q per layer quantized to int8 with static real scales
  120 / (max * 1.1), the rule of ``opentalas/transformer/program.derive_scales`` (scales fold into multipliers there).
  Softmax, the residual stream and norms stay in floating point (not modeled).
  ``kv="mse"``: per-head scales c * max / 120 with c in [0.3, 1] chosen to minimize the calibration MSE (clipping
  allowed); ``kv="noq"``: max rule for K and V only, Q stays bf16; ``kv="ch"``: K scale per channel, shared by the
  two channels RoPE rotates together (i, i + d/2), so it commutes with RoPE and folds into Q; V per head, Q per layer.

Calibration statistics are taken from the weight-quantized model with bf16 activations on 16 x 2048 calibration
tokens (the calibration set of the current seed).
"""
from __future__ import annotations

import math
import os

import numpy as np
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

SITES = {"attn_in": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"], "o_in": ["self_attn.o_proj"],
         "mlp_in": ["mlp.gate_proj", "mlp.up_proj"], "down_in": ["mlp.down_proj"]}
EXPS = list(range(-24, 13))  # candidate power-of-two exponents for the MSE rule
SHIFT_MARGIN = 1.15
KV_MARGIN = 1.1
N_CAL = int(os.environ.get("OT_A8_NCAL", 16))

_ORIG_SDPA = ALL_ATTENTION_FUNCTIONS._global_mapping["sdpa"]
STATE = {"sim": None}


def _get(mod, name):
    for p in name.split("."):
        mod = getattr(mod, p)
    return mod


class Rot:
    """Torch-side randomized block Hadamard (same R as opentalas.ecsq.RandomizedHadamard), cached on the device."""

    def __init__(self, rh, dev):
        self.n, self.b = rh.n, rh.block
        self.signs = torch.as_tensor(rh.signs, dtype=torch.float32, device=dev)
        self.Hb = torch.as_tensor(rh.Hb, dtype=torch.float32, device=dev)

    def apply(self, x):
        shp = x.shape
        return ((x * self.signs).reshape(*shp[:-1], self.n // self.b, self.b) @ self.Hb).reshape(shp)

    def apply_t(self, x):
        shp = x.shape
        return (x.reshape(*shp[:-1], self.n // self.b, self.b) @ self.Hb).reshape(shp) * self.signs


def fq(x, s, qm=127):
    return torch.clamp(torch.round(x / s), -qm, qm) * s


def fq_dyn(x):
    amax = x.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    s = torch.exp2(torch.ceil(torch.log2(amax / 127.0)))
    return fq(x, s)


KV_C = torch.linspace(0.3, 1.0, 15)


def _kv_sse(x, amax):
    """[n_c, heads] calibration SSE of int8 fake quant at scales c * amax / 120 (x [b, h, s, d], amax [h])."""
    out = []
    for c in KV_C.tolist():
        sc = (amax.clamp(min=1e-6) * c / 120.0)[None, :, None, None]
        out.append(((fq(x, sc) - x) ** 2).sum(dim=(0, 2, 3)).double())
    return torch.stack(out)


def _sdpa_kv8(module, query, key, value, attention_mask, **kw):
    sim = STATE["sim"]
    if sim is not None and sim.kv:
        li = module.layer_idx
        if sim.calibrating and sim.kv == "mse" and li in sim.kmax and sim.kv_pass == 2:
            k, v, q = key.detach().float(), value.detach().float(), query.detach().float()
            sim.ksse[li] = sim.ksse.get(li, 0) + _kv_sse(k, sim.kmax[li])
            sim.vsse[li] = sim.vsse.get(li, 0) + _kv_sse(v, sim.vmax[li])
            qa = torch.full((q.shape[1],), sim.qmax[li], device=q.device)
            sim.qsse[li] = sim.qsse.get(li, 0) + _kv_sse(q, qa).sum(1)
        elif sim.calibrating:
            kc = key.detach().abs().float().amax(dim=(0, 2))  # [h, d]
            sim.kchmax[li] = torch.maximum(sim.kchmax.get(li, torch.zeros_like(kc)), kc)
            sim.kmax[li] = torch.maximum(sim.kmax.get(li, torch.zeros_like(key[0, :, 0, 0]).float()),
                                         key.detach().abs().float().amax(dim=(0, 2, 3)))
            sim.vmax[li] = torch.maximum(sim.vmax.get(li, torch.zeros_like(value[0, :, 0, 0]).float()),
                                         value.detach().abs().float().amax(dim=(0, 2, 3)))
            sim.qmax[li] = max(sim.qmax.get(li, 0.0), float(query.detach().abs().max()))
        else:
            ks, vs = sim.kscale[li][None, :, None, None], sim.vscale[li][None, :, None, None]
            if sim.kv == "ch":
                ks = sim.kchscale[li][None, :, None, :]
            key = fq(key.float(), ks).to(key.dtype)
            value = fq(value.float(), vs).to(value.dtype)
            if sim.kv != "noq":
                query = fq(query.float(), sim.qscale[li]).to(query.dtype)
    return _ORIG_SDPA(module, query, key, value, attention_mask, **kw)


ALL_ATTENTION_FUNCTIONS["sdpa"] = _sdpa_kv8  # pass-through while STATE["sim"] is None


class HWSim:
    """rots: {(layer, site) -> RandomizedHadamard or None, ("head",) -> ... or None}."""

    def __init__(self, model, rots: dict, mode: str = "static", kv: bool = False, dev="cuda"):
        base, *ov = mode.split(";")
        self.site_mode = {k: v for k, v in (o.split("=") for o in ov)}
        self.base = base
        for m in [base, *self.site_mode.values()]:
            assert m in ("static", "mse", "dyn", "none", "s16"), m
        assert model.config._attn_implementation == "sdpa", model.config._attn_implementation
        self.model, self.mode, self.kv, self.dev = model, mode, kv, dev
        self.rots = {k: (Rot(v, dev) if v is not None else None) for k, v in rots.items()}
        self.calibrating = False
        self.amax, self.sse, self.scale = {}, {}, {}
        self.kmax, self.vmax, self.qmax = {}, {}, {}
        self.kscale, self.vscale, self.qscale = {}, {}, {}
        self.ksse, self.vsse, self.qsse, self.kv_pass = {}, {}, {}, 1
        self.kchmax, self.kchscale = {}, {}
        self.handles = []

    # ------------------------------------------------------------ module enumeration
    def _sites(self):
        """yield (site key, [modules consuming that input], module used for statistics)."""
        for li, layer in enumerate(self.model.model.layers):
            for g, names in SITES.items():
                mods = [_get(layer, n) for n in names]
                yield (li, g), mods, mods[0]
        head = self.model.get_output_embeddings()
        yield ("head",), [head], head

    def mode_of(self, key):
        return self.site_mode.get(key[-1] if key != ("head",) else "head", self.base)

    def _rotate(self, key, x):
        r = self.rots.get(key)
        return r.apply(x) if r is not None else x

    def _unrotate(self, key, x):
        r = self.rots.get(key)
        return r.apply_t(x) if r is not None else x

    # ------------------------------------------------------------ calibration
    def start_calibration(self):
        self.calibrating = True
        STATE["sim"] = self
        for key, _, mod in self._sites():
            if self.mode_of(key) in ("static", "mse", "s16"):
                self.handles.append(mod.register_forward_pre_hook(self._calib_hook(key)))

    def _calib_hook(self, key):
        def hook(mod, args):
            xr = self._rotate(key, args[0].detach().float().reshape(-1, args[0].shape[-1]))
            self.amax[key] = max(self.amax.get(key, 0.0), float(xr.abs().max()))
            if self.mode_of(key) == "mse":
                acc = self.sse.setdefault(key, torch.zeros(len(EXPS), dtype=torch.float64, device=xr.device))
                for i, e in enumerate(EXPS):
                    acc[i] += ((fq(xr, 2.0 ** e) - xr) ** 2).sum().double()
        return hook

    def finish_calibration(self):
        self.remove()
        self.calibrating = False
        for key, a in self.amax.items():
            m = self.mode_of(key)
            if m in ("static", "s16"):
                qm = 127.0 if m == "static" else 32767.0
                self.scale[key] = 2.0 ** math.ceil(math.log2(max(a, 1e-30) * SHIFT_MARGIN / qm))
            elif m == "mse":
                self.scale[key] = 2.0 ** EXPS[int(torch.argmin(self.sse[key]))]
        if self.kv:
            for li in self.kmax:
                if self.kv == "mse":
                    ck = KV_C.to(self.dev)[self.ksse[li].argmin(0)]
                    cv = KV_C.to(self.dev)[self.vsse[li].argmin(0)]
                    cq = float(KV_C[int(self.qsse[li].argmin())])
                    self.kscale[li] = (self.kmax[li].clamp(min=1e-6) * ck / 120.0).to(self.dev)
                    self.vscale[li] = (self.vmax[li].clamp(min=1e-6) * cv / 120.0).to(self.dev)
                    self.qscale[li] = max(self.qmax[li], 1e-6) * cq / 120.0
                    continue
                self.kscale[li] = (self.kmax[li].clamp(min=1e-6) * KV_MARGIN / 120.0).to(self.dev)
                self.vscale[li] = (self.vmax[li].clamp(min=1e-6) * KV_MARGIN / 120.0).to(self.dev)
                self.qscale[li] = max(self.qmax[li], 1e-6) * KV_MARGIN / 120.0
                if self.kv == "ch":
                    m = self.kchmax[li]
                    h = m.shape[1] // 2
                    pair = torch.maximum(m[:, :h], m[:, h:])
                    self.kchscale[li] = (torch.cat([pair, pair], 1).clamp(min=1e-6) * KV_MARGIN / 120.0).to(self.dev)

    # ------------------------------------------------------------ quantized evaluation
    def install(self):
        STATE["sim"] = self
        for key, mods, _ in self._sites():
            if self.mode_of(key) == "none":
                continue
            for mod in mods:
                self.handles.append(mod.register_forward_pre_hook(self._quant_hook(key)))

    def _quant_hook(self, key):
        def hook(mod, args):
            x = args[0]
            xr = self._rotate(key, x.float())
            m = self.mode_of(key)
            xq = fq_dyn(xr) if m == "dyn" else fq(xr, self.scale[key], 32767 if m == "s16" else 127)
            return (self._unrotate(key, xq).to(x.dtype),) + tuple(args[1:])
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []
        STATE["sim"] = None

    def summary(self) -> dict:
        d = {"a8_mode": self.mode, "kv8": self.kv}
        if self.scale:
            # clipping indicator: how far the chosen scale's range (127 s) sits below the calibration max
            ratios = [self.amax[k] / ((32767 if self.mode_of(k) == "s16" else 127) * self.scale[k])
                      for k in self.scale]
            d["a8_max_over_range"] = [float(np.min(ratios)), float(np.median(ratios)), float(np.max(ratios))]
            d["a8_amax"] = {("head" if k == ("head",) else f"{k[0]}.{k[1]}"): v for k, v in self.amax.items()}
            d["a8_log2_scales"] = {("head" if k == ("head",) else f"{k[0]}.{k[1]}"): int(round(math.log2(v)))
                                   for k, v in self.scale.items()}
        return d
