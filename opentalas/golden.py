"""Bit-exact integer reference of the hardware arithmetic.

Per layer (all integers):
  P_jb = sum_{i in block b} m_ji * x_i          m in {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}
  S_jb = round(scale_jb * 0.5 * 2^F)            hardwired constant (0.5 because m = 2*value)
  A_j  = sum_b P_jb * S_jb + B_j                B_j = round(bias_j / in_scale * 2^F)
  hidden:  y_j = clamp((A_j*M + (1 << (sh-1))) >>> sh, lo, 127)   lo = 0 with ReLU else -128
  final :  out_j = A_j  (raw wide signed logits; real value = in_scale * A_j / 2^F)
Real-valued meaning: out_real = in_scale * A / 2^F ; y = out_real / out_scale
  => M / 2^sh ~= in_scale / (out_scale * 2^F), M < 2^16 (shift chosen so M in [2^15, 2^16)).
Input quantisation: x = clamp(rint(x_real / in_scale), -128, 127).
Widths are derived from exact worst-case bounds (see `layer_widths`).
"""
from __future__ import annotations
import math
import numpy as np
from .formats import quantize
from .ir import MLP, HWLayer, HWModel


def sbits(bound: int) -> int:
    """Minimal signed two's-complement width holding every value in [-bound, bound]."""
    return int(bound).bit_length() + 1


def quantize_input(X, in_scale):
    return np.clip(np.rint(np.asarray(X) / in_scale), -128, 127).astype(np.int64)


def build_hw(model: MLP, fmt: str, calib_X, F: int = 16, percentile: float = 99.9) -> HWModel:
    calib_X = np.asarray(calib_X, dtype=np.float64)
    qts = [quantize(L.W, fmt) for L in model.layers]
    deq = [q.dequantize() for q in qts]
    in_scale = float(np.abs(calib_X).max()) / 127.0
    if in_scale == 0:
        in_scale = 1.0
    h = quantize_input(calib_X, in_scale) * in_scale
    layers, cur_scale, xmax = [], in_scale, 128
    for i, (L, q, W) in enumerate(zip(model.layers, qts, deq)):
        final = i == len(model.layers) - 1
        bs = q.block_size
        S = np.rint(q.scales * 0.5 * 2.0 ** F).astype(np.int64)
        B = np.rint(L.b / cur_scale * 2.0 ** F).astype(np.int64)
        h = h @ W.T + L.b
        if final:
            M, sh, out_scale = 0, 0, 0.0
        else:
            if L.relu:
                h = np.maximum(h, 0)
            ref = np.percentile(np.abs(h), percentile)
            out_scale = float(ref) / 127.0 if ref > 0 else 1.0
            r = cur_scale / (out_scale * 2.0 ** F)
            sh = max(1, 15 - int(math.floor(math.log2(r))))
            M = int(round(r * 2 ** sh))
            h = np.clip(np.rint(h / out_scale), -128 if not L.relu else 0, 127) * out_scale
        layers.append(HWLayer(W.shape[1], W.shape[0], bs, q.codes.astype(np.int64), S, B, M, sh,
                              L.relu and not final, final, cur_scale, out_scale, xmax))
        cur_scale = out_scale
        xmax = 127 if (L.relu and not final) else 128
    hw = HWModel(model.name, fmt, F, in_scale, layers, qts[0].bits_per_weight)
    for i in range(len(layers)):
        layer_widths(hw.layers[i])  # raises if the datapath could overflow int64
    return hw


def layer_widths(L: HWLayer) -> dict:
    """Exact worst-case bit widths for a layer (used by golden checks and the RTL emitter)."""
    bs, nb = L.block_size, L.S.shape[1]
    pb = np.zeros((L.out_dim, nb), dtype=object)
    for b in range(nb):
        blk = np.abs(L.codes[:, b * bs:(b + 1) * bs])
        pb[:, b] = [int(v) * L.xmax for v in blk.sum(axis=1)]
    Abound = [sum(int(pb[j, b]) * int(L.S[j, b]) for b in range(nb)) + abs(int(L.B[j]))
              for j in range(L.out_dim)]
    amax = max(Abound) if Abound else 0
    d = {"P_bound": pb, "A_bound": Abound, "WA": sbits(amax)}
    if not L.final:
        pr = amax * L.M + (1 << (L.sh - 1))
        d["WPR"] = sbits(pr)
        if pr >= 2 ** 62:
            raise OverflowError("requant product exceeds int64")
    if amax >= 2 ** 62:
        raise OverflowError("accumulator exceeds int64")
    return d


def layer_forward(L: HWLayer, x):
    x = np.asarray(x, dtype=np.int64)
    A = np.zeros((x.shape[0], L.out_dim), dtype=np.int64)
    bs = L.block_size
    for b in range(L.S.shape[1]):
        sl = slice(b * bs, (b + 1) * bs)
        P = x[:, sl] @ L.codes[:, sl].T
        A += P * L.S[:, b][None, :]
    A += L.B[None, :]
    if L.final:
        return A
    y = (A * L.M + (1 << (L.sh - 1))) >> L.sh
    return np.clip(y, 0 if L.relu else -128, 127)


def forward(hw: HWModel, X_real=None, xq=None):
    """Run the integer pipeline. Pass real inputs (quantised here) or int8 vectors `xq`."""
    x = quantize_input(X_real, hw.in_scale) if xq is None else np.asarray(xq, dtype=np.int64)
    for L in hw.layers:
        x = layer_forward(L, x)
    return x


def logits_real(hw: HWModel, A):
    return A * hw.layers[-1].in_scale / 2.0 ** hw.F
