"""FP4 quantization formats: MXFP4, NVFP4 and an int4 baseline.

Conventions
-----------
* Weight matrices are ``W[out, in]``; blocks run along the LAST axis (the
  reduction / input dimension), as in the OCP MX spec.
* Element codes are stored as signed integers ``m = 2 * value`` where value is
  on the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6}; so m in {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}.
* ``dequantize() = codes * code_unit * scales`` (code_unit = 0.5 for FP4).
* Rounding of E2M1: round-to-nearest, ties to the EVEN grid index
  (0, 1.0, 2.0, 4.0 win ties over 0.5, 1.5, 3.0, 6.0); values above 6 saturate.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np

FP4_MAG = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
FP4_M = np.array([0, 1, 2, 3, 4, 6, 8, 12], dtype=np.int64)  # 2*value
_MID = (FP4_MAG[1:] + FP4_MAG[:-1]) / 2


def e2m1_encode(v):
    """Scaled float array -> signed integer m = 2*value (nearest, ties to even index, saturating)."""
    v = np.asarray(v, dtype=np.float64)
    a = np.abs(v)
    i = np.searchsorted(_MID, a, side="left")  # a == mid[i] -> lower index i
    tie = (i < 7) & (a == _MID[np.minimum(i, 6)])
    i = np.where(tie & (i % 2 == 1), i + 1, i)
    return (np.sign(v).astype(np.int64) * FP4_M[i]).astype(np.int64)


def e2m1_decode(m):
    """Integer code m -> real value (m/2)."""
    return np.asarray(m, dtype=np.float64) / 2.0


# ---------------------------------------------------------------- FP8 E4M3
E4M3_MAX = 448.0


def e4m3_round(x):
    """Round to nearest representable E4M3 value (bias 7, max 448, no inf, subnormals, ties-to-even)."""
    x = np.asarray(x, dtype=np.float64)
    s = np.sign(x)
    a = np.minimum(np.abs(x), E4M3_MAX)
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    e = np.maximum(e, -6.0)  # subnormals share the exponent of the smallest normal
    step = 2.0 ** (e - 3)
    q = np.minimum(np.rint(a / step) * step, E4M3_MAX)
    return s * q


def e4m3_encode(x):
    """Float -> uint8 E4M3 byte (rounds first)."""
    q = e4m3_round(x)
    a = np.abs(q)
    sign = (q < 0).astype(np.int64) << 7
    out = np.zeros(a.shape, dtype=np.int64)
    sub = (a > 0) & (a < 2.0 ** -6)
    out = np.where(sub, np.rint(a / 2.0 ** -9).astype(np.int64), out)
    nz = a >= 2.0 ** -6
    e = np.floor(np.log2(np.where(nz, a, 1.0)))
    mant = np.rint((np.where(nz, a, 1.0) / 2.0 ** e - 1.0) * 8).astype(np.int64)
    out = np.where(nz, ((e.astype(np.int64) + 7) << 3) | mant, out)
    return (sign | out).astype(np.uint8)


def e4m3_decode(b):
    b = np.asarray(b).astype(np.int64)
    sign = np.where(b & 0x80, -1.0, 1.0)
    ex = (b >> 3) & 0xF
    m = b & 7
    val = np.where(ex == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (ex - 7.0))
    return sign * val


# ---------------------------------------------------------------- tensors
@dataclass
class QTensor:
    fmt: str
    shape: tuple
    codes: np.ndarray          # int64 (out, in), m = 2*value for FP4 formats
    scales: np.ndarray         # float64 (out, n_blocks): effective scale per block
    block_size: int
    bits_per_weight: float     # effective, including scale overhead
    code_unit: float = 0.5
    extra: dict = field(default_factory=dict)

    def dequantize(self):
        bs = self.block_size
        s = np.repeat(self.scales, bs, axis=1)[:, : self.codes.shape[1]]
        return (self.codes * self.code_unit * s).reshape(self.shape)


def _blocks(W, bs):
    W2 = np.asarray(W, dtype=np.float64).reshape(-1, np.asarray(W).shape[-1])
    n_in = W2.shape[1]
    nb = -(-n_in // bs)
    pad = nb * bs - n_in
    Wp = np.pad(W2, ((0, 0), (0, pad)))
    return W2, Wp.reshape(W2.shape[0], nb, bs), nb


def quantize_mxfp4(W, block_size=32):
    """OCP MXFP4: block 32, E8M0 power-of-two scale 2^k, k = floor(log2(amax)) - 2."""
    W2, Wb, nb = _blocks(W, block_size)
    amax = np.abs(Wb).max(axis=2)
    k = np.where(amax > 0, np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2, 0).astype(np.int64)
    k = np.clip(k, -127, 127)
    scale = 2.0 ** k.astype(np.float64)
    codes = e2m1_encode(Wb / scale[:, :, None]).reshape(W2.shape[0], -1)[:, : W2.shape[1]]
    return QTensor("mxfp4", np.asarray(W).shape, codes, scale, block_size,
                   4 + 8 / block_size, 0.5, {"exp_e8m0": k})


def quantize_nvfp4(W, block_size=16):
    """NVFP4: block 16, FP8 E4M3 block scale, FP32 per-tensor global scale = amax/(6*448)."""
    W2, Wb, nb = _blocks(W, block_size)
    amax_t = np.abs(W2).max()
    g = np.float32(amax_t / (6.0 * E4M3_MAX)) if amax_t > 0 else np.float32(1.0)
    g = float(g)
    amax = np.abs(Wb).max(axis=2)
    bs_q = e4m3_round(amax / (6.0 * g))
    scale = bs_q * g
    safe = np.where(scale > 0, scale, 1.0)
    codes = e2m1_encode(np.where(scale[:, :, None] > 0, Wb / safe[:, :, None], 0.0))
    codes = codes.reshape(W2.shape[0], -1)[:, : W2.shape[1]]
    return QTensor("nvfp4", np.asarray(W).shape, codes, scale, block_size,
                   4 + 8 / block_size, 0.5,
                   {"global_scale": g, "block_scale_e4m3": e4m3_encode(bs_q)})


def quantize_int4(W, block_size=32):
    """Baseline: symmetric int4 [-8,7] (scale = amax/7), fp16 per-block scale (16 bits)."""
    W2, Wb, nb = _blocks(W, block_size)
    amax = np.abs(Wb).max(axis=2)
    scale = np.where(amax > 0, amax / 7.0, 1.0).astype(np.float16).astype(np.float64)
    codes = np.clip(np.rint(Wb / scale[:, :, None]), -8, 7).astype(np.int64)
    codes = codes.reshape(W2.shape[0], -1)[:, : W2.shape[1]]
    return QTensor("int4", np.asarray(W).shape, codes, scale, block_size,
                   4 + 16 / block_size, 1.0)


FORMATS = {"mxfp4": quantize_mxfp4, "nvfp4": quantize_nvfp4, "int4": quantize_int4}
BITS_PER_WEIGHT = {"mxfp4": 4 + 8 / 32, "nvfp4": 4 + 8 / 16, "int4": 4 + 16 / 32}


def quantize(W, fmt, block_size=None):
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"unknown format {fmt!r}; choose from {list(FORMATS)}")
    return FORMATS[fmt](W) if block_size is None else FORMATS[fmt](W, block_size)
