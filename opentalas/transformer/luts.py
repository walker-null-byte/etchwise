"""ROM look-up tables of the vector unit (contents shared by the Python golden model and the RTL ROM images)."""
from __future__ import annotations

import math

import numpy as np

EXP2_FRAC = 8          # softmax exponent argument: log2 units with 8 fractional bits
EXP2_BITS = 15         # table entries = 2^15 * 2^(-f/256), f in 0..255
RECIP_IDX = 7
RSQRT_IDX_LO = 64      # normalised mantissa index t = mt >> 10 in [64, 255]
SILU_RANGE = 512       # table covers h1 in [-512, 511] (real [-8, 8) at 64 LSB/unit)
SILU_OUT_FRAC = 8      # table value = round(silu(x) * 256)
SILU_IN_FRAC = 6
COS_BITS = 14          # cos/sin Q14


def exp2_table():
    return np.array([int(round(2 ** EXP2_BITS * 2.0 ** (-f / 256.0))) for f in range(256)], dtype=np.int64)


def recip_table():
    """q0[idx] ~ 2^16 / m,  m = 1 + (idx + 0.5)/128 in [1, 2)  (Q16)."""
    return np.array([int(round(2 ** 16 * 128.0 / (128 + i + 0.5))) for i in range(128)], dtype=np.int64)


def rsqrt_table():
    """r0[t-64] ~ 2^16 / sqrt(m),  m = (t + 0.5)/64 in [1, 4)  (Q16); t = mt >> 10 in [64, 255]."""
    return np.array([int(round(2 ** 16 / math.sqrt((t + 0.5) / 64.0))) for t in range(64, 256)], dtype=np.int64)


def silu_table():
    x = np.arange(-SILU_RANGE, SILU_RANGE) / 2.0 ** SILU_IN_FRAC
    return np.rint(x / (1.0 + np.exp(-x)) * 2 ** SILU_OUT_FRAC).astype(np.int64)


def cossin_tables(n_pos: int, head_dim: int, theta: float = 10000.0):
    """Q14 cos/sin [pos, head_dim/2]."""
    freq = 1.0 / theta ** (np.arange(0, head_dim, 2) / head_dim)
    ang = np.arange(n_pos)[:, None] * freq[None, :]
    s = 2 ** COS_BITS
    return np.rint(np.cos(ang) * s).astype(np.int64), np.rint(np.sin(ang) * s).astype(np.int64)
