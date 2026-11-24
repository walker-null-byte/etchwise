"""Float reference vs torch, quantization pieces, golden components vs float, Huffman stream round trip."""
import math
from pathlib import Path

import numpy as np
import pytest

from opentalas.transformer import golden as G, luts
from opentalas.transformer.model import FloatModel, load_checkpoint, torch_reference

MODEL = Path(__file__).resolve().parent.parent / "models" / "stories260K.pt"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="models/stories260K.pt not downloaded")


@pytest.fixture(scope="module")
def ref():
    cfg, w = load_checkpoint(MODEL)
    return cfg, w, FloatModel(cfg, w)


@needs_model
def test_config_and_float_vs_torch(ref):
    cfg, w, m = ref
    assert (cfg.dim, cfg.n_layers, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size, cfg.hidden_dim) == (64, 5, 8, 4, 512, 172)
    toks = [1, 392, 314, 412, 269, 88, 45, 300, 17, 6, 101, 333]
    c = m.new_cache()
    lg = np.array([m.step(t, p, c) for p, t in enumerate(toks)])
    assert np.abs(lg - torch_reference(cfg, w, toks)).max() < 1e-4


def test_fwht_matches_hadamard():
    rng = np.random.default_rng(0)
    v = rng.integers(-1000, 1000, 192)
    neg = rng.random(192) < 0.5
    out = G.op_fwht(v, neg, 3)
    from opentalas.ecsq import sylvester_hadamard
    H = sylvester_hadamard(64) * 8.0                       # unnormalised +-1 matrix
    sv = np.where(neg, -v, v).reshape(3, 64)
    assert np.array_equal(out.reshape(3, 64), np.rint(sv @ H).astype(np.int64))


def test_rsqrt_norm_vs_float():
    rng = np.random.default_rng(1)
    lut = luts.rsqrt_table()
    worst = 0.0
    for scale in (30, 300, 3000, 20000):
        x = np.rint(rng.normal(size=64) * scale).astype(np.int64)
        y = G.op_norm(x, 10, lut) / 128.0
        ref = x / np.sqrt(np.mean(x.astype(float) ** 2) + 10)
        worst = max(worst, np.abs(y - ref).max())
    assert worst < 0.006            # Q7 output: half an LSB is 0.004; rsqrt itself is ~1e-5 relative


def test_softmax_exp2_recip_vs_float():
    rng = np.random.default_rng(2)
    lut = dict(exp2=luts.exp2_table(), recip=luts.recip_table())
    n = 40
    # real-valued scores -> z in log2 units Q8 through Ma/Sa = identity (Ma=2^14, Sa=14)
    sc = rng.normal(size=n) * 2.0
    K = np.zeros((n, 8), dtype=np.int64)
    q = np.zeros(8, dtype=np.int64)
    q[0] = 1
    K[:, 0] = np.rint(sc * 256 / math.log2(math.e))        # s = K[:,0] -> z = s * 2^14 >> 14 = s (Q8 log2 units)
    V = np.zeros((n, 8), dtype=np.int64)
    V[:, 0] = rng.integers(-100, 100, n)
    O, p8 = G.op_attn(q, K, V, 1 << 14, 14, 0, lut)
    z = K[:, 0] * 2.0 ** -8                                # log2 units
    p = 2.0 ** (z - z.max())
    p /= p.sum()
    assert np.abs(p8 / 255.0 - p).max() < 0.012
    assert abs(int(p8.sum()) - 255) <= n // 2 + 1
    assert abs(O[0] - (p @ V[:, 0]) * 255) < 255 * 0.012 * 100 * 2


def test_exp2_recip_tables():
    e = luts.exp2_table()
    assert e[0] == 2 ** 15 and abs(e[128] - 2 ** 15 / math.sqrt(2)) <= 1
    r = luts.recip_table()
    m = 1 + (np.arange(128) + 0.5) / 128
    assert np.abs(r / 2 ** 16 - 1 / m).max() < 1e-5


def test_rope_vs_float():
    cos, sin = luts.cossin_tables(64, 8)
    rng = np.random.default_rng(3)
    v = rng.integers(-3000, 3000, 8)
    pos = 37
    out = G.op_rope(v, cos[pos], sin[pos], 5)                # int8 out with scale 2^-5
    f = v.astype(float)
    fr = 1 / 10000.0 ** (np.arange(0, 8, 2) / 8)
    c, s = np.cos(pos * fr), np.sin(pos * fr)
    ref = np.empty(8)
    ref[0::2] = f[0::2] * c - f[1::2] * s
    ref[1::2] = f[0::2] * s + f[1::2] * c
    assert np.abs(out - ref / 32).max() <= 1.0


def test_silu_gate_vs_float():
    h1 = np.arange(-700, 700, 7)
    lut = luts.silu_table()
    h3 = np.full(h1.shape, 1000)
    g = G.op_silu_gate(h1, h3, 8, lut)                        # silu_q8 * h3 >> 8
    x = h1 / 64.0
    ref = x / (1 + np.exp(-x)) * 1000                          # silu(x) * h3 (Q8 cancels the >> 8)
    assert np.abs(g - ref).max() < 0.5 * 1000 / 256 + 25


def test_requant_matches_float():
    from opentalas.transformer.program import mv_consts
    from opentalas.formats import e4m3_encode, e4m3_decode
    rng = np.random.default_rng(4)
    C = rng.integers(-31, 32, (6, 64))
    x = rng.integers(-127, 128, 64)
    step = rng.uniform(0.5, 2.0, 6) * 0.01
    g = float(step.max() / 448)
    byte = e4m3_encode(step / g)
    sO, sX = 300.0, 16.0
    Mt, SH = mv_consts(g, sO, sX)
    y, acc = G.op_mv_rows(C, x, byte, Mt, SH, 24)
    ref = acc * e4m3_decode(byte) * g * sO / sX
    assert np.abs(y - ref).max() <= 1.0
