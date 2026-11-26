"""Whole-sequence evaluator (batch.BatchCore) vs the step-by-step golden model, the ideal-arithmetic switches, and the
dynamic-scale arithmetic (per-token QUANT / SILU shifts) on random configs, including wide (24-bit) and outlier cases."""
import numpy as np
import pytest

from opentalas.transformer import golden as G
from opentalas.transformer.batch import BatchCore, MECHS, KINDS
from opentalas.transformer.compiler import compile_from
from opentalas.transformer.golden import GoldenCore
from opentalas.transformer.model import Config, FloatModel, random_weights

DYN = dict(dyn=tuple(KINDS), gdyn=True, wide_h3=True)
DYN12 = dict(DYN, pbits=12)
CFG = Config(dim=48, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=100, hidden_dim=100, max_seq_len=24)


def _model(outliers, seed=1):
    w = random_weights(CFG, seed=seed)
    if outliers:                                   # BOS-like massive activation in residual channel 3 and gate channel 5
        w["tok_emb"][0, 3] = 300.0
        w["layers"][0]["w1"][5, 3] = 2.0
        w["layers"][0]["w3"][5, 3] = 2.0
    return w


@pytest.mark.parametrize("bits,hw,outliers", [((16, 20), None, False), ((24, 24), None, True),
                                              ((16, 20), DYN, False), ((24, 24), DYN, True),
                                              ((24, 24), dict(dyn=("down",)), True), ((24, 24), DYN12, True),
                                              ((16, 20), dict(pbits=10), False)])
def test_batch_bit_exact_and_ideal(bits, hw, outliers):
    w = _model(outliers)
    rng = np.random.default_rng(3)
    cal = [[0] + list(map(int, rng.integers(0, CFG.vocab_size, 15))) for _ in range(6)]
    c = compile_from(CFG, w, cal, ctx=24, rot=16, verbose=False, n_shift_cal=3, res_bits=bits[0], t_bits=bits[1], hw=hw)
    ids = [0] + [int(x) for x in rng.integers(0, CFG.vocab_size, 19)]
    core = GoldenCore(c.prog, c.qm)
    step = np.array([core.step(t, p)["logits"] for p, t in enumerate(ids)])
    assert np.array_equal(BatchCore(c.prog, c.qm).run(ids), step)
    # every mechanism ideal = float model with the ECSQ weights
    fq = FloatModel(CFG, c.qm.float_weights()).forward_seq(ids)
    ideal = BatchCore(c.prog, c.qm, ideal=MECHS).run(ids) / 4096.0
    assert np.abs(ideal - fq).max() < 1e-3 * max(1.0, np.abs(fq).max())
    # 'only' with nothing exact is the same as all ideal
    assert np.allclose(BatchCore(c.prog, c.qm, only=()).run(ids) / 4096.0, ideal)


def test_quant_shift_definition():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(1, 64))
        v = rng.integers(-(1 << int(rng.integers(1, 23))), 1 << 22, n)
        sh = G.quant_shift(v, 0, 1)
        mx = int(np.abs(v).max())
        assert (mx >> sh) <= 127 and (sh == 0 or (mx >> (sh - 1)) > 127)
        assert G.quant_shift(v, 9, 1) == max(9, sh) and G.quant_shift(v, 5, 0) == 5
        q = G.op_quant(v, sh)
        assert np.abs(q).max() <= 127 and (mx < 64 or np.abs(q).max() >= 64)


def test_silu_dynamic_shift_bounds():
    from opentalas.transformer import luts
    rng = np.random.default_rng(1)
    lut = luts.silu_table()
    for _ in range(100):
        h1 = rng.integers(-2000, 2000, 50)
        h3 = rng.integers(-(1 << int(rng.integers(2, 23))), 1 << 20, 50)
        g, sh = G.op_silu_gate(h1, h3, 0, lut, (1 << 23) - 1, dyn=1, gt=16)
        gs, _ = G.op_silu_gate(h1, h3, sh, lut, (1 << 23) - 1)
        assert np.array_equal(g, gs) and np.abs(g).max() <= (1 << 16)
