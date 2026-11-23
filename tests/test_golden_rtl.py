import numpy as np
import pytest
from opentalas.ir import MLP, Layer
from opentalas.golden import build_hw, forward, logits_real
from opentalas.cli import compile_model
from opentalas.sim import run_sim


def rand_mlp(seed, dims):
    rng = np.random.default_rng(seed)
    layers = [Layer(rng.normal(size=(o, i)) / np.sqrt(i), rng.normal(size=o) * 0.1, relu=k < len(dims) - 2)
              for k, (i, o) in enumerate(zip(dims[:-1], dims[1:]))]
    return MLP(layers, "rnd")


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_golden_close_to_float(fmt):
    m = rand_mlp(0, [48, 40, 24, 10])
    X = np.random.default_rng(1).normal(size=(400, 48))
    hw = build_hw(m, fmt, X)
    from opentalas.formats import quantize
    ref = m.forward(X)
    deq = m.forward(X, [quantize(L.W, fmt).dequantize() for L in m.layers])
    got = logits_real(hw, forward(hw, X))
    rel = lambda a, b: np.sqrt(np.mean((a - b) ** 2)) / np.std(a)
    assert rel(deq, got) < 0.08, rel(deq, got)   # integer arithmetic only (int8 activations, fixed-point scales)
    assert rel(ref, got) < 0.35, rel(ref, got)   # + FP4 weight error (random Gaussian weights are a worst case)
    assert (np.argmax(deq, 1) == np.argmax(got, 1)).mean() > 0.9


@pytest.mark.parametrize("fmt", ["mxfp4", "nvfp4"])
def test_rtl_bit_exact(fmt, tmp_path):
    m = rand_mlp(3, [20, 12, 6])
    X = np.random.default_rng(4).normal(size=(80, 20)) * 2
    compile_model(m, fmt, tmp_path, calib=X)
    r = run_sim(tmp_path)
    assert r["n"] == 80 and r["bit_exact"], r["mismatches"]
