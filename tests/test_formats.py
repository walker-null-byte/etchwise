import numpy as np
from opentalas.formats import (FP4_M, e2m1_encode, e4m3_round, e4m3_encode, e4m3_decode, quantize,
                               quantize_mxfp4, quantize_nvfp4)


def test_e2m1_grid():
    grid = [0, .5, 1, 1.5, 2, 3, 4, 6]
    assert list(FP4_M) == [2 * g for g in grid]
    for g in grid:
        assert abs(e2m1_encode(g)) == 2 * g and e2m1_encode(-g) == -2 * g
    # nearest, ties to even index, saturation
    assert e2m1_encode(0.25) == 0 and e2m1_encode(0.26) == 1
    assert e2m1_encode(0.75) == 2          # tie 0.5|1.0 -> index 2 (1.0)
    assert e2m1_encode(1.25) == 2          # tie 1.0|1.5 -> 1.0
    assert e2m1_encode(1.75) == 4          # tie 1.5|2.0 -> 2.0
    assert e2m1_encode(5.0) == 8           # tie 4|6 -> 4.0
    assert e2m1_encode(100.0) == 12 and e2m1_encode(-100.0) == -12


def test_mxfp4_scale_pow2_and_error():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(16, 96)) * 0.3
    q = quantize_mxfp4(W)
    assert q.block_size == 32 and q.bits_per_weight == 4.25
    assert np.all(np.log2(q.scales) == np.round(np.log2(q.scales)))
    for r in range(16):
        for b in range(3):
            amax = np.abs(W[r, b * 32:(b + 1) * 32]).max()
            assert q.scales[r, b] == 2.0 ** (np.floor(np.log2(amax)) - 2)
    err = np.abs(q.dequantize() - W)
    assert set(np.unique(np.abs(q.codes))) <= set(FP4_M.tolist())
    # per-block error <= half the largest grid gap (2 units of scale*0.5 -> scale) plus saturation slack
    bound = np.repeat(q.scales, 32, axis=1) * 1.0 + 1e-12
    assert np.all(err <= bound * 1.01 + np.maximum(0, np.abs(W) - 6 * np.repeat(q.scales, 32, 1)))
    assert np.sqrt(np.mean(err ** 2)) < 0.12 * np.std(W)


def test_e4m3_hand_values():
    assert e4m3_round(448.0) == 448.0 and e4m3_round(1000.0) == 448.0
    assert e4m3_round(1.0) == 1.0 and e4m3_round(1.0625) == 1.0 and e4m3_round(1.07) == 1.125
    assert e4m3_round(2.0 ** -9) == 2.0 ** -9            # smallest subnormal
    assert e4m3_round(2.0 ** -6) == 2.0 ** -6            # smallest normal
    assert e4m3_round(2.0 ** -11) == 0.0
    assert e4m3_round(-3.3) == -3.25
    assert e4m3_encode(1.0) == 0x38 and e4m3_encode(448.0) == 0x7E and e4m3_encode(-1.0) == 0xB8
    assert e4m3_encode(2.0 ** -9) == 1 and e4m3_encode(2.0 ** -6) == 0x08
    assert e4m3_decode(0x7E) == 448.0 and e4m3_decode(0x38) == 1.0 and e4m3_decode(1) == 2.0 ** -9
    # every byte except NaN encodings round-trips
    allb = np.array([b for b in range(256) if (b & 0x7F) != 0x7F], dtype=np.uint8)
    assert np.array_equal(e4m3_encode(e4m3_decode(allb))[e4m3_decode(allb) != 0], allb[e4m3_decode(allb) != 0])
    vals = e4m3_decode(allb)
    assert np.array_equal(e4m3_round(vals), vals)


def test_nvfp4():
    rng = np.random.default_rng(1)
    W = rng.normal(size=(8, 64)) * 0.1
    q = quantize_nvfp4(W)
    assert q.block_size == 16 and q.bits_per_weight == 4.5
    g = q.extra["global_scale"]
    assert abs(g - np.float32(np.abs(W).max() / (6 * 448))) < 1e-12
    bs = e4m3_decode(q.extra["block_scale_e4m3"])
    assert np.allclose(bs * g, q.scales) and bs.max() <= 448
    assert np.sqrt(np.mean((q.dequantize() - W) ** 2)) < 0.12 * np.std(W)


def test_bits_and_int4():
    W = np.random.default_rng(2).normal(size=(4, 64))
    assert quantize(W, "mxfp4").bits_per_weight == 4.25
    assert quantize(W, "nvfp4").bits_per_weight == 4.5
    assert quantize(W, "int4").codes.min() >= -8
