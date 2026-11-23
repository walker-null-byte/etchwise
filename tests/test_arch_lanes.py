"""Bit-exact CXXRTL simulation of the stream-ROM lanes against their Python reference models (small sizes)."""
import numpy as np
import pytest
from opentalas.arch import lanes as L


def test_huffman_code_properties():
    probs = L.laplace_probs(31, 1.5)
    for lmax in (8, 12):
        code = L.build_code(probs, lmax)
        assert len(code.symbols) == 63 and max(code.lengths) <= lmax
        assert abs(sum(2.0 ** -l for l in code.lengths) - 1.0) < 1e-12          # complete prefix code
        assert code.lengths == sorted(code.lengths)
        assert L.entropy(probs) <= code.mean_length(probs)
        if lmax == 12:   # lmax 8 with 63 symbols costs ~0.3 b: rare symbols eat code space
            assert code.mean_length(probs) < L.entropy(probs) + 0.15
        cw = [format(c, f"0{l}b") for c, l in code.codes]
        assert not any(a != b and b.startswith(a) for a in cw for b in cw)       # prefix-free


def test_decoder_model_roundtrip():
    rng = np.random.default_rng(0)
    probs = L.laplace_probs(31, 2.0)
    code = L.build_code(probs, 10)
    qs = [list(rng.choice(list(probs), size=200, p=list(probs.values()))) for _ in range(3)]
    stim, qtrace = L.dec_stimulus(code, 16, qs)
    dec = [[qtrace[2 + i][w] for i in range(200)] for w in range(3)]
    assert dec == [[int(v) for v in s] for s in qs]


def test_nvfp4_lane_rtl(tmp_path):
    rng = np.random.default_rng(1)
    d = L.gen_nvfp4_lane(4, acc_w=40)
    stim = L.nvfp4_stimulus(4, 3, 32, rng)
    assert L.simulate(d, stim, tmp_path) == L.model_nvfp4(4, 40, stim)


def test_nvfp4_scale_semantics():
    # one block of 16 weights all = +1.0 (m=2), x = 1, scale byte 0x38 = 1.0 -> acc = 16*2*1*2^9 (P*scale*2^9)
    stim = L.nvfp4_stimulus(16, 1, 16, np.random.default_rng(0))
    stim[0].update(x=L.pack([1] * 16, 8), x3=L.pack([3] * 16, 10), c=L.pack([2] * 16, 4), s=0x38)
    assert L.model_nvfp4(16, 44, stim)[0]["acc"] == 32 * 512


def test_ecsq_lane_rtl(tmp_path):
    rng = np.random.default_rng(2)
    probs = L.laplace_probs(31, 1.5)
    code = L.build_code(probs, 8)
    W, rows, K = 2, 2, 24
    d = L.gen_ecsq_lane(W, code, F=8)
    stim, qtrace, Q, X = L.ecsq_stimulus(code, 8, W, rows, K, probs, rng)
    got = L.simulate(d, stim, tmp_path)
    exp = L.model_ecsq(W, 28, qtrace, stim)
    assert [g["acc"] for g in got] == [e["acc"] for e in exp]
    # end of each row: acc == exact dot product of the original (pre-encoding) weights
    n_row = K // W
    for r in range(rows):
        cyc = 3 + (r + 1) * n_row - 1
        assert L.to_s(got[cyc]["acc"], 28) == int(np.dot(Q[r], X[r]))


def test_sq_lane_rtl(tmp_path):
    rng = np.random.default_rng(3)
    d = L.gen_sq_lane(2, 6)
    stim = [dict(mac_en=int(rng.random() < 0.9), acc_clr=int(i % 5 == 0), q=L.pack(rng.integers(-32, 32, 2), 6),
                 x=L.pack(rng.integers(-128, 128, 2), 8)) for i in range(40)]
    assert L.simulate(d, stim, tmp_path) == L.model_sq(2, 6, 28, stim)


def test_vq_lane_rtl(tmp_path):
    rng = np.random.default_rng(4)
    b, P = 3, 2
    cb = L.make_codebook(b, seed=1)
    d = L.gen_vq_top(b, P, cb)
    stim = [dict(mac_en=1, acc_clr=int(i % 4 == 0), x=L.pack(rng.integers(-128, 128, 2 * P), 8),
                 code=L.pack(rng.integers(0, 1 << b, P), b)) for i in range(30)]
    assert L.simulate(d, stim, tmp_path) == L.model_vq(b, P, cb, 28, stim)
