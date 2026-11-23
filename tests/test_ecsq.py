import numpy as np
import pytest

from opentalas.ecsq import (RandomizedHadamard, UniformGrid, canonical_codes, code_stats, ecsq_dequant,
                            ecsq_rtn, entropy_bits, gptq, hadamard_block_size, huffman_code_lengths,
                            kraft_sum, row_steps, sylvester_hadamard)


@pytest.mark.parametrize("n", [8, 96, 896, 960])
def test_hadamard_orthogonal_and_apply(n):
    rh = RandomizedHadamard(n, seed=1)
    R = rh.matrix()
    assert np.allclose(R @ R.T, np.eye(n), atol=1e-12)
    X = np.random.default_rng(0).normal(size=(5, n))
    assert np.allclose(rh.apply(X), X @ R)
    assert np.allclose(rh.apply_t(rh.apply(X)), X)
    H = X.T @ X
    assert np.allclose(rh.rotate_hessian(H), R.T @ H @ R)


def test_hadamard_block_sizes():
    assert hadamard_block_size(896) == 128 and hadamard_block_size(4864) == 256
    assert hadamard_block_size(960) == 64 and hadamard_block_size(2560) == 512
    assert hadamard_block_size(4096, max_block=1000) == 512
    assert np.allclose(np.abs(sylvester_hadamard(4)) * 2, 1)


def test_hadamard_torch_matches_numpy():
    torch = pytest.importorskip("torch")
    rh = RandomizedHadamard(64, seed=3)
    X = np.random.default_rng(1).normal(size=(3, 64))
    assert np.allclose(rh.apply(torch.tensor(X)).numpy(), rh.apply(X))
    assert np.allclose(rh.apply_t(torch.tensor(X)).numpy(), rh.apply_t(X))


def test_ecsq_round_trip():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(32, 128)) * rng.uniform(0.1, 2, size=(32, 1))
    steps, g = row_steps(W, 0.5)
    assert np.all(steps > 0)
    codes = ecsq_rtn(W, steps, qmax=31)
    assert codes.dtype == np.int64 and np.abs(codes).max() <= 31
    Wq = ecsq_dequant(codes, steps)
    assert np.all(np.abs(Wq - W) <= steps[:, None] / 2 + 1e-12)   # nothing clips at alpha=0.5
    assert np.array_equal(ecsq_rtn(Wq, steps), codes)            # exact re-quantization


@pytest.mark.parametrize("seed", range(6))
def test_huffman_kraft_maxlen_and_entropy_bounds(seed):
    rng = np.random.default_rng(seed)
    x = np.clip(np.rint(rng.laplace(size=20000) * rng.uniform(0.5, 6)), -31, 31).astype(int)
    counts = np.bincount(x + 31, minlength=63)
    for max_len in (12, 8):
        L = huffman_code_lengths(counts, max_len)
        assert L.max() <= max_len and np.all((L > 0) == (counts > 0))
        assert kraft_sum(L) <= 1 + 1e-12
        H = entropy_bits(counts)
        avg = (counts * L).sum() / counts.sum()
        assert H - 1e-9 <= avg
        if max_len == 12:
            assert avg <= H + 1
    # canonical code is prefix-free
    L = huffman_code_lengths(counts, 12)
    C = canonical_codes(L)
    words = [format(C[s], f"0{L[s]}b") for s in np.flatnonzero(L)]
    for a in words:
        for b in words:
            assert a == b or not b.startswith(a)


def test_huffman_length_limit_binds_and_optimal():
    counts = np.array([2 ** k for k in range(20)])   # unconstrained Huffman would need length 19
    assert huffman_code_lengths(counts, 0 + 30).max() == 19
    L = huffman_code_lengths(counts, 12)
    assert L.max() == 12 and kraft_sum(L) == pytest.approx(1.0)
    assert list(huffman_code_lengths([5, 0, 0], 12)) == [1, 0, 0]
    assert list(huffman_code_lengths([1, 1, 2, 4], 12)) == [3, 3, 2, 1]


def test_code_stats_accounting():
    rng = np.random.default_rng(0)
    codes = np.rint(rng.normal(size=(64, 256)) * 2).astype(int)
    st = code_stats(codes)
    assert st.entropy <= st.huffman <= st.entropy + 1
    assert st.scale_bits == 64 * 8 + 32
    assert st.total_bits == pytest.approx(st.huffman * st.n + st.scale_bits + st.table_bits)
    assert st.bpw > st.huffman and st.max_code_len <= 12


def test_gptq_beats_rtn_on_correlated_inputs():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    n, rows = 64, 32
    A = torch.randn(n, n, generator=g)
    X = torch.randn(2048, n, generator=g) @ (A * 0.3 + torch.eye(n))   # correlated features
    H = X.T @ X
    W = torch.randn(rows, n, generator=g)
    steps, _ = row_steps(W.numpy(), 1.0)
    qz = UniformGrid(steps, qmax=31)
    Qg = gptq(W, H, qz, blocksize=16)
    Qr = torch.tensor(ecsq_dequant(ecsq_rtn(W.numpy(), steps), steps), dtype=torch.float32)
    # GPTQ output stays on the grid
    st = torch.tensor(steps, dtype=torch.float32)[:, None]
    assert torch.allclose(Qg, torch.round(Qg / st) * st, atol=1e-5)
    err = lambda Q: ((X @ (W - Q).T) ** 2).sum().item()
    assert err(Qg) < 0.8 * err(Qr)
