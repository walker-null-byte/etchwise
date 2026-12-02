"""Entropy-coded scalar quantization (ECSQ) for hardwired weights.

Idea: a hardwired chip reads every weight in the same fixed order for every token, so weights can be stored
as a variable-length (Huffman) bitstream and decoded while they stream. This module provides the pieces
needed to measure how many bits per weight that costs:

* ``RandomizedHadamard``  orthogonal rotation R = diag(+-1) @ blockdiag(H_b) along the input dim
  (H_b = normalised Sylvester Hadamard of size b = largest power of two dividing n, optionally capped).
  A layer y = x W^T is computed as (x R)(W R)^T, so the chip stores Q(W R) and applies R to activations.
* ``row_steps`` / ``ecsq_rtn``  uniform scalar quantizer, step Delta_r = alpha * std(row r), codes clipped
  to +-qmax, Delta stored as 8-bit E4M3 relative to one fp32 per-tensor scale.
* ``huffman_code_lengths``  optimal length-limited prefix code (package-merge), ``canonical_codes``.
* ``code_stats``  empirical entropy, Huffman average length and the full bit budget of a code tensor.
* ``gptq``  GPTQ error compensation (Frantar et al. 2022) with a pluggable column quantizer, so the same
  routine serves the uniform ECSQ grid, group-wise affine grids and 2-D vector quantization.

numpy is required; torch is only needed for ``gptq`` and the torch paths of the helpers.
Weight matrices are ``W[out, in]``; rotation and GPTQ act along the input (column) axis.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .formats import e4m3_round, E4M3_MAX


# ------------------------------------------------------------------ Hadamard
def sylvester_hadamard(n: int) -> np.ndarray:
    """Orthonormal Sylvester Hadamard matrix of size n (n must be a power of two)."""
    if n < 1 or n & (n - 1):
        raise ValueError(f"Sylvester Hadamard needs a power of two, got {n}")
    H = np.ones((1, 1))
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


def hadamard_block_size(n: int, max_block: int | None = None) -> int:
    """Largest power of two dividing n (optionally capped at max_block)."""
    b = n & -n
    if max_block is not None:
        b = min(b, 1 << (int(max_block).bit_length() - 1))
    return b


class RandomizedHadamard:
    """R = diag(s) @ blockdiag(H_b, ..., H_b) with random signs s; orthogonal, size n x n.

    ``apply(X) = X @ R`` and ``apply_t(X) = X @ R^T`` along the last axis; X may be numpy or torch.
    """

    def __init__(self, n: int, seed: int = 0, max_block: int | None = None):
        self.n = int(n)
        self.block = hadamard_block_size(self.n, max_block)
        rng = np.random.default_rng(seed)
        self.signs = rng.choice([-1.0, 1.0], size=self.n)
        self.Hb = sylvester_hadamard(self.block)

    def matrix(self) -> np.ndarray:
        Hbd = np.kron(np.eye(self.n // self.block), self.Hb)
        return self.signs[:, None] * Hbd

    def _blockmul(self, X):
        shp = X.shape
        Xb = X.reshape(*shp[:-1], self.n // self.block, self.block)
        if _is_torch(X):
            import torch
            Hb = torch.as_tensor(self.Hb, dtype=X.dtype, device=X.device)
            return (Xb @ Hb).reshape(shp)
        return (Xb @ self.Hb).reshape(shp)

    def _signs(self, X):
        if _is_torch(X):
            import torch
            return torch.as_tensor(self.signs, dtype=X.dtype, device=X.device)
        return self.signs

    def apply(self, X):
        """X @ R  (rotate rows of W, or activations)."""
        return self._blockmul(X * self._signs(X))

    def apply_t(self, X):
        """X @ R^T  (undo the rotation)."""
        return self._blockmul(X) * self._signs(X)

    def rotate_hessian(self, H):
        """R^T H R for a Hessian H = X^T X of the layer inputs."""
        return self.apply(self.apply(H.T).T)  # apply(H^T)^T = R^T H, then (R^T H) R


def _is_torch(x) -> bool:
    return type(x).__module__.startswith("torch")


# ------------------------------------------------------------------ uniform ECSQ grid
def row_steps(W, alpha: float):
    """Per-row step Delta_r = alpha * std(W[r]) rounded to E4M3 relative to an fp32 tensor scale.

    Returns (steps float64 [rows], tensor_scale). Storage cost: 8 bits per row + 32 bits per tensor.
    """
    W = _np(W)
    sd = W.std(axis=1) * alpha
    sd = np.where(sd > 0, sd, np.max(sd) if np.max(sd) > 0 else 1.0)
    g = float(np.float32(sd.max() / E4M3_MAX))
    steps = e4m3_round(sd / g) * g
    steps = np.where(steps > 0, steps, g * 2.0 ** -9)
    return steps, g


def ecsq_rtn(W, steps, qmax: int = 31):
    """Round-to-nearest onto the uniform grid q*Delta_r, |q| <= qmax. Returns int64 codes."""
    W = _np(W)
    return np.clip(np.rint(W / steps[:, None]), -qmax, qmax).astype(np.int64)


def ecsq_dequant(codes, steps):
    return codes * np.asarray(steps)[:, None]


def _np(x):
    if _is_torch(x):
        return x.detach().double().cpu().numpy()
    return np.asarray(x, dtype=np.float64)


# ------------------------------------------------------------------ entropy coding
def entropy_bits(counts) -> float:
    """Shannon entropy (bits/symbol) of an empirical histogram."""
    c = np.asarray(counts, dtype=np.float64)
    c = c[c > 0]
    if c.size <= 1:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def huffman_code_lengths(counts, max_len: int = 12) -> np.ndarray:
    """Optimal prefix-code lengths with every length <= max_len (package-merge algorithm).

    Symbols with zero count get length 0 (not in the code). A lone symbol gets length 1.
    """
    counts = np.asarray(counts, dtype=np.int64)
    lengths = np.zeros(counts.shape, dtype=np.int64)
    used = np.flatnonzero(counts > 0)
    n = used.size
    if n == 0:
        return lengths
    if n == 1:
        lengths[used] = 1
        return lengths
    if n > 2 ** max_len:
        raise ValueError(f"{n} symbols cannot fit a prefix code with max length {max_len}")
    w = counts[used]
    order = np.argsort(w, kind="stable")
    # each item: (weight, vector of how many times each leaf occurs in it)
    leaves = [(int(w[i]), np.eye(1, n, i, dtype=np.int64)[0]) for i in order]
    packages = list(leaves)
    for _ in range(max_len - 1):
        merged = [(packages[k][0] + packages[k + 1][0], packages[k][1] + packages[k + 1][1])
                  for k in range(0, len(packages) - 1, 2)]
        packages = sorted(leaves + merged, key=lambda t: t[0])
    sel = packages[: 2 * n - 2]
    lens = np.sum([p[1] for p in sel], axis=0)
    lengths[used] = lens
    return lengths


def canonical_codes(lengths) -> np.ndarray:
    """Canonical Huffman codewords (as integers, MSB first) for given lengths; 0-length symbols get -1."""
    lengths = np.asarray(lengths, dtype=np.int64)
    codes = np.full(lengths.shape, -1, dtype=np.int64)
    order = sorted(np.flatnonzero(lengths > 0), key=lambda s: (lengths[s], s))
    code, prev = 0, 0
    for k, s in enumerate(order):
        L = lengths[s]
        if k:
            code = (code + 1) << (L - prev)
        codes[s] = code
        prev = L
    return codes


def kraft_sum(lengths) -> float:
    lengths = np.asarray(lengths)
    return float(np.sum(2.0 ** -lengths[lengths > 0].astype(np.float64)))


@dataclass
class CodeStats:
    n: int                      # number of weights
    rows: int
    alphabet: int               # distinct symbols that occur
    qmin: int
    qmax: int
    entropy: float              # bits/weight, Shannon of the per-tensor histogram
    huffman: float              # bits/weight, actual length-limited canonical Huffman average
    max_code_len: int
    scale_bits: int             # per-row scales + tensor scale
    table_bits: int             # code-length table
    total_bits: float           # Huffman payload + scales + table
    bpw: float                  # total_bits / n
    bpw_entropy: float          # same accounting with the Shannon entropy in place of Huffman
    lengths: dict = field(default_factory=dict, repr=False)

    def as_dict(self):
        d = dict(self.__dict__)
        d.pop("lengths")
        return d


def code_stats(codes, rows: int | None = None, scale_bits_per_row: int = 8, max_len: int = 12,
               tensor_scale_bits: int = 32, extra_bits: int = 0) -> CodeStats:
    """Bit budget of storing an integer code tensor with a per-tensor canonical Huffman code.

    Table cost: 8 bits for the symbol range + 4 bits per symbol in [qmin, qmax] (lengths 0..15).
    ``extra_bits`` is added verbatim (e.g. a VQ codebook).
    """
    codes = np.asarray(codes).astype(np.int64)
    rows = codes.shape[0] if rows is None else rows
    qmin, qmax = int(codes.min()), int(codes.max())
    counts = np.bincount((codes - qmin).ravel(), minlength=qmax - qmin + 1)
    n = int(counts.sum())
    H = entropy_bits(counts)
    L = huffman_code_lengths(counts, max_len)
    huff_total = int((counts * L).sum())
    scale_bits = rows * scale_bits_per_row + tensor_scale_bits
    table_bits = 8 + 4 * (qmax - qmin + 1)
    total = huff_total + scale_bits + table_bits + extra_bits
    side = scale_bits + table_bits + extra_bits
    return CodeStats(n=n, rows=rows, alphabet=int((counts > 0).sum()), qmin=qmin, qmax=qmax,
                     entropy=H, huffman=huff_total / n, max_code_len=int(L.max()),
                     scale_bits=scale_bits, table_bits=table_bits, total_bits=float(total),
                     bpw=total / n, bpw_entropy=(H * n + side) / n,
                     lengths={int(qmin + i): int(l) for i, l in enumerate(L) if l > 0})


# ------------------------------------------------------------------ GPTQ
class UniformGrid:
    """Column quantizer for GPTQ: q = clip(round(w / Delta_r), -qmax, qmax) * Delta_r (per-row step)."""
    dim = 1

    def __init__(self, steps, qmax: int = 31):
        self.steps = steps
        self.qmax = qmax

    def __call__(self, cols, w):  # w: [rows, 1] torch
        import torch
        if not torch.is_tensor(self.steps) or self.steps.device != w.device:
            self.steps = torch.as_tensor(self.steps, dtype=torch.float32, device=w.device)
        s = self.steps[:, None].to(w.dtype)
        return torch.clamp(torch.round(w / s), -self.qmax, self.qmax) * s


class AffineGrid:
    """Column quantizer for static group-wise asymmetric b-bit grids (scale [rows, groups], zero idem)."""
    dim = 1

    def __init__(self, scale, zero, bits: int, group: int):
        self.scale, self.zero, self.maxq, self.group = scale, zero, 2 ** bits - 1, group

    def __call__(self, cols, w):
        import torch
        g = cols[0] // self.group
        s = self.scale[:, g:g + 1].to(w.dtype)
        z = self.zero[:, g:g + 1].to(w.dtype)
        q = torch.clamp(torch.round(w / s) + z, 0, self.maxq)
        return (q - z) * s


def gptq(W, H, quantizer, blocksize: int = 128, percdamp: float = 0.01, act_order: bool = True):
    """GPTQ: quantize W [rows, cols] column by column, compensating the error of each column on the
    not-yet-quantized columns with the inverse Hessian (H = sum x x^T of the layer inputs, [cols, cols]).

    ``quantizer(cols, Wsub) -> Qsub`` quantizes ``quantizer.dim`` consecutive (in processing order)
    columns at once; their original indices are ``cols`` (a list of python ints). Returns the dequantized matrix (same dtype/device
    as W, float32 math). With ``quantizer.dim > 1`` act_order must be False.
    """
    import torch
    W = W.clone().float()
    H = H.clone().float().to(W.device)
    rows, ncols = W.shape
    d = getattr(quantizer, "dim", 1)
    if d > 1 and act_order:
        raise ValueError("act_order is not supported for multi-column (vector) quantizers")
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    perm = torch.argsort(torch.diag(H), descending=True) if act_order else torch.arange(ncols, device=W.device)
    W = W[:, perm]
    H = H[perm][:, perm]
    damp = percdamp * torch.mean(torch.diag(H))
    H[range(ncols), range(ncols)] += damp
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True)
    Q = torch.zeros_like(W)
    pl = perm.tolist()
    blocksize = max(d, blocksize - blocksize % d)
    for i1 in range(0, ncols, blocksize):
        i2 = min(i1 + blocksize, ncols)
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(0, i2 - i1, d):
            k2 = min(i + d, i2 - i1)
            Qsub = quantizer(pl[i1 + i:i1 + k2], W1[:, i:k2])
            for k in range(i, k2):
                q = Qsub[:, k - i]
                Q1[:, k] = q
                err = (W1[:, k] - q) / Hinv1[k, k]
                W1[:, k:] -= err[:, None] * Hinv1[k, k:][None, :]
                Err1[:, k] = err
        Q[:, i1:i2] = Q1
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    inv = torch.argsort(perm)
    return Q[:, inv]


def hessian_weighted_error(W, Q, H) -> float:
    """tr((W-Q) H (W-Q)^T): proxy for the added output MSE of the layer (sum over calibration tokens)."""
    E = W - Q
    return float(((E @ H) * E).sum())


def affine_params(W, bits: int, group: int | None = None, mse: bool = True, grid: int = 40,
                  maxshrink: float = 0.8, norm: float = 2.4):
    """Asymmetric min/max b-bit grid per (row, group) with optional clipping search (as in the GPTQ code).

    Returns (scale, zero) as float32 torch tensors [rows, n_groups]; scale is rounded to fp16 (16 bits),
    zero is an integer in [0, 2^b - 1] (b bits). ``group=None`` means one group per row.
    """
    import torch
    W = W.float()
    rows, cols = W.shape
    group = cols if group is None else group
    if cols % group:
        raise ValueError("cols must be a multiple of the group size")
    Wg = W.reshape(rows, cols // group, group)
    maxq = 2 ** bits - 1
    xmin = torch.clamp(Wg.amin(-1), max=0)
    xmax = torch.clamp(Wg.amax(-1), min=0)
    tiny = (xmax - xmin) == 0
    xmin[tiny], xmax[tiny] = -1, 1

    def params(p):
        s = ((p * (xmax - xmin)) / maxq).half().float()
        s = torch.where(s > 0, s, torch.full_like(s, 1e-8))
        z = torch.round(-p * xmin / s).clamp(0, maxq)
        return s, z

    best_s, best_z = params(1.0)
    if mse:
        def err(s, z):
            q = torch.clamp(torch.round(Wg / s[..., None]) + z[..., None], 0, maxq)
            return ((q - z[..., None]) * s[..., None] - Wg).abs().pow(norm).sum(-1)
        best = err(best_s, best_z)
        for i in range(1, int(maxshrink * grid)):
            s, z = params(1 - i / grid)
            e = err(s, z)
            m = e < best
            best = torch.where(m, e, best)
            best_s = torch.where(m, s, best_s)
            best_z = torch.where(m, z, best_z)
    return best_s, best_z


def affine_quant(W, scale, zero, bits: int):
    """Dequantized RTN onto a static group-wise affine grid (scale/zero [rows, n_groups])."""
    import torch
    rows, cols = W.shape
    g = cols // scale.shape[1]
    s = scale.repeat_interleave(g, 1)
    z = zero.repeat_interleave(g, 1)
    return (torch.clamp(torch.round(W.float() / s) + z, 0, 2 ** bits - 1) - z) * s


class VQ2Grid:
    """GPTQ column-pair quantizer for 2-D VQ: (w_j, w_j+1) / sigma_r -> nearest codeword -> * sigma_r."""
    dim = 2

    def __init__(self, codebook, sigma):
        self.codebook, self.sigma = codebook, sigma  # [K, 2] torch, [rows] torch
        self.assign = {}

    def __call__(self, cols, w):
        import torch
        u = w / self.sigma[:, None]
        idx = torch.cdist(u, self.codebook).argmin(1)
        self.assign[cols[0]] = idx
        return self.codebook[idx] * self.sigma[:, None]


def kmeans2d(X, k: int, iters: int = 30, seed: int = 0, sample: int = 400_000):
    """Plain k-means (k-means++ init) on 2-D points X [N, 2] (torch). Fitted on a random subsample."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    if X.shape[0] > sample:
        X = X[torch.randperm(X.shape[0], generator=g)[:sample].to(X.device)]
    C = X[torch.randint(X.shape[0], (1,), generator=g).to(X.device)]
    for _ in range(1, k):
        d = torch.cdist(X, C).min(1).values ** 2
        C = torch.cat([C, X[torch.multinomial(d / d.sum(), 1, generator=None)]])
    for _ in range(iters):
        a = torch.cdist(X, C).argmin(1)
        S = torch.zeros_like(C).index_add_(0, a, X)
        n = torch.bincount(a, minlength=k).float()[:, None]
        C = torch.where(n > 0, S / n.clamp(min=1), C)
    return C
