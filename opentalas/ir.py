"""Model IR: float MLP (input) and hardware integer MLP (output of golden.build_hw)."""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Layer:
    W: np.ndarray          # (out, in) float
    b: np.ndarray          # (out,) float
    relu: bool = True      # ReLU after this layer (False for the final layer)


@dataclass
class MLP:
    layers: list
    name: str = "mlp"

    @property
    def in_dim(self):
        return self.layers[0].W.shape[1]

    def forward(self, X, weights=None):
        """Float forward; `weights` optionally overrides the W of each layer."""
        h = np.asarray(X, dtype=np.float64)
        for i, L in enumerate(self.layers):
            W = L.W if weights is None else weights[i]
            h = h @ W.T + L.b
            if L.relu:
                h = np.maximum(h, 0)
        return h


@dataclass
class HWLayer:
    in_dim: int
    out_dim: int
    block_size: int
    codes: np.ndarray      # (out,in) int, m = 2*value
    S: np.ndarray          # (out, n_blocks) int64 hardwired block-scale constants
    B: np.ndarray          # (out,) int64 bias in the accumulator domain
    M: int                 # requant multiplier (0 for final layer)
    sh: int                # requant shift (0 for final layer)
    relu: bool
    final: bool
    in_scale: float
    out_scale: float       # 0 for final layer
    xmax: int              # worst-case |input| of this layer (128 for int8, 127 after ReLU)


@dataclass
class HWModel:
    name: str
    fmt: str
    F: int
    in_scale: float
    layers: list
    bits_per_weight: float
    meta: dict = field(default_factory=dict)
