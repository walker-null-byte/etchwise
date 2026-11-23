"""Pipeline-partition a model's stages across dies under a max die area."""
from __future__ import annotations
import math
from dataclasses import dataclass, field


@dataclass
class Die:
    index: int
    items: list = field(default_factory=list)   # (name, area_mm2)
    area: float = 0.0


def split_oversize(items, max_die):
    """Items bigger than a die are tensor-sliced into k equal slices. Returns (items, slice_counts)."""
    out, slices = [], {}
    for name, a in items:
        if a > max_die:
            k = math.ceil(a / max_die)
            slices[name] = k
            out += [(f"{name}[{i + 1}/{k}]", a / k) for i in range(k)]
        else:
            out.append((name, a))
    return out, slices


def _greedy(items, cap):
    dies, cur, tot = [], [], 0.0
    for it in items:
        if cur and tot + it[1] > cap + 1e-9:
            dies.append(cur)
            cur, tot = [], 0.0
        cur.append(it)
        tot += it[1]
    if cur:
        dies.append(cur)
    return dies


def partition(items, max_die: float):
    """Contiguous pipeline partition. items: ordered [(name, area_mm2)].
    1) greedy fill at max_die gives the minimum die count n; 2) binary-search the smallest
    capacity that still yields <= n dies, which balances the dies. Returns (dies, slice_counts)."""
    items, slices = split_oversize(items, max_die)
    n = len(_greedy(items, max_die))
    lo, hi = max(a for _, a in items), max_die
    for _ in range(60):
        mid = (lo + hi) / 2
        if len(_greedy(items, mid)) <= n:
            hi = mid
        else:
            lo = mid
    groups = _greedy(items, hi)
    dies = [Die(i, g, sum(a for _, a in g)) for i, g in enumerate(groups)]
    return dies, slices


def interdie_bandwidth(spec, dies, slices, tokens_per_s, act_bytes=2):
    """GB/s on each die-to-die link of the pipeline: hidden_size * bytes * tokens/s.
    A tensor-sliced stage must broadcast the activation to, and reduce partial sums from, k slices,
    so adjacent links are scaled by k (first-order estimate)."""
    base = spec.hidden_size * act_bytes * tokens_per_s / 1e9
    links = []
    for i in range(len(dies) - 1):
        k = 1
        for name, _ in dies[i].items + dies[i + 1].items:
            b = name.split("[")[0]
            k = max(k, slices.get(b, 1))
        links.append(base * k)
    return links
