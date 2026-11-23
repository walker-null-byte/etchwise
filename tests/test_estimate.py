from pathlib import Path
import pytest
from opentalas.frontend import load_hf_config
from opentalas.estimate import param_breakdown, estimate
from opentalas.chiplet import partition

CFG = Path(__file__).resolve().parent.parent / "examples" / "configs"


def params(n):
    return param_breakdown(load_hf_config(CFG / n))["total"]


def test_param_counts():
    assert abs(params("llama-3.1-8b.json") / 1e9 - 8.03) < 0.01
    assert abs(params("llama-3.2-1b.json") / 1e9 - 1.24) < 0.01
    assert abs(params("llama-3.2-3b.json") / 1e9 - 3.21) < 0.01
    assert 26.5 < params("gemma-3-27b.json") / 1e9 < 27.6


def test_chiplet_respects_max_die():
    spec = load_hf_config(CFG / "llama-3.1-8b.json")
    for node in ["N6", "28nm"]:
        r = estimate(spec, "nvfp4", [node], max_die=400)[0]
        assert all(d.area <= 400 + 1e-6 for d in r["dies"])
        assert r["n_dies"] >= r["total_mm2"] / 400
    dies, sl = partition([(f"l{i}", 100.0) for i in range(10)] + [("big", 900.0)], 400.0)
    assert all(d.area <= 400 + 1e-6 for d in dies) and sl == {"big": 3}
    assert abs(sum(d.area for d in dies) - 1900) < 1e-6


def test_estimate_monotonic():
    spec = load_hf_config(CFG / "llama-3.2-1b.json")
    rows = {r["node"]: r for r in estimate(spec, "mxfp4", "all")}
    assert rows["N6"]["total_mm2"] < rows["28nm"]["total_mm2"] < rows["130nm"]["total_mm2"]
