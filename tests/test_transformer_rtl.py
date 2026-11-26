"""Huffman stream round trip and a short bit-exact RTL simulation (skipped if the model is not downloaded)."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from opentalas.arch import lanes
from opentalas.transformer import rtl, sim
from opentalas.transformer.golden import GoldenCore

MODEL = Path(__file__).resolve().parent.parent / "models" / "stories260K.pt"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="models/stories260K.pt not downloaded")


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    from opentalas.transformer.compiler import compile_model
    cache = Path(__file__).resolve().parent.parent / "build" / "tf_test_calib.pkl"
    # small calibration set keeps the default test run short; quality is not asserted here
    return compile_model(MODEL, alpha=0.55, ctx=64, cache=cache, n_cal=40, n_shift_cal=2, verbose=False)


def test_huffman_stream_roundtrip_random():
    rng = np.random.default_rng(0)
    probs = {q: float(np.exp(-abs(q) / 2.0)) for q in range(-12, 13)}
    z = sum(probs.values())
    probs = {q: v / z for q, v in probs.items()}
    code = lanes.build_code(probs, lmax=12)
    qs = [[int(v) for v in rng.choice(list(probs), size=300, p=list(probs.values()))] for _ in range(4)]
    stim, qtrace = lanes.dec_stimulus(code, 16, qs)
    for w in range(4):
        assert [qtrace[2 + i][w] for i in range(300)] == qs[w]


@needs_model
def test_weight_streams_decode_to_codes(compiled):
    """The per-lane ROM bitstreams the compiler emits decode (with the Python model of ot_huffdec) to the codes."""
    prog, L, F = compiled.prog, 4, 16
    streams = prog.weight_streams(L, F)
    syms = prog.lane_symbols(L)
    for w in range(L):
        words = streams[w][0]
        dec = lanes.DecModel(compiled.qm.code, F)
        ptr = 0
        out = []
        for _ in range(2):
            dec.step(1, 0, words[ptr]); ptr += 1
        for i in range(2000):                                   # first 2000 symbols of each lane are enough
            if dec.fetch(0, 1):
                nxt = words[ptr]; ptr += 1
            else:
                nxt = 0
            dec.step(0, 1, nxt)
            out.append(dec.q)
        assert out == [int(v) for v in syms[w][:2000]]


@needs_model
def test_rtl_bit_exact_short(compiled, tmp_path):
    out = Path(__file__).resolve().parent.parent / "build" / "tf_test_rtl"
    meta = rtl.generate(compiled.prog, out, L=4)
    meta["n_layers"], meta["vocab"] = compiled.cfg.n_layers, compiled.cfg.vocab_size
    sim.build(out, meta)
    sp = compiled.data["sp"]
    toks = [sp.bos_id()] + sp.encode("Once upon a time")
    core = GoldenCore(compiled.prog, compiled.qm)
    r = sim.verify(core, out, toks[:3], trace_ops=45, trace_step=2)
    assert r["bit_exact"], r["mismatches"][:3]
    assert r["tok_match"] == r["logit_match"] == r["kv_match"] == 3 and r["trace_ok"]
    for f in ("design.cc", "design.h", "sim.bin"):
        (out / f).unlink(missing_ok=True)
