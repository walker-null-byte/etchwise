"""The ot_core generator is parameterised on the model: golden vs CXXRTL bit-exactness on small random configs whose
shapes the stories260K checkpoint never exercises (GQA, head_dim != 8, dim and hidden not powers of two, q_dim != dim,
padded rotation blocks, 1 or 2 shared multipliers, several lane counts), plus unit tests of the pieces."""
from pathlib import Path

import numpy as np
import pytest

from opentalas.transformer import golden as G, rtl, sim
from opentalas.transformer.compiler import compile_from
from opentalas.transformer.golden import GoldenCore
from opentalas.transformer.model import Config, FloatModel, random_weights
from opentalas.transformer.program import Layout

BUILD = Path(__file__).resolve().parent.parent / "build"

# name -> (config, rot, nmul, lanes[, res_bits, t_bits[, hw options[, outliers]]])
DYN = dict(dyn=("attn", "o", "ffn", "down", "head"), gdyn=True, wide_h3=True)
DYN12 = dict(DYN, pbits=12)
CASES = {
    # dim 48 = 3 x 16 (not a power of two, no padding), head_dim 12, GQA 4/2, hidden 100 -> 112, rotation block 16
    "gqa_hd12": (Config(dim=48, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=100, hidden_dim=100, max_seq_len=16),
                 16, 1, 4),
    # dim 40, explicit head_dim 20 (q_dim 80 != dim), rope theta 50000, vocab 300 (9 bit tokens), block 8, 2 multipliers
    "hd20_theta": (Config(dim=40, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=300, hidden_dim=72, max_seq_len=16,
                          rope_theta=50000.0, head_dim_override=20), 8, 2, 8),
    # dim 48 padded to 64 with block 32 (zero-filled rotation lanes), MHA with head_dim 24, 2 multipliers
    "padded_mha": (Config(dim=48, n_layers=1, n_heads=2, n_kv_heads=2, vocab_size=64, hidden_dim=90, max_seq_len=16),
                   32, 2, 2),
    # wider residual / scratch RAMs (24 bit) as needed for models with large residual outliers
    "wide24": (Config(dim=48, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=100, hidden_dim=100, max_seq_len=16),
               16, 1, 4, 24, 24),
    # per-token dynamic QUANT / SILU shifts, wide h3, on a model with injected massive activations (BOS-like token
    # with a huge residual channel and a huge gate channel), 24-bit RES / T
    "dyn_outlier24": (Config(dim=48, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=100, hidden_dim=100,
                             max_seq_len=16), 16, 1, 4, 24, 24, DYN12, True),
    # the same arithmetic at the default 16 / 20 bit widths, two multipliers, rotation block 8
    "dyn_hd20": (Config(dim=40, n_layers=2, n_heads=4, n_kv_heads=2, vocab_size=300, hidden_dim=72, max_seq_len=16,
                        rope_theta=50000.0, head_dim_override=20), 8, 2, 8, 16, 20, DYN, True),
}


def outlier_weights(cfg, w):
    """Massive activations: token 0 writes a huge value to residual channel 3 and makes gate channel 5 huge in
    layer 0 (like the attention-sink token of SmolLM2)."""
    w["tok_emb"][0, 3] = 300.0
    w["layers"][0]["w1"][5, 3] = 2.0
    w["layers"][0]["w3"][5, 3] = 2.0
    return w


def _compile(cfg, rot, seed=0, res_bits=16, t_bits=20, hw=None, outliers=False):
    w = random_weights(cfg, seed=seed + 1)
    if outliers:
        w = outlier_weights(cfg, w)
    rng = np.random.default_rng(5 + seed)
    cal = [[0] + list(map(int, rng.integers(0, cfg.vocab_size, 13))) for _ in range(8)]
    c = compile_from(cfg, w, cal, ctx=16, rot=rot, verbose=False, n_shift_cal=3, res_bits=res_bits, t_bits=t_bits,
                     hw=hw)
    return c, rng


def test_layout_derivations():
    cfg = Config(dim=288, n_layers=6, n_heads=6, n_kv_heads=6, vocab_size=32000, hidden_dim=768, max_seq_len=256)
    lay = Layout(cfg, 256)
    assert (lay.hd, lay.kv_dim, lay.K_dim, lay.K_q, lay.K_hid) == (48, 288, 320, 320, 768)
    assert lay.nsh == 8 and abs(lay.norm_c - (256 / 288) ** 0.5) < 1e-12
    assert lay.TW == 15 and lay.PW == 8 and lay.kv_depth == 6 * 256 * 288
    # stories260K shapes reproduce the original hard-wired values
    lay0 = Layout(Config(), 256)
    assert (lay0.K_dim, lay0.K_hid, lay0.nsh, lay0.norm_c, lay0.TW, lay0.PW) == (64, 192, 6, 1.0, 9, 8)
    # microcode fields hold the largest value they will be asked to encode
    assert dict(lay.fields["MV"])["rows"] >= 15 and dict(lay.fields["FWHT"])["nblk"] >= 4


def test_fwht_blocks_and_zero_fill():
    rng = np.random.default_rng(0)
    v = rng.integers(-1000, 1000, 64)
    neg = rng.random(64) < 0.5
    out = G.op_fwht(v, neg, 4, nvalid=40, rot=16)
    sv = np.where(neg, -v, v)
    sv[40:] = 0
    from opentalas.ecsq import sylvester_hadamard
    H = sylvester_hadamard(16) * 4.0
    assert np.array_equal(out.reshape(4, 16), np.rint(sv.reshape(4, 16) @ H).astype(np.int64))


def test_golden_close_to_float_on_random_model():
    """Sanity of the generalised compiler/golden on a non-trivial shape: logits track the float model."""
    cfg = CASES["gqa_hd12"][0]
    c, rng = _compile(cfg, 16)
    core = GoldenCore(c.prog, c.qm)
    fm = FloatModel(cfg, c.w)
    cache = fm.new_cache()
    ids = [int(x) for x in rng.integers(0, cfg.vocab_size, 10)]
    cors = []
    for p, t in enumerate(ids):
        g = core.step(t, p)["logits"] / 4096.0
        f = fm.step(t, p, cache)
        cors.append(np.corrcoef(g, f)[0, 1])
    assert np.mean(cors) > 0.9, cors


@pytest.mark.parametrize("name", list(CASES))
def test_rtl_bit_exact_random_config(name):
    cfg, rot, nmul, L, *more = CASES[name]
    c, rng = _compile(cfg, rot, 0, *more)
    out = BUILD / f"tf_param_{name}"
    meta = rtl.generate(c.prog, out, L=L, nmul=nmul)
    sim.build(out, meta)
    core = GoldenCore(c.prog, c.qm)
    toks = [0] + [int(x) for x in rng.integers(0, cfg.vocab_size, 5)]
    r = sim.verify(core, out, toks, trace_ops=60, trace_step=3)
    assert r["bit_exact"], r["mismatches"][:3]
    assert r["tok_match"] == r["logit_match"] == r["kv_match"] == len(toks) and r["trace_ok"]
    for f in ("design.cc", "design.h", "sim.bin"):
        (out / f).unlink(missing_ok=True)
