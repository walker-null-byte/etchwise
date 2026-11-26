"""opentalas command line."""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path
import numpy as np


def compile_model(model, fmt, out, calib=None, F=16, n_vectors=256):
    """Compile an MLP (opentalas.ir.MLP or path) to Verilog in `out`. Returns the HWModel."""
    from .frontend import load_model, load_calib
    from .golden import build_hw
    from .rtl import write_design
    if isinstance(model, (str, Path)):
        path = Path(model)
        m = load_model(path)
        if calib is None and path.suffix == ".npz" and "calib" in np.load(path).files:
            calib = np.load(path)["calib"]
    else:
        m = model
    if isinstance(calib, (str, Path)):
        calib = load_calib(calib)
    if calib is None:
        print("warning: no calibration data given; using synthetic N(0,1) inputs", file=sys.stderr)
        calib = np.random.default_rng(0).normal(size=(512, m.in_dim))
    hw = build_hw(m, fmt, calib, F=F)
    write_design(hw, out, test_X=calib, n_vectors=n_vectors)
    return hw


def cmd_estimate(a):
    from .frontend import load_hf_config
    from .estimate import estimate, format_table
    spec = load_hf_config(a.config)
    tpp = a.tpp
    try:
        tpp = float(tpp)
    except ValueError:
        pass
    fmt = a.format
    try:
        fmt = float(fmt)
    except ValueError:
        pass
    if a.arch == "stream-rom":
        from .estimate import bits_for
        from .arch.stream_rom import StreamROMConfig, estimate_stream_rom, format_stream_table
        cfg = StreamROMConfig(bpw=a.bpw if a.bpw is not None else bits_for(fmt), embed_bpw=a.embed_bpw,
                              tps=a.tps, clock_ghz=a.clock, kv=a.kv, kv_bits=a.kv_bits, ctx=a.context,
                              embed=a.embed, cell=a.cell, cell_bits=a.cell_bits, corner=a.corner, lane=a.lane,
                              lpddr_gbps=a.lpddr_gbps, eng_nre_usd=a.eng_nre)
        rows = estimate_stream_rom(spec, a.nodes, cfg, a.max_die, a.volume, a.custom_mask_frac)
        print(format_stream_table(rows, spec, cfg, a.volume, a.max_die))
    else:
        rows = estimate(spec, fmt, a.nodes, a.context, a.volume, a.max_die, tpp, a.kv_bits,
                        tokens_per_s=a.tps, custom_mask_fraction=a.custom_mask_frac)
        print(format_table(rows, spec, a.format, a.context, a.volume, a.max_die))
    if a.partition:
        for r in rows:
            if r["node"] in a.partition.split(","):
                print(f"\nPartition at {r['node']}:")
                for d in r["dies"]:
                    names = [n for n, _ in d.items]
                    print(f"  die {d.index}: {d.area:7.1f} mm2  {names[0]} .. {names[-1]} ({len(names)} stages)")


def cmd_compile(a):
    hw = compile_model(a.model, a.format, a.out, a.calib, a.F)
    man = json.loads((Path(a.out) / "manifest.json").read_text())
    print(f"compiled {a.model} -> {a.out}/design.v  ({man['total_nonzero']}/{man['total_params']} nonzero weights, "
          f"{len(hw.layers)} layers)")


def cmd_sim(a):
    from .sim import run_sim
    r = run_sim(a.dir, rebuild=not a.no_build)
    print(f"RTL vs golden: {r['match']}/{r['n']} vectors bit-exact")
    return 0 if r["bit_exact"] else 1


def cmd_synth(a):
    from .synth import synthesize, format_report
    print(format_report(synthesize(a.dir), a.dir))


def cmd_demo(a):
    import importlib.util
    f = Path(__file__).resolve().parent.parent / "examples" / "digits_demo.py"
    if not f.exists():
        print("examples/digits_demo.py not found (install in editable mode from the repo)", file=sys.stderr)
        return 2
    spec = importlib.util.spec_from_file_location("digits_demo", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.main(a.out)


def cmd_transformer(a):
    from .transformer.flow import run_flow
    run_flow(a.model, a.out, lanes=a.lanes, alpha=a.alpha, ctx=a.ctx, steps=a.steps, do_sim=not a.no_sim,
             do_synth=not a.no_synth, n_held=a.held, rot=a.rot, nmul=a.nmul, tok=a.tok, data=a.data,
             do_quality=not a.no_quality, n_cal=a.n_cal, n_shift_cal=a.n_shift_cal, trace_ops=a.trace_ops,
             reuse=a.reuse, res_bits=a.res_bits, t_bits=a.t_bits,
             hw=dict(dyn=tuple(s for s in a.dyn.split(",") if s), gdyn=a.gdyn, wide_h3=a.wide_h3, pbits=a.pbits))


def main(argv=None):
    p = argparse.ArgumentParser(prog="opentalas", description="Compile NNs to hardwired-weight Verilog; estimate chip cost.")
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="area/cost estimate for an HF-style config")
    e.add_argument("--config", required=True)
    e.add_argument("--format", default="nvfp4", help="mxfp4|nvfp4|int4|<bits>")
    e.add_argument("--nodes", default="all")
    e.add_argument("--context", type=int, default=8192)
    e.add_argument("--volume", type=int, default=100000)
    e.add_argument("--max-die", type=float, default=400.0)
    e.add_argument("--tpp", default="taalas-anchor", help="taalas-anchor|measured|<transistors per param>")
    e.add_argument("--kv-bits", type=int, default=16)
    e.add_argument("--tps", type=float, default=100.0, help="target tokens/s (power, die-to-die bandwidth)")
    e.add_argument("--custom-mask-frac", type=float, default=1.0,
                   help="fraction of a full mask set re-spun for each extra die design (1.0 = full set)")
    e.add_argument("--partition", default="", help="comma list of nodes to print the die partition for")
    e.add_argument("--arch", default="taalas-anchor", choices=["taalas-anchor", "stream-rom"],
                   help="taalas-anchor: transistors/param model (default); stream-rom: ROM + lanes + KV model")
    e.add_argument("--bpw", type=float, default=None, help="stream-rom: bits/weight of block linears (default: --format)")
    e.add_argument("--embed-bpw", type=float, default=8.0,
                   help="stream-rom: bits/weight of embeddings/LM head (default 8, as in the quality study; use the same "
                        "value as --bpw to reproduce the old all-ECSQ accounting)")
    e.add_argument("--clock", type=float, default=1.0, help="stream-rom: lane clock, GHz")
    e.add_argument("--kv", default="sram", choices=["sram", "lpddr"], help="stream-rom: KV cache placement")
    e.add_argument("--lpddr-gbps", type=float, default=68.0, help="stream-rom: LPDDR bandwidth budget per die")
    e.add_argument("--embed", default="rom", choices=["rom", "external"], help="stream-rom: input embedding placement")
    e.add_argument("--cell", default="binary", choices=["binary", "onehot"], help="stream-rom: ROM cell")
    e.add_argument("--cell-bits", type=int, default=3, help="stream-rom: bits per one-hot cell")
    e.add_argument("--corner", default="central", choices=["opt", "central", "pess", "sky130_1l", "sky130_2l"],
                   help="stream-rom: ROM/datapath corner. central = primary (default). opt, sky130_1l, sky130_2l are OPTIMISTIC "
                        "sensitivities (they predict the Taalas HC1 config at ~497 mm2 vs the real 815; see arch/rom.py), "
                        "pess is a pessimistic one")
    e.add_argument("--eng-nre", type=float, default=None,
                   help="stream-rom: engineering NRE per first die design, USD (design+verification+IP); default = "
                        "assumed per-node value in nodes.py")
    e.add_argument("--lane", default=None, choices=["nvfp4", "ecsq", "sq", "sq4", "vq4", "vq6", "vq8"],
                   help="stream-rom: lane type (default nvfp4 if bpw>=4.5 else ecsq)")
    e.set_defaults(fn=cmd_estimate)
    c = sub.add_parser("compile", help="compile a model file to Verilog")
    c.add_argument("--model", required=True)
    c.add_argument("--format", default="mxfp4", choices=["mxfp4", "nvfp4", "int4"])
    c.add_argument("--out", required=True)
    c.add_argument("--calib", default=None)
    c.add_argument("--F", type=int, default=16)
    c.set_defaults(fn=cmd_compile)
    s = sub.add_parser("sim", help="CXXRTL simulate build dir and compare with golden")
    s.add_argument("dir")
    s.add_argument("--no-build", action="store_true")
    s.set_defaults(fn=cmd_sim)
    y = sub.add_parser("synth", help="Yosys synthesis of build dir")
    y.add_argument("dir")
    y.set_defaults(fn=cmd_synth)
    d = sub.add_parser("demo", help="end-to-end digits demo")
    d.add_argument("--out", default="build/digits")
    d.set_defaults(fn=cmd_demo)
    t = sub.add_parser("transformer", help="Llama-style transformer: compile -> golden -> RTL -> sim -> synth")
    t.add_argument("--model", required=True, help="llama2.c checkpoint (models/stories260K.pt) or a HuggingFace Llama directory (golden-model quality only)")
    t.add_argument("--out", required=True)
    t.add_argument("--lanes", type=int, default=4, help="matvec lanes (weights per clock), power of two")
    t.add_argument("--alpha", type=float, default=0.55, help="ECSQ step = alpha * row std (bits/weight vs quality)")
    t.add_argument("--ctx", type=int, default=256, help="KV cache depth / max sequence in the RTL")
    t.add_argument("--steps", type=int, default=64, help="consecutive decode steps checked in RTL simulation")
    t.add_argument("--held", type=int, default=40, help="held-out stories for perplexity")
    t.add_argument("--no-sim", action="store_true")
    t.add_argument("--no-synth", action="store_true")
    t.add_argument("--no-quality", action="store_true", help="skip the perplexity / top-1 evaluation")
    t.add_argument("--rot", type=int, default=64, help="rotation (FWHT) block, power of two; inputs are zero padded to it")
    t.add_argument("--nmul", type=int, default=1, choices=[1, 2], help="shared multipliers in the vector unit")
    t.add_argument("--tok", default=None, help="sentencepiece model (default: tok512.model next to --model)")
    t.add_argument("--data", default=None, help="TinyStories text (default: TinyStoriesV2-GPT4-valid.txt next to --model)")
    t.add_argument("--reuse", action="store_true", help="reuse OUT/compiled.pkl (skips compile and quality)")
    t.add_argument("--res-bits", type=int, default=16, help="residual RAM width (saturating)")
    t.add_argument("--t-bits", type=int, default=20, help="vector scratch RAM width (saturating)")
    t.add_argument("--n-cal", type=int, default=150, help="calibration stories")
    t.add_argument("--n-shift-cal", type=int, default=12, help="stories used to calibrate QUANT shifts")
    t.add_argument("--trace-ops", type=int, default=60, help="ops of one decode step compared op-by-op against golden")
    t.add_argument("--dyn", default="", help="comma list of matvec input sites (attn,o,ffn,down,head) whose QUANT uses a "
                                             "per-token dynamic power-of-two shift; 'attn,o,ffn,down,head' for all")
    t.add_argument("--gdyn", action="store_true", help="per-token dynamic SILU gate shift")
    t.add_argument("--wide-h3", action="store_true", help="t_bits-wide h3 (w3 output) and gate target")
    t.add_argument("--pbits", type=int, default=8, help="softmax probability width (8..16 bits)")
    t.set_defaults(fn=cmd_transformer)
    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
