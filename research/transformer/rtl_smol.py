"""RTL (CXXRTL) vs golden for a few decode steps of a big model (SmolLM2-135M), reusing an attrib.py compile.

  python research/transformer/rtl_smol.py --model build/smollm2 --out build/attr_smol --build build/rtl_smol \
      --res-bits 20 --t-bits 20 --dyn attn,o,ffn,down,head --gdyn --wide-h3 --pbits 12 --lanes 64 --steps 4
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from opentalas.transformer import rtl, sim
from opentalas.transformer.golden import GoldenCore
from opentalas.transformer.model import load_tokenizer
from research.transformer.attrib import variant_program


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="attrib.py output dir (compiled.pkl, stats)")
    ap.add_argument("--build", required=True)
    ap.add_argument("--tok", default=None)
    ap.add_argument("--data", default="models/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--res-bits", type=int, default=20)
    ap.add_argument("--t-bits", type=int, default=20)
    ap.add_argument("--n-shift-cal", type=int, default=12)
    ap.add_argument("--dyn", default="")
    ap.add_argument("--gdyn", action="store_true")
    ap.add_argument("--wide-h3", action="store_true")
    ap.add_argument("--pbits", type=int, default=8)
    ap.add_argument("--lanes", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--opt", default="-O1")
    a = ap.parse_args(argv)
    T = {}
    t0 = time.time()
    base = pickle.loads((Path(a.out) / "compiled.pkl").read_bytes())
    prog = variant_program(a, base)
    T["program"] = time.time() - t0
    b = Path(a.build)
    t0 = time.time()
    meta = rtl.generate(prog, b, L=a.lanes)
    meta["n_layers"], meta["vocab"] = prog.cfg.n_layers, prog.cfg.vocab_size
    for f in b.glob("rom_*.hex"):                    # the simulation loads rom_*.bin at run time
        f.unlink()
    T["rtl_gen"] = time.time() - t0
    sp = load_tokenizer(a.tok or Path(a.model) / "tokenizer.json")
    prompt = [sp.bos_id()] + sp.encode("Once upon a time")
    core = GoldenCore(prog, prog.qm)
    t0 = time.time()
    toks, lg = list(prompt), None
    for p in range(a.steps):
        if p >= len(toks):
            toks.append(int(np.argmax(lg)))
        lg = core.step(toks[p], p)["logits"]
    toks = toks[:a.steps]
    T["golden_chain"] = time.time() - t0
    t0 = time.time()
    sim.build(b, meta, opt=a.opt, log=print)
    T["sim_build"] = time.time() - t0
    core = GoldenCore(prog, prog.qm)
    t0 = time.time()
    r = sim.verify(core, b, toks, trace_ops=0)
    T["verify"] = time.time() - t0
    r.pop("mismatches", None)
    r["seconds"] = T
    r["tokens"] = toks
    r["lanes"] = a.lanes
    print(json.dumps(r, indent=1, default=str))
    (b / "rtl_vs_golden.json").write_text(json.dumps(r, indent=1, default=str))
    for pat in ("design.cc", "design.h", "sim.bin", "rom_*.bin"):
        for f in b.glob(pat):
            f.unlink()


if __name__ == "__main__":
    main()
