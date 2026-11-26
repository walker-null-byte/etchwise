"""Yosys area of ot_core for a model (ROM/RAM blackboxed), for before/after comparisons of the arithmetic.

  PYTHONPATH=<source tree> python research/transformer/area.py --model models/stories260K.pt --out build/area_new \
      [--hw dyn]   # hardware is the same for static and dynamic programs; --hw only changes the microcode
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from opentalas.transformer import rtl, synth
from opentalas.transformer.compiler import compile_model


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tok", default=None)
    ap.add_argument("--data", default="models/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--nmul", type=int, default=1)
    ap.add_argument("--n-cal", type=int, default=40)
    ap.add_argument("--res-bits", type=int, default=16)
    ap.add_argument("--t-bits", type=int, default=20)
    ap.add_argument("--hw", default="", help="'dyn': all QUANT sites + SILU dynamic, wide h3")
    ap.add_argument("--pbits", type=int, default=8)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(alpha=0.55, ctx=256, cache=out / "calib.pkl", n_cal=a.n_cal, n_shift_cal=2, verbose=False,
              res_bits=a.res_bits, t_bits=a.t_bits, tok=a.tok, data=a.data)
    if a.hw == "dyn":
        kw["hw"] = dict(dyn=("attn", "o", "ffn", "down", "head"), gdyn=True, wide_h3=True, pbits=a.pbits)
    c = compile_model(a.model, **kw)
    meta = rtl.generate(c.prog, out, L=a.lanes, nmul=a.nmul)
    meta["n_layers"], meta["vocab"] = c.cfg.n_layers, c.cfg.vocab_size
    t0 = time.time()
    res = synth.synthesize(out, meta)
    print(synth.format_report(res))
    print(f"synthesis {time.time() - t0:.0f}s")
    B = res["blocks"]
    summ = {k: dict(gates=B[k]["gates"], ff=B[k]["n_ff"], transistors=B[k]["transistors"]) for k in B}
    summ["glue"] = res["glue_transistors"]
    (out / "area_summary.json").write_text(json.dumps(summ, indent=1))
    for f in out.glob("rom_*"):
        f.unlink()


if __name__ == "__main__":
    main()
