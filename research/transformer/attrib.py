"""Error attribution of the integer golden model (= ot_core RTL) against float + ECSQ.

Uses ``opentalas.transformer.batch.BatchCore``: every integer approximation of the core is a mechanism that can be
switched to its ideal (real-arithmetic) version; with all mechanisms ideal the core is float + ECSQ.

  python research/transformer/attrib.py --model build/smollm2 --out build/attr_smol --res-bits 24 --t-bits 24 \
      --n-cal 64 --held 24 base loo only kinds layers:a8r,a8c

Results are appended to OUT/attrib.json (one entry per experiment); float / float+ECSQ references are cached.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from opentalas.transformer.batch import BatchCore, MECHS, KINDS, perplexity
from opentalas.transformer.compiler import compile_model, load_data, default_paths
from opentalas.transformer.model import FloatModel, load_checkpoint, load_hf_llama


def load_weights(model):
    return (load_hf_llama if Path(model).is_dir() else load_checkpoint)(model)


def get_compiled(a, log=print):
    """Compile (or reuse OUT/compiled.pkl: the Program, which carries qm / scales / layout)."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pk = out / "compiled.pkl"
    if pk.exists() and not a.recompile:
        prog = pickle.loads(pk.read_bytes())
        log(f"reused {pk}")
        return prog
    t0 = time.time()
    c = compile_model(a.model, alpha=a.alpha, ctx=a.ctx, cache=out / "calib.pkl", n_cal=a.n_cal,
                      n_shift_cal=a.n_shift_cal, verbose=True, rot=a.rot, res_bits=a.res_bits, t_bits=a.t_bits,
                      tok=a.tok, data=a.data, n_held=a.held, **compile_opts(a))
    log(f"compiled in {time.time() - t0:.0f}s")
    pk.write_bytes(pickle.dumps(c.prog))
    return c.prog


def compile_opts(a):
    return {}


def variant_program(a, base, log=print):
    """Rebuild the program of the quantised model ``base.qm`` with the hardware options of this run (cheap: scales and
    the QUANT shift calibration only; the ECSQ weights are reused)."""
    from opentalas.transformer.compiler import program_from, scales_for
    from opentalas.transformer.program import Layout
    t0 = time.time()
    d = load_data(a.model, n_cal=a.n_shift_cal, n_held=0, tok=a.tok, data=a.data)
    hw = hw_of(a)
    lay = Layout(base.cfg, a.ctx, rot=base.lay.rot, res_bits=a.res_bits, t_bits=a.t_bits, pbits=hw["pbits"])
    sc = scales_for(base.cfg, load_stats(a), base.scales.margin, lay, hw)
    assert np.allclose(np.asarray(sc.sv8, dtype=float), np.asarray(base.scales.sv8, dtype=float))   # folded into wo
    prog = program_from(base.cfg, base.qm, sc, d["cal"], a.ctx, lay, hw=hw)
    log(f"program rebuilt in {time.time() - t0:.0f}s (hw={hw}, res_bits={a.res_bits}, t_bits={a.t_bits}); "
        f"qsh {sorted(set(prog.qsh.values()))}")
    return prog


def hw_of(a):
    return dict(dyn=tuple(a.dyn.split(",")) if a.dyn else (), gdyn=a.gdyn, wide_h3=a.wide_h3, pbits=a.pbits)


def load_stats(a):
    sp = Path(a.out) / "stats.pkl"
    if not sp.exists():
        H, st = pickle.loads((Path(a.out) / "calib.pkl").read_bytes())
        del H
        sp.write_bytes(pickle.dumps(st))
    return pickle.loads(sp.read_bytes())


class Runner:
    def __init__(self, a, prog, held, log=print):
        self.a, self.prog, self.held, self.log = a, prog, held, log
        self.out = Path(a.out)
        self.res_path = self.out / "attrib.json"
        self.results = json.loads(self.res_path.read_text()) if self.res_path.exists() else {}
        self.n_tok = sum(len(s) - 1 for s in held)

    def save(self):
        """Merge into the file (several runs may write the same OUT directory concurrently)."""
        cur = json.loads(self.res_path.read_text()) if self.res_path.exists() else {}
        cur.update(self.results)
        self.results = cur
        tmp = self.res_path.with_suffix(f".tmp{id(self)}")
        tmp.write_text(json.dumps(cur, indent=1))
        tmp.replace(self.res_path)

    def ppl(self, key, **kw):
        key = f"{self.a.tag}/{key}" if self.a.tag else key
        if key in self.results and not self.a.force:
            return self.results[key]["ppl"]
        t0 = time.time()
        per = []
        p = perplexity(BatchCore(self.prog, self.prog.qm, **kw), self.held, per_seq=per)
        self.results[key] = dict(ppl=p, n_tok=self.n_tok, sec=time.time() - t0,
                                 ideal=sorted(kw.get("ideal", ())), only=None if kw.get("only") is None else sorted(kw["only"]))
        self.save()
        self.log(f"  {key:40s} ppl {p:9.4f}   ({time.time() - t0:.0f}s)")
        return p

    def float_refs(self):
        if "float" in self.results and not self.a.force:
            return
        cfg, w = load_weights(self.a.model)
        fm = FloatModel(cfg, w)
        nll = 0.0
        for ids in self.held:
            lg = fm.forward_seq(list(ids[:-1]))
            lg = lg - lg.max(1, keepdims=True)
            tgt = np.asarray(ids[1:])
            nll += float((np.log(np.exp(lg).sum(1)) - lg[np.arange(len(tgt)), tgt]).sum())
        self.results["float"] = dict(ppl=math.exp(nll / self.n_tok), n_tok=self.n_tok)
        self.save()
        self.log(f"  {'float':40s} ppl {self.results['float']['ppl']:9.4f}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tok", default=None)
    ap.add_argument("--data", default="models/TinyStoriesV2-GPT4-valid.txt")
    ap.add_argument("--alpha", type=float, default=0.55)
    ap.add_argument("--ctx", type=int, default=256)
    ap.add_argument("--rot", type=int, default=64)
    ap.add_argument("--res-bits", type=int, default=16)
    ap.add_argument("--t-bits", type=int, default=20)
    ap.add_argument("--n-cal", type=int, default=150)
    ap.add_argument("--n-shift-cal", type=int, default=12)
    ap.add_argument("--held", type=int, default=40)
    ap.add_argument("--recompile", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tag", default="", help="variant name (prefix of the result keys)")
    ap.add_argument("--dyn", default="", help="comma list of site kinds with per-token dynamic QUANT shift")
    ap.add_argument("--keep-program", action="store_true", help="use the pickled program as is (no rebuild)")
    ap.add_argument("--gdyn", action="store_true", help="per-token dynamic SILU gate shift")
    ap.add_argument("--wide-h3", action="store_true", help="t_bits-wide h3 and gate target")
    ap.add_argument("--pbits", type=int, default=8, help="softmax probability width")
    ap.add_argument("exps", nargs="*", default=["base"])
    a = ap.parse_args(argv)
    prog = get_compiled(a)
    if not a.keep_program:
        prog = variant_program(a, prog)
    d = load_data(a.model, n_cal=0, n_held=a.held, tok=a.tok, data=a.data)
    R = Runner(a, prog, d["held"])
    print(f"eval: {len(d['held'])} sequences, {R.n_tok} tokens")
    for e in a.exps:
        if e == "g":
            R.ppl("golden")
        elif e == "base":
            R.float_refs()
            R.ppl("golden")
            R.ppl("float_ecsq", ideal=MECHS)
        elif e == "loo":                         # all exact except one mechanism (gain from fixing it)
            for m in MECHS:
                R.ppl(f"loo:{m}", ideal=[m])
        elif e == "only":                        # only one mechanism exact (its cost alone)
            for m in MECHS:
                R.ppl(f"only:{m}", only=[m])
        elif e == "kinds":                       # int8 activation quantisation by input site kind
            for k in KINDS:
                R.ppl(f"loo:a8.{k}", ideal=[f"a8r.{k}", f"a8c.{k}"])
                R.ppl(f"only:a8.{k}", only=[f"a8r.{k}", f"a8c.{k}"])
        elif e.startswith("layers:"):            # per layer, leave-one-out and only, for the given mechanisms
            ms = e.split(":", 1)[1].split(",")
            for l in range(prog.cfg.n_layers + 1):
                R.ppl(f"loo:{'+'.join(ms)}@{l}", ideal=[f"{m}@{l}" for m in ms])
        elif e.startswith("ideal:"):             # arbitrary set made ideal
            ms = e.split(":", 1)[1].split(",")
            R.ppl(f"loo:{'+'.join(ms)}", ideal=ms)
        elif e.startswith("onlyset:"):
            ms = e.split(":", 1)[1].split(",")
            R.ppl(f"only:{'+'.join(ms)}", only=ms)
        else:
            raise SystemExit(f"unknown experiment {e}")
    import resource
    print(f"peak RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.2f} GB")


if __name__ == "__main__":
    sys.exit(main())
