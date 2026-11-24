"""CXXRTL build/run of ot_core and bit-exact comparison with the integer golden model.

The C++ harness runs a command script:
  S tok pos            normal decode step -> token, cycle count, logits (LG RAM), KV rows written at ``pos``
  T tok pos nops       single-step mode: after each of the first ``nops`` ops dump RES, T, XQ via the debug port
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

from ..sim import cxxrtl_include
from ..synth import run_yosys
from .golden import GoldenCore

HARNESS = r'''#include <cstdio>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <string>
#include "design.h"
using namespace std;
int main(int argc, char** argv) {
  if (argc < 3) return 2;
  ifstream fin(argv[1]); ofstream fo(argv[2]);
  const int CTX = @CTX@, NL = @NL@, VOCAB = @VOCAB@;
  cxxrtl_design::p_ot__core t;
  auto tick = [&]() { t.p_clk.set<bool>(false); t.step(); t.p_clk.set<bool>(true); t.step(); };
  auto dbg = [&](int sel, int addr) -> int32_t {
    t.p_dbg__sel.set<uint32_t>(sel); t.p_dbg__addr.set<uint32_t>(addr); t.step();
    return (int32_t)t.p_dbg__data.get<uint32_t>();
  };
  t.p_rst.set<bool>(true); t.p_start.set<bool>(false); t.p_dbg__step.set<bool>(false); t.p_dbg__go.set<bool>(false);
  tick(); tick(); t.p_rst.set<bool>(false); tick();
  string cmd; long total_cycles = 0;
  while (fin >> cmd) {
    int tok, pos, nops = 0;
    fin >> tok >> pos;
    if (cmd == "T") fin >> nops;
    bool trace = cmd == "T";
    t.p_token__in.set<uint32_t>(tok); t.p_pos__in.set<uint32_t>(pos);
    t.p_dbg__step.set<bool>(trace);
    t.p_start.set<bool>(true); tick(); t.p_start.set<bool>(false);
    long cyc = 1; int opi = 0;
    while (!t.p_done.get<bool>()) {
      if (trace && t.p_dbg__wait.get<bool>()) {
        if (opi < nops) {
          fo << "OP " << opi << " " << (int)t.p_dbg__pc.get<uint32_t>() << "\n";
          fo << "R"; for (int i = 0; i < 64; i++) { int v = dbg(0, i) & 0xffff; if (v & 0x8000) v -= 65536; fo << " " << v; } fo << "\n";
          fo << "T"; for (int i = 0; i < 1024; i++) fo << " " << dbg(1, i); fo << "\n";
          fo << "X"; for (int i = 0; i < 192; i++) { int v = dbg(2, i) & 0xff; if (v & 0x80) v -= 256; fo << " " << v; } fo << "\n";
        }
        opi++;
        t.p_dbg__go.set<bool>(true); tick(); t.p_dbg__go.set<bool>(false); cyc++;
        if (opi == nops) t.p_dbg__step.set<bool>(false);
        continue;
      }
      tick(); cyc++;
      if (cyc > 50000000) { fprintf(stderr, "timeout\n"); return 1; }
    }
    total_cycles += cyc;
    t.p_dbg__step.set<bool>(false);
    fo << (trace ? "TSTEP " : "STEP ") << tok << " " << pos << " " << cyc << " " << t.p_token__out.get<uint32_t>() << "\n";
    fo << "L"; for (int i = 0; i < VOCAB; i++) fo << " " << dbg(5, i); fo << "\n";
    fo << "K"; for (int l = 0; l < NL; l++) for (int j = 0; j < 32; j++) { int v = dbg(3, (l * CTX + pos) * 32 + j) & 0xff; if (v & 0x80) v -= 256; fo << " " << v; } fo << "\n";
    fo << "V"; for (int l = 0; l < NL; l++) for (int j = 0; j < 32; j++) { int v = dbg(4, (l * CTX + pos) * 32 + j) & 0xff; if (v & 0x80) v -= 256; fo << " " << v; } fo << "\n";
    fo.flush();
    tick();
  }
  fprintf(stderr, "total cycles %ld\n", total_cycles);
  return 0;
}
'''


def build(build_dir, meta, opt="-O1", log=None):
    b = Path(build_dir)
    t0 = time.time()
    run_yosys("read_verilog -DOT_DEBUG ot_rom.v ot_ram.v ot_core.v; hierarchy -top ot_core; proc; flatten; opt_clean; "
              "write_cxxrtl -header design.cc", cwd=b)
    cfg_vocab = 512
    h = (HARNESS.replace("@CTX@", str(meta["ctx"])).replace("@NL@", str(meta.get("n_layers", 5)))
         .replace("@VOCAB@", str(meta.get("vocab", cfg_vocab))))
    (b / "harness.cc").write_text(h)
    inc = cxxrtl_include()
    subprocess.run(["g++", opt, "-std=c++17", "-w", f"-I{inc}", f"-I{inc}/backends/cxxrtl/runtime", "-I.",
                    "harness.cc", "design.cc", "-o", "sim.bin"], cwd=b, check=True)
    if log:
        log(f"built sim.bin in {time.time() - t0:.0f}s")
    return b / "sim.bin"


def _parse(path):
    steps, cur, pend = [], None, []
    for line in Path(path).read_text().splitlines():
        tag, _, rest = line.partition(" ")
        if tag in ("STEP", "TSTEP"):
            tok, pos, cyc, out = map(int, rest.split())
            cur = dict(trace=tag == "TSTEP", tok=tok, pos=pos, cycles=cyc, token=out, ops=pend)
            pend = []
            steps.append(cur)
        elif tag == "OP":
            i, pc = map(int, rest.split())
            pend.append(dict(i=i, pc=pc))
        elif tag in ("R", "T", "X"):
            pend[-1][tag] = np.array(rest.split(), dtype=np.int64)
        elif tag in ("L", "K", "V"):
            cur[tag] = np.array(rest.split(), dtype=np.int64)
    return steps


def run_script(build_dir, commands):
    b = Path(build_dir)
    (b / "script.txt").write_text("\n".join(" ".join(str(x) for x in c) for c in commands) + "\n")
    subprocess.run(["./sim.bin", "script.txt", "sim_out.txt"], cwd=b, check=True, stderr=subprocess.PIPE, text=True)
    return _parse(b / "sim_out.txt")


def verify(core: GoldenCore, build_dir, tokens, pos0=0, trace_ops=0, trace_step=0, log=None):
    """Run ``tokens`` as consecutive decode steps (token i fed at position pos0+i) in RTL; compare every step's
    token_out, logits and KV rows with ``core`` (reset first). Optionally trace the first ``trace_ops`` ops of step
    ``trace_step`` and compare RES/T/XQ after each. Returns a result dict."""
    cmds = []
    for i, t in enumerate(tokens):
        if trace_ops and i == trace_step:
            cmds.append(("T", t, pos0 + i, trace_ops))
        else:
            cmds.append(("S", t, pos0 + i))
    t0 = time.time()
    steps = run_script(build_dir, cmds)
    sim_s = time.time() - t0
    core.reset_cache()
    ctx = core.ctx
    L = core.prog.cfg.n_layers
    res = dict(steps=len(steps), tok_match=0, logit_match=0, kv_match=0, cycles=[], trace_ok=None, trace_ops=0,
               mismatches=[])
    snap = set(range(trace_ops)) if trace_ops else None
    for i, (st, t) in enumerate(zip(steps, tokens)):
        pos = pos0 + i
        g = core.step(t, pos, snap=snap if (trace_ops and i == trace_step) else None)
        ok_tok = st["token"] == g["token"]
        ok_lg = np.array_equal(st["L"], g["logits"])
        kc = np.concatenate([core.KC[(l * ctx + pos) * 32:(l * ctx + pos) * 32 + 32] for l in range(L)])
        vc = np.concatenate([core.VC[(l * ctx + pos) * 32:(l * ctx + pos) * 32 + 32] for l in range(L)])
        ok_kv = np.array_equal(st["K"], kc) and np.array_equal(st["V"], vc)
        res["tok_match"] += ok_tok
        res["logit_match"] += ok_lg
        res["kv_match"] += ok_kv
        res["cycles"].append(st["cycles"])
        if not (ok_tok and ok_lg and ok_kv):
            res["mismatches"].append(dict(step=i, tok=ok_tok, logits=ok_lg, kv=ok_kv))
        if trace_ops and i == trace_step:
            ok = True
            for op in st["ops"]:
                gs = g["snaps"][op["i"]]
                same = (np.array_equal(op["R"], gs["RES"]) and np.array_equal(op["T"], gs["T"])
                        and np.array_equal(op["X"], gs["XQ"]))
                if not same:
                    ok = False
                    res["mismatches"].append(dict(step=i, op=op["i"]))
            res["trace_ok"], res["trace_ops"] = ok, len(st["ops"])
    res["sim_seconds"] = sim_s
    res["bit_exact"] = (res["tok_match"] == len(tokens) and res["logit_match"] == len(tokens)
                        and res["kv_match"] == len(tokens) and res["trace_ok"] in (None, True))
    return res
