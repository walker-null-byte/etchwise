"""CXXRTL build/run of ot_core and bit-exact comparison with the integer golden model.

The C++ harness runs a command script:
  S tok pos            normal decode step -> token, cycle count, logits (LG RAM), KV rows written at ``pos``
  T tok pos nops       single-step mode: after each of the first ``nops`` ops dump RES, T, XQ
The ROMs are not compiled into the C++ model: the harness loads ``rom_*.bin`` (little-endian 32-bit chunks per word)
into the CXXRTL memories at start-up (design built with -DOT_RT_ROM), and reads the RAM contents directly.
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
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>
#include "design.h"
using namespace std;
static int sx(uint32_t v, int w) { return (int)(v << (32 - w)) >> (32 - w); }
template <typename M> static void loadrom(M& mem, const char* fn, int nch) {
  ifstream f(fn, ios::binary | ios::ate);
  if (!f) { fprintf(stderr, "missing %s\n", fn); exit(3); }
  size_t bytes = f.tellg(); f.seekg(0);
  vector<uint32_t> all(bytes / 4);
  f.read((char*)all.data(), bytes);
  size_t n = bytes / 4 / nch;
  if (n > mem.depth) { fprintf(stderr, "rom %s too deep\n", fn); exit(3); }
  for (size_t i = 0; i < n; i++) for (int k = 0; k < nch; k++) mem[i].data[k] = all[i * nch + k];
}
int main(int argc, char** argv) {
  if (argc < 3) return 2;
  ifstream fin(argv[1]); ofstream fo(argv[2]);
  const int CTX = @CTX@, NL = @NL@, VOCAB = @VOCAB@, DIM = @DIM@, KMAX = @KMAX@, TD = @TD@, KVD = @KVD@, RB = @RB@, TBW = @TBW@;
  auto t_p = new cxxrtl_design::p_ot__core;
  auto& t = *t_p;
@LOADS@
  auto tick = [&]() { t.p_clk.set<bool>(false); t.step(); t.p_clk.set<bool>(true); t.step(); };
  auto& MRES = t.memory_p_u__res_2e_mem; auto& MT = t.memory_p_u__t_2e_mem; auto& MXQ = t.memory_p_u__xq_2e_mem;
  auto& MKC = t.memory_p_u__kc_2e_mem; auto& MVC = t.memory_p_u__vc_2e_mem; auto& MLG = t.memory_p_u__lg_2e_mem;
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
          fo << "R"; for (int i = 0; i < DIM; i++) fo << " " << sx(MRES[i].data[0], RB); fo << "\n";
          fo << "T"; for (int i = 0; i < TD; i++) fo << " " << sx(MT[i].data[0], TBW); fo << "\n";
          fo << "X"; for (int i = 0; i < KMAX; i++) fo << " " << sx(MXQ[i].data[0], 8); fo << "\n";
        }
        opi++;
        t.p_dbg__go.set<bool>(true); tick(); t.p_dbg__go.set<bool>(false); cyc++;
        if (opi == nops) t.p_dbg__step.set<bool>(false);
        continue;
      }
      tick(); cyc++;
      if (cyc > 2000000000L) { fprintf(stderr, "timeout\n"); return 1; }
    }
    total_cycles += cyc;
    t.p_dbg__step.set<bool>(false);
    fo << (trace ? "TSTEP " : "STEP ") << tok << " " << pos << " " << cyc << " " << t.p_token__out.get<uint32_t>() << "\n";
    fo << "L"; for (int i = 0; i < VOCAB; i++) fo << " " << (int32_t)MLG[i].data[0]; fo << "\n";
    fo << "K"; for (int l = 0; l < NL; l++) for (int j = 0; j < KVD; j++) fo << " " << sx(MKC[((size_t)l * CTX + pos) * KVD + j].data[0], 8); fo << "\n";
    fo << "V"; for (int l = 0; l < NL; l++) for (int j = 0; j < KVD; j++) fo << " " << sx(MVC[((size_t)l * CTX + pos) * KVD + j].data[0], 8); fo << "\n";
    fo.flush();
    tick();
  }
  fprintf(stderr, "total cycles %ld\n", total_cycles);
  return 0;
}
'''


def mangle(path):
    return "".join("__" if c == "_" else "_2e_" if c == "." else c for c in path)


def build(build_dir, meta, opt="-O1", log=None):
    b = Path(build_dir)
    t0 = time.time()
    run_yosys("read_verilog -DOT_DEBUG -DOT_RT_ROM ot_rom.v ot_ram.v ot_core.v; hierarchy -top ot_core; proc; flatten; "
              "opt_clean; write_cxxrtl -header design.cc", cwd=b)
    loads = []
    for name, r in meta["roms"].items():
        path = meta["rom_path"][name] + ".mem"
        loads.append(f'  loadrom(t.memory_p_{mangle(path)}, "rom_{name}.bin", {(r["width"] + 31) // 32});')
    h = HARNESS
    for k, v in dict(CTX=meta["ctx"], NL=meta["n_layers"], VOCAB=meta["vocab"], DIM=meta["dim"], KMAX=meta["kmax"],
                     TD=meta["t_depth"], KVD=meta["kv_dim"], RB=meta["res_bits"], TBW=meta["t_bits"],
                     LOADS="\n".join(loads)).items():
        h = h.replace(f"@{k}@", str(v))
    (b / "harness.cc").write_text(h)
    if log:
        log(f"yosys cxxrtl export {time.time() - t0:.0f}s")
    inc = cxxrtl_include()
    t1 = time.time()
    subprocess.run(["g++", opt, "-std=c++17", "-w", f"-I{inc}", f"-I{inc}/backends/cxxrtl/runtime", "-I.",
                    "harness.cc", "design.cc", "-o", "sim.bin"], cwd=b, check=True)
    if log:
        log(f"built sim.bin in {time.time() - t0:.0f}s (g++ {time.time() - t1:.0f}s)")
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
    kvd = core.lay.kv_dim
    res = dict(steps=len(steps), tok_match=0, logit_match=0, kv_match=0, cycles=[], trace_ok=None, trace_ops=0,
               mismatches=[])
    snap = set(range(trace_ops)) if trace_ops else None
    for i, (st, t) in enumerate(zip(steps, tokens)):
        pos = pos0 + i
        g = core.step(t, pos, snap=snap if (trace_ops and i == trace_step) else None)
        ok_tok = st["token"] == g["token"]
        ok_lg = np.array_equal(st["L"], g["logits"])
        kc = np.concatenate([core.KC[(l * ctx + pos) * kvd:(l * ctx + pos + 1) * kvd] for l in range(L)])
        vc = np.concatenate([core.VC[(l * ctx + pos) * kvd:(l * ctx + pos + 1) * kvd] for l in range(L)])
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
