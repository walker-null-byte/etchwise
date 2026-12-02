"""CXXRTL build/run of the generated design and bit-exact comparison against golden."""
from __future__ import annotations
import json
import subprocess
from pathlib import Path
import numpy as np
from .golden import forward
from .rtl import load_hw, TOP
from .synth import run_yosys


def cxxrtl_include():
    import yowasp_yosys
    p = Path(yowasp_yosys.__file__).parent / "share" / "include" / "backends" / "cxxrtl" / "runtime"
    if not p.exists():
        raise RuntimeError(f"CXXRTL runtime headers not found at {p}")
    return p.parent.parent.parent  # directory containing backends/cxxrtl/runtime


def harness(in_dim, out_dim, out_w, n_layers) -> str:
    cls = "p_" + TOP.replace("_", "__")
    return f'''#include <cstdio>
#include <cstdint>
#include <vector>
#include <fstream>
#include <iostream>
#include "design.h"
using namespace std;
int main(int argc, char** argv) {{
  if (argc < 3) return 2;
  ifstream fin(argv[1]); ofstream fout(argv[2]);
  const int IN = {in_dim}, OUT = {out_dim}, OW = {out_w}, LAT = {n_layers};
  vector<vector<int>> vecs; int v;
  vector<int> cur;
  while (fin >> v) {{ cur.push_back(v); if ((int)cur.size() == IN) {{ vecs.push_back(cur); cur.clear(); }} }}
  cxxrtl_design::{cls} top;
  auto tick = [&]() {{ top.p_clk.set<bool>(false); top.step(); top.p_clk.set<bool>(true); top.step(); }};
  top.p_rst.set<bool>(true); top.p_in__valid.set<bool>(false);
  tick(); tick();
  top.p_rst.set<bool>(false);
  size_t n = vecs.size(), got = 0;
  for (size_t c = 0; c < n + LAT + 2; c++) {{
    if (c < n) {{
      for (auto &w : top.p_in__vec.data) w = 0;
      for (int i = 0; i < IN; i++) {{
        uint32_t b = (uint32_t)(vecs[c][i] & 0xff);
        int bit = i * 8;
        top.p_in__vec.data[bit / 32] |= b << (bit % 32);
      }}
      top.p_in__valid.set<bool>(true);
    }} else top.p_in__valid.set<bool>(false);
    tick();
    if (top.p_out__valid.get<bool>()) {{
      got++;
      for (int j = 0; j < OUT; j++) {{
        uint64_t val = 0;
        for (int k = 0; k < OW; k++) {{
          int bit = j * OW + k;
          val |= (uint64_t)((top.p_out__vec.data[bit / 32] >> (bit % 32)) & 1) << k;
        }}
        fout << val << (j + 1 < OUT ? ' ' : '\\n');
      }}
    }}
  }}
  fprintf(stderr, "outputs=%zu\\n", got);
  return got == n ? 0 : 1;
}}
'''


def build(build_dir, opt="-O1"):
    b = Path(build_dir)
    man = json.loads((b / "manifest.json").read_text())
    last = man["layers"][-1]
    run_yosys(f"read_verilog design.v; hierarchy -top {TOP}; proc; flatten; opt_clean; "
              f"write_cxxrtl -header design.cc", cwd=b)
    (b / "harness.cc").write_text(harness(man["layers"][0]["in_dim"], last["out_dim"], last["out_width"],
                                          len(man["layers"])))
    inc = cxxrtl_include()
    subprocess.run(["g++", opt, "-std=c++17", "-w", f"-I{inc}", f"-I{inc}/backends/cxxrtl/runtime",
                    "-I.", "harness.cc", "design.cc", "-o", "sim.bin"], cwd=b, check=True)
    return b / "sim.bin"


def run_sim(build_dir, vectors=None, rebuild=True, opt="-O1"):
    """Simulate; returns dict(n, mismatches, match). `vectors`: int array (N,in) or None -> vectors_in.txt."""
    b = Path(build_dir)
    hw = load_hw(b)
    if rebuild or not (b / "sim.bin").exists():
        build(b, opt)
    if vectors is not None:
        np.savetxt(b / "vectors_in.txt", np.asarray(vectors), fmt="%d")
    xq = np.loadtxt(b / "vectors_in.txt", dtype=np.int64, ndmin=2)
    subprocess.run(["./sim.bin", "vectors_in.txt", "sim_out.txt"], cwd=b, check=True, stderr=subprocess.DEVNULL)
    raw = np.loadtxt(b / "sim_out.txt", dtype=np.int64, ndmin=2)
    ow = json.loads((b / "manifest.json").read_text())["layers"][-1]["out_width"]
    raw = np.where(raw >= (1 << (ow - 1)), raw - (1 << ow), raw)  # sign-extend
    gold = forward(hw, xq=xq)
    bad = int(np.count_nonzero((raw != gold).any(axis=1))) if raw.shape == gold.shape else len(xq)
    return dict(n=len(xq), mismatches=bad, match=len(xq) - bad, bit_exact=bad == 0, golden=gold, rtl=raw)
