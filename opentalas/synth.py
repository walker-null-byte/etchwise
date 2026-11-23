"""Yosys synthesis -> gate counts -> transistor estimate -> projected area per node."""
from __future__ import annotations
import json
import shutil
import subprocess
import sys
from pathlib import Path
from .nodes import NODES

# CMOS transistor counts per Yosys internal gate cell (static CMOS, rough textbook values).
TRANSISTORS = {
    "$_NOT_": 2, "$_BUF_": 0,
    "$_NAND_": 4, "$_NOR_": 4,
    "$_AND_": 6, "$_OR_": 6,          # NAND/NOR + inverter
    "$_ANDNOT_": 6, "$_ORNOT_": 6,    # NAND/NOR with one inverted input
    "$_XOR_": 10, "$_XNOR_": 10,      # transmission-gate-ish / compact static XOR
    "$_MUX_": 12,                     # transmission-gate mux incl. select inverter
    "$_DFF_P_": 24, "$_DFF_N_": 24,   # master-slave D flip-flop
    "$_SDFF_PP0_": 28, "$_SDFF_PN0_": 28, "$_SDFF_PP1_": 28, "$_SDFF_PN1_": 28,  # + sync reset gate
    "$_DFFE_PP_": 30, "$_DFFE_PN_": 30,
}
DEFAULT_TR = 6


def yosys_cmd():
    exe = Path(sys.executable).parent / "yowasp-yosys"
    if exe.exists():
        return [str(exe)]
    w = shutil.which("yowasp-yosys") or shutil.which("yosys")
    if not w:
        raise RuntimeError("yosys not found: pip install yowasp-yosys")
    return [w]


def run_yosys(script: str, cwd=None, timeout=3000):
    r = subprocess.run(yosys_cmd() + ["-q", "-p", script], capture_output=True, text=True, cwd=cwd, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"yosys failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r


def synthesize(build_dir, top="opentalas_top") -> dict:
    b = Path(build_dir)
    stats = (b / "synth_stat.json").resolve()
    script = (f"read_verilog design.v; synth -flatten -top {top}; "
              "abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX; opt_clean; "
              f"tee -q -o {stats} stat -json; write_verilog -noattr netlist.v")
    run_yosys(script, cwd=b)
    d = json.loads(stats.read_text())
    cells = d["design"]["num_cells_by_type"]
    cells = {k: v for k, v in cells.items() if k.startswith("$_")}
    gates = sum(cells.values())
    tr = sum(n * TRANSISTORS.get(k, DEFAULT_TR) for k, n in cells.items())
    man = json.loads((b / "manifest.json").read_text())
    params, nz = man["total_params"], man["total_nonzero"]
    res = dict(format=man["format"], cells=cells, gates=gates, transistors=tr,
               params=params, nonzero=nz, tr_per_param=tr / params, tr_per_nonzero=tr / nz,
               area_mm2={n: tr / (v["density"] * 1e6) for n, v in NODES.items()},
               unknown_cells=[k for k in cells if k not in TRANSISTORS])
    (b / "synth.json").write_text(json.dumps(res, indent=1))
    return res


def format_report(res, name="") -> str:
    lines = [f"Synthesis {name} ({res['format']}): gates={res['gates']:,}  transistors={res['transistors']:,}",
             f"  params={res['params']:,} nonzero={res['nonzero']:,}  "
             f"tr/param={res['tr_per_param']:.1f}  tr/nonzero-param={res['tr_per_nonzero']:.1f}",
             "  cells: " + ", ".join(f"{k.strip('$_')}={v}" for k, v in sorted(res["cells"].items())),
             "  projected area (mm^2): " + "  ".join(f"{n}={a:.4f}" for n, a in res["area_mm2"].items())]
    return "\n".join(lines)
