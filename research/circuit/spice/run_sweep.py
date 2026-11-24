"""Run the column testbench over variants x R x process corner x temperature (ngspice, parallel).

usage: python3 run_sweep.py [--jobs 6] [--set main|maxr]
Results are cached in ../out/sim/results.json (keyed by run id); netlists/logs are deleted after parsing.
"""
import argparse
import json
import os
import re
import subprocess
from multiprocessing import Pool

from gen_col import VARIANTS, netlist

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "sim")
RES = os.path.join(OUT, "results.json")
CORNERS = [(c, t) for c in ("tt", "ss", "ff") for t in (-40, 27, 125)]


def runs(which):
    if which == "main":
        for v in [x for x in VARIANTS if not VARIANTS[x].get("strap")]:
            for R in (128, 256, 512):
                for c, t in CORNERS:
                    yield dict(variant=v, R=R, corner=c, temp=t, seg=8, p=0)
    elif which == "maxr":          # long columns at the slow and the leaky corner
        for v in [x for x in VARIANTS if not VARIANTS[x].get("strap")]:
            for R, cts in ((1024, (("ss", 125), ("ff", 125))), (2048, (("ss", 125), ("ff", 125))),
                           (4096, (("ss", 125),))):
                if R == 4096 and v not in ("bin_m1", "s4_m1", "s8_m1", "s4_lim2"):
                    continue
                for c, t in cts:
                    yield dict(variant=v, R=R, corner=c, temp=t, seg=32, p=0)
    elif which == "strap":         # li1 lines strapped with met3 every 64 rows
        for v in ("s4_lim2s", "s8_lim2s", "s8_lim24s"):
            for c, t in CORNERS:
                yield dict(variant=v, R=512, corner=c, temp=t, seg=8, p=0)
    elif which == "phases":        # every phase of the multi-bit cells at the worst corners, R=512
        for v in [x for x in VARIANTS if not VARIANTS[x].get("strap")]:
            S = VARIANTS[v]["S"]
            nph = 1 if S == 2 else (2 if S == 3 else (S - 1).bit_length())
            for p in range(1, nph):
                for c, t in (("ss", 125), ("ff", 125)):
                    yield dict(variant=v, R=512, corner=c, temp=t, seg=8, p=p)


def rid(r):
    return f"{r['variant']}_R{r['R']}_{r['corner']}_{r['temp']}_p{r['p']}_s{r['seg']}"


def one(r):
    i = rid(r)
    sp = os.path.join(OUT, i + ".sp")
    open(sp, "w").write(netlist(r["variant"], r["R"], r["corner"], r["temp"], p=r["p"], seg=r["seg"]))
    out = subprocess.run(["ngspice", "-b", sp], cwd=HERE, capture_output=True, text=True, timeout=3600).stdout
    meas = {}
    for ln in out.splitlines():
        m = re.match(r"^(\w+)\s+=\s+([-+0-9.eE]+)", ln)
        if m:
            meas[m.group(1)] = float(m.group(2))
    os.remove(sp)
    return i, dict(r, meas=meas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--set", default="main")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    todo = [r for r in runs(a.set) if rid(r) not in res]
    print(f"{len(todo)} runs")
    with Pool(a.jobs) as pool:
        for k, (i, d) in enumerate(pool.imap_unordered(one, todo)):
            res[i] = d
            json.dump(res, open(RES, "w"), indent=0)
            m = d["meas"]
            print(f"[{k+1}/{len(todo)}] {i} tbl1={m.get('tbl1', float('nan'))*1e9:.3f}ns "
                  f"vbl0min={m.get('vbl0_min', float('nan')):.3f}", flush=True)


if __name__ == "__main__":
    main()
