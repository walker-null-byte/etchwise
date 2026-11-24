"""Functional bit-plane readout test: one column with RANDOM contents, read back every (row, phase) in a
multi-cycle transient (precharge / select-line update / WL pulse / sample) and compare with the stored bits.

Cycle (period T): select lines switch to the new phase pattern and BL precharges while all WLs are low;
then the row's WL pulses and the sense-inverter output is sampled at the end of the WL pulse.
order=row  : for each row, read phases 0..b-1 (select lines toggle every cycle: worst case for coupling)
order=phase: for each phase, read every row (lines toggle once per R reads)

usage: python3 gen_func.py VARIANT --R 64 --corner ss --temp 125 [--rows all|N] [--order row]
prints PASS/FAIL and the mismatches. Parasitics as in gen_col.py.
"""
import argparse
import json
import os
import random
import re
import subprocess

from gen_col import AD, AS, EXT, LIB, PD, PS, VARIANTS, ladder, low_lines

HERE = os.path.dirname(os.path.abspath(__file__))


def nphases(S):
    return 1 if S == 2 else (S - 1).bit_length()


def build(variant, R, corner, temp, rows, order, seed, T, seg, vdd=1.8):
    var = VARIANTS[variant]
    S = var["S"]
    b = nphases(S)
    ext = json.load(open(EXT))[var.get("ext", variant)]
    rnd = random.Random(seed)
    data = [rnd.randrange(S) for _ in range(R)]
    seq = ([(r, p) for r in rows for p in range(b)] if order == "row"
           else [(r, p) for p in range(b) for r in rows])
    L = [f"* func {variant} R={R} {corner} {temp}", f".lib {LIB} {corner}", f".temp {temp}",
         ".option method=gear reltol=1e-4", f"VSUP VDD 0 {vdd}"]
    ladder(L, "BL", var["bl"], R, seg, ext["bl_fF_per_row"])
    slc = max(ext["sl_fF_per_row"].values())
    for v in range(1, S):
        ladder(L, f"SLv{v}", var["sl"][v - 1], R, seg, slc)
        if var.get("strap") and var["sl"][v - 1] == "li":      # met3 strap every `strap` rows (see gen_col)
            ladder(L, f"SLv{v}m3", "m3", R, seg, 0.05)
            for k in range(0, R // seg + 1, max(1, var["strap"] // seg)):
                L.append(f"RSLv{v}st{k} SLv{v}_{k} SLv{v}m3_{k} 20")
        if S == 2:
            L.append(f"VSL{v} SLv{v}_0 0 0")
        else:
            L.append(f"XDN{v} SLv{v}_0 PH{v} 0 0 sky130_fd_pr__nfet_01v8 w=1 l=0.15")
            L.append(f"XDP{v} SLv{v}_0 PH{v} VDD VDD sky130_fd_pr__pfet_01v8 w=1 l=0.15")
    for r in range(R):
        k = min(r // seg + 1, R // seg)
        s = f"SLv{data[r]}_{k}" if data[r] else f"FLT_{r}"
        g = f"WL{r}" if r in rows else "0"
        L.append(f"XC{r} BL_{k} {g} {s} 0 sky130_fd_pr__nfet_01v8 w=0.42 l=0.15 ad={AD} pd={PD} as={AS} ps={PS}")
    L += ["XPC BL_0 PCHB VDD VDD sky130_fd_pr__pfet_01v8 w=1 l=0.15",
          "XSN OUT BL_0 0 0 sky130_fd_pr__nfet_01v8 w=0.42 l=0.15",
          "XSP OUT BL_0 VDD VDD sky130_fd_pr__pfet_01v8 w=0.84 l=0.15", "COUT OUT 0 2f"]
    tr = 0.05
    tpre = 0.4 * T            # precharge + line switching window; WL high for the rest minus a gap
    pch, wl = ["0 0"], {r: ["0 0"] for r in rows}
    ph = {v: [] for v in range(1, S)}
    meas, expect = [], []
    for i, (r, p) in enumerate(seq):
        t0 = i * T
        lows = low_lines(S, p)
        for v in range(1, S):
            ph[v].append((t0, vdd if v in lows else 0.0))
        pch += [f"{t0+tr}n 0", f"{t0+tpre}n 0", f"{t0+tpre+tr}n {vdd}", f"{t0+T-tr}n {vdd}"]
        wl[r] += [f"{t0+tpre+0.1}n 0", f"{t0+tpre+0.1+tr}n {vdd}", f"{t0+T-0.15}n {vdd}", f"{t0+T-0.1}n 0"]
        meas.append(f".meas tran o{i} FIND v(OUT) AT={t0+T-0.16}n")
        expect.append((data[r] >> p) & 1)
    L.append(f"VPCHB PCHB 0 PWL({' '.join(pch)})")
    for r in rows:
        L.append(f"VWL{r} WL{r} 0 PWL({' '.join(wl[r])})")
    for v in range(1, S):
        pts, last = ["0 %g" % ph[v][0][1]], ph[v][0][1]
        for t0, val in ph[v][1:]:
            if val != last:
                pts += [f"{t0}n {last}", f"{t0+0.1}n {val}"]
                last = val
        L.append(f"VPH{v} PH{v} 0 PWL({' '.join(pts)})")
    L += [f".tran 10p {len(seq)*T}n"] + meas + [".end"]
    return "\n".join(L) + "\n", seq, expect, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--corner", default="tt")
    ap.add_argument("--temp", type=float, default=27)
    ap.add_argument("--rows", default="all")
    ap.add_argument("--order", default="row")
    ap.add_argument("--T", type=float, default=3.0, help="cycle time, ns")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--seg", type=int, default=8)
    a = ap.parse_args()
    if a.rows == "all":
        rows = list(range(a.R))
    else:
        n = int(a.rows)
        rnd = random.Random(a.seed + 1)
        rows = sorted(set([0, a.R - 1] + rnd.sample(range(a.R), n - 2)))
    sp, seq, expect, data = build(a.variant, a.R, a.corner, a.temp, rows, a.order, a.seed, a.T, a.seg)
    fn = os.path.join(HERE, "..", "out", "sim", f"func_{a.variant}_{a.R}_{a.corner}_{a.temp}_{a.order}.sp")
    open(fn, "w").write(sp)
    out = subprocess.run(["ngspice", "-b", fn], cwd=HERE, capture_output=True, text=True).stdout
    got = {}
    for ln in out.splitlines():
        m = re.match(r"^o(\d+)\s+=\s+([-+0-9.eE]+)", ln)
        if m:
            got[int(m.group(1))] = float(m.group(2))
    os.remove(fn)
    bad, worst1, worst0 = [], 9.9, -9.9
    for i, ((r, p), e) in enumerate(zip(seq, expect)):
        v = got.get(i)
        if v is None:
            bad.append((r, p, e, None))
            continue
        bit = 1 if v > 0.9 else 0           # OUT = NOT(BL): discharged BL -> OUT high -> bit 1
        if e:
            worst1 = min(worst1, v)
        else:
            worst0 = max(worst0, v)
        if bit != e:
            bad.append((r, p, e, round(v, 3)))
    hist = [data.count(k) for k in range(VARIANTS[a.variant]["S"])]
    status = "PASS" if not bad else "FAIL"
    print(f"{status} {a.variant} R={a.R} {a.corner} {a.temp}C order={a.order} T={a.T}ns reads={len(seq)} "
          f"mismatches={len(bad)} min(OUT|1)={worst1:.3f} max(OUT|0)={worst0:.3f} value_hist={hist}")
    for x in bad[:10]:
        print("  mismatch row,phase,expected,out:", x)


if __name__ == "__main__":
    main()
