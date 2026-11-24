"""SPICE testbench generator for one ROM column (SKY130, ngspice).

One netlist = three independent copies of the same column (same R, same variant), each with its own BL,
select lines (SL), precharge, sense inverter and SL drivers:
  col1  "read 1"   : active cell on a line that is LOW in this phase  -> BL must discharge
  col0  "read 0"   : active cell OPEN (value 0)                       -> BL must hold
  colH  "read 0/hi": active cell on a line that is HIGH in this phase -> BL must hold (S>2 only)
Worst-case data: every other cell of col0/colH is on a line that is LOW in this phase (max off-leakage
from the precharged BL); col1's other cells are random. The active cell is the far-end row (max BL and SL
wire resistance from the sense amp and the SL drivers, which sit at row 0).

Bit-plane readout: in phase p, SL v (v = 1..S-1) is driven LOW iff bit p of v is 1, else HIGH. Value 0 =
no via. Binary (S=2) is the same circuit with SL1 = the column GND line (a strong footer, no driver).

Parasitics: per-row wire C of BL and SL from Magic extraction of the DRC-clean layouts
(out/ext/ext_summary.json); wire R from SKY130 sheet resistances (li1 12.8, met1/met2 0.125 ohm/sq).
Junction caps: AD/AS/PD/PS as extracted by Magic. Lines are RC ladders with one node per `seg` rows.
"""
from __future__ import annotations
import argparse
import json
import os
import random

PDK = os.environ.get("PDK_ROOT", os.path.expanduser("~/.volare"))
LIB = f"{PDK}/sky130A/libs.tech/ngspice/sky130.lib.spice"
HERE = os.path.dirname(os.path.abspath(__file__))
EXT = os.path.join(HERE, "..", "out", "ext", "ext_summary.json")

ROW_UM = 0.69
RSH = {"li": 12.8, "m1": 0.125, "m2": 0.125, "m3": 0.047, "m4": 0.047}
WIDTH = {"li": 0.17, "m1": 0.14, "m2": 0.14, "m3": 0.30, "m4": 0.30}
# variant -> S, BL layer, layer of each select line SL1..SL_{S-1} (same order as layout/gen_layout.py)
VARIANTS = {
    "bin_m1":  dict(S=2, bl="m1", sl=["m1"]),
    "s3_m1":   dict(S=3, bl="m1", sl=["m1"] * 2),
    "s4_m1":   dict(S=4, bl="m1", sl=["m1"] * 3),
    "s8_m1":   dict(S=8, bl="m1", sl=["m1"] * 7),
    "s3_lim2": dict(S=3, bl="m2", sl=["m2", "li"]),
    "s4_lim2": dict(S=4, bl="m2", sl=["m2", "m2", "li"]),
    "s8_lim2": dict(S=8, bl="m2", sl=["m2"] * 4 + ["li"] * 3),
    "s8_lim24": dict(S=8, bl="m2", sl=["m2"] * 2 + ["li"] * 3 + ["m4"] * 2),
}
# li1 lines strapped by a parallel met3 line (0.30 um, 0.047 ohm/sq) every `strap` rows through a via stack
# (li-mcon-m1-via1-m2-via2-m3, 20 ohm). Not laid out: costs a strap row (ESTIMATE ~1.4 um per strap period).
for _b in ("s4_lim2", "s8_lim2", "s8_lim24"):
    VARIANTS[_b + "s"] = dict(VARIANTS[_b], strap=64, ext=_b)
VDD = 1.8
AD, PD, AS, PS = 0.0588, 0.70, 0.1113, 1.37        # um^2 / um, from Magic extraction


def low_lines(S, p):
    """Select lines (1..S-1) driven low in phase p. S=3 (ternary) uses p in {0,1} over values {1,2}."""
    return [v for v in range(1, S) if (v >> p) & 1]


def pick_cases(var, p):
    """Active-cell values for the three columns in phase p: (v_read1, v_hold_high or None)."""
    S, sl = var["S"], var["sl"]
    lows = low_lines(S, p)
    highs = [v for v in range(1, S) if v not in lows]
    worst = lambda vs: max(vs, key=lambda v: (RSH[sl[v - 1]], v))   # most resistive / last line
    return worst(lows), (worst(highs) if highs else None)


def ladder(lines, name, layer, R, seg, c_row, w_um=None):
    """RC ladder: nodes name_0..name_K (K = R/seg). Node 0 at the driver/sense end."""
    K = R // seg
    r_seg = RSH[layer] * (seg * ROW_UM) / WIDTH[layer]
    c_seg = c_row * seg
    for k in range(K):
        lines.append(f"R{name}_{k} {name}_{k} {name}_{k+1} {r_seg:.4g}")
        lines.append(f"C{name}_{k+1} {name}_{k+1} 0 {c_seg:.4g}f")
    lines.append(f"C{name}_0 {name}_0 0 {c_seg/2:.4g}f")
    return K


def column(lines, tag, var, R, seg, data, act, p, ext, drv_wn, drv_wp, pch_w):
    """Emit one column. data[r] = programmed value of row r; act = active row."""
    S = var["S"]
    bl = f"BL{tag}"
    ladder(lines, bl, var["bl"], R, seg, ext["bl_fF_per_row"])
    sl_c = max(ext["sl_fF_per_row"].values())          # per-row C of a line incl. straps (worst)
    lows = low_lines(S, p)
    for v in range(1, S):
        n = f"SL{tag}v{v}"
        ladder(lines, n, var["sl"][v - 1], R, seg, sl_c)
        if var.get("strap") and var["sl"][v - 1] == "li":
            ladder(lines, n + "m3", "m3", R, seg, 0.05)
            for k in range(0, R // seg + 1, max(1, var["strap"] // seg)):
                lines.append(f"R{n}st{k} {n}_{k} {n}m3_{k} 20")
        if S == 2:                                         # binary: line = column GND, hard-tied at row 0
            lines.append(f"V{n} {n}_0 0 0")
        else:                                              # inverter driver from the phase signal
            ctl = f"PH{p}_v{v}"
            lines.append(f"XDN{n} {n}_0 {ctl} 0 0 sky130_fd_pr__nfet_01v8 w={drv_wn} l=0.15")
            lines.append(f"XDP{n} {n}_0 {ctl} VDRV{tag} VDRV{tag} sky130_fd_pr__pfet_01v8 w={drv_wp} l=0.15")
    # cells
    for r in range(R):
        k = min(r // seg + 1, R // seg)                   # ladder node of this row
        g = "WLACT" if r == act else "0"
        v = data[r]
        s = f"SL{tag}v{v}_{k}" if v else f"FLT{tag}_{r}"
        lines.append(f"XC{tag}_{r} {bl}_{k} {g} {s} 0 sky130_fd_pr__nfet_01v8 w=0.42 l=0.15 "
                     f"ad={AD} pd={PD} as={AS} ps={PS}")
    # precharge + sense inverter at row 0
    lines.append(f"VVPRE{tag} VPRE{tag} 0 {VDD}")
    lines.append(f"VVDRV{tag} VDRV{tag} 0 {VDD}")
    lines.append(f"XPC{tag} {bl}_0 PCHB VPRE{tag} VPRE{tag} sky130_fd_pr__pfet_01v8 w={pch_w} l=0.15")
    lines.append(f"XSN{tag} OUT{tag} {bl}_0 0 0 sky130_fd_pr__nfet_01v8 w=0.42 l=0.15")
    lines.append(f"XSP{tag} OUT{tag} {bl}_0 VSA VSA sky130_fd_pr__pfet_01v8 w=0.84 l=0.15")
    lines.append(f"COUT{tag} OUT{tag} 0 2f")


def netlist(variant, R, corner, temp, p=0, seg=8, seed=0, drv_wn=1.0, drv_wp=1.0, pch_w=1.0,
            t_eval=20.0, t_flip=8.0, vdd=1.8, tmax=40):
    var = VARIANTS[variant]
    S = var["S"]
    ext = json.load(open(EXT))[var.get("ext", variant)]
    rnd = random.Random(seed)
    act = R - 1
    v1, vh = pick_cases(var, p)
    lows = low_lines(S, p)
    L = [f"* {variant} R={R} corner={corner} T={temp} phase={p}",
         f".lib {LIB} {corner}", f".temp {temp}", ".option method=gear reltol=1e-4",
         f"VVSA VSA 0 {vdd}"]
    t_wl = 1.5
    t_off = t_wl + t_eval            # WL falls; then re-precharge (energy) and flip all phase signals (SL energy)
    tp0, tp1, tf = t_off + 0.2, t_off + 2.2, t_off + 2.5
    tend2 = tf + t_flip
    L.append(f"VPCHB PCHB 0 PWL(0 0 1.2n 0 1.25n {vdd} {tp0}n {vdd} {tp0+0.05}n 0 {tp1}n 0 {tp1+0.05}n {vdd})")
    L.append(f"VWL WLACT 0 PWL(0 0 {t_wl}n 0 {t_wl+0.05}n {vdd} {t_off}n {vdd} {t_off+0.05}n 0)")
    for v in range(1, S):                                     # phase signals (inverter inputs), flipped at tf
        a, b = (vdd, 0) if v in lows else (0, vdd)
        L.append(f"VPH{p}_v{v} PH{p}_v{v} 0 PWL(0 {a} {tf}n {a} {tf+0.1}n {b})")
    # col1: read-1, others random
    d1 = [rnd.randrange(S) for _ in range(R)]
    d1[act] = v1
    column(L, "1", var, R, seg, d1, act, p, ext, drv_wn, drv_wp, pch_w)
    # col0: active open, others on low lines
    d0 = [rnd.choice(lows) for _ in range(R)]
    d0[act] = 0
    column(L, "0", var, R, seg, d0, act, p, ext, drv_wn, drv_wp, pch_w)
    if vh is not None:
        dh = [rnd.choice(lows) for _ in range(R)]
        dh[act] = vh
        column(L, "H", var, R, seg, dh, act, p, ext, drv_wn, drv_wp, pch_w)
    tend = t_off
    tw = t_wl + 0.025
    m = [f".tran 10p {tend2}n 0 {tmax}p",
         f".meas tran tbl1 TRIG v(WLACT) VAL={vdd/2} RISE=1 TARG v(BL1_0) VAL={vdd/2} FALL=1",
         f".meas tran tout1 TRIG v(WLACT) VAL={vdd/2} RISE=1 TARG v(OUT1) VAL={vdd/2} RISE=1",
         f".meas tran tdv1 TRIG v(WLACT) VAL={vdd/2} RISE=1 TARG v(BL1_0) VAL={vdd-0.1} FALL=1",
         f".meas tran vbl0_end FIND v(BL0_0) AT={tend}n",
         f".meas tran vout0_max MAX v(OUT0) FROM={tw}n TO={tend}n",
         f".meas tran vbl0_min MIN v(BL0_0) FROM={tw}n TO={tend}n",
         f".meas tran vbl1_end FIND v(BL1_0) AT={tend}n",
         f".meas tran vout1_end FIND v(OUT1) AT={tend}n",
         f".meas tran q_pre1 INTEG i(VVPRE1) FROM={tp0}n TO={tp1+0.1}n",
         f".meas tran q_pre0 INTEG i(VVPRE0) FROM={tp0}n TO={tp1+0.1}n",
         f".meas tran q_wl INTEG i(VWL) FROM={t_wl-0.05}n TO={t_wl+1}n",
         f".meas tran q_sa INTEG i(VVSA) FROM={t_wl}n TO={t_off}n",
         f".meas tran vbl1_pre FIND v(BL1_{R//seg}) AT={tp1}n",
         ]
    if S > 2:
        m += [f".meas tran q_drv1 INTEG i(VVDRV1) FROM={tf}n TO={tend2}n",
              f".meas tran q_drv0 INTEG i(VVDRV0) FROM={tf}n TO={tend2}n",
              f".meas tran vsl_settle FIND v(SL1v{v1}_{R//seg}) AT={tend2}n"]
    if vh is not None:
        m += [f".meas tran vblH_min MIN v(BLH_0) FROM={tw}n TO={tend}n",
              f".meas tran voutH_max MAX v(OUTH) FROM={tw}n TO={tend}n"]
    L += m + [".end"]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("variant")
    ap.add_argument("--R", type=int, default=128)
    ap.add_argument("--corner", default="tt")
    ap.add_argument("--temp", type=float, default=27)
    ap.add_argument("--phase", type=int, default=0)
    ap.add_argument("-o", default="-")
    a = ap.parse_args()
    s = netlist(a.variant, a.R, a.corner, a.temp, a.phase)
    if a.o == "-":
        print(s)
    else:
        open(a.o, "w").write(s)
