"""Tables for research/circuit/REPORT.md from out/{layout_meta.json, ext/ext_summary.json, sim/results.json,
sim/func.txt}. usage: python3 analyze.py > out/tables.md"""
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from opentalas.arch import rom  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
O = os.path.join(HERE, "out")
VDD = 1.8
GU = 0.46 * 0.34
meta = json.load(open(os.path.join(O, "layout_meta.json")))
ext = json.load(open(os.path.join(O, "ext", "ext_summary.json")))
res = json.load(open(os.path.join(O, "sim", "results.json"))) if os.path.exists(os.path.join(O, "sim", "results.json")) else {}
ORDER = ["bin_m1", "s3_m1", "s4_m1", "s8_m1", "s3_lim2", "s4_lim2", "s8_lim2", "s8_lim24"]


def P(*a):
    print(*a)


def table(h, rows):
    P("| " + " | ".join(h) + " |")
    P("|" + "---|" * len(h))
    for r in rows:
        P("| " + " | ".join(str(x) for x in r) + " |")
    P()


# ---------------------------------------------------------------- layout
P("### Layout (DRC-clean: KLayout sky130A_mr.drc 0 violations, Magic drc(full) 0 violations)\n")
rows = []
b_bin = meta["bin_m1"]["cell_um2"]
for v in ORDER:
    m = meta[v]
    S = m["S"]
    bits = math.log2(S)
    upb = m["cell_um2"] / bits
    lay = {"m1": "met1", "lim2": "li1+met2", "lim24": "li1+met2+met4"}[m["style"]]
    rows.append([v, S, f"{bits:.2f}", lay, f"{m['W_um']:.3f} x 0.690",
                 f"{m['cell_um2']:.3f}", f"{upb:.3f}", f"{m['cell_um2']/GU:.2f}", f"{upb/GU:.2f}",
                 f"{b_bin/upb:.2f}x", f"{m['array8_w_um']:.2f} x {m['array8_h_um']:.2f} = {m['array8_um2']:.1f}",
                 f"{m['array8_um2']/64/bits:.3f}"])
table(["variant", "S", "bits/cell", "line layers", "cell W x H (um)", "um2/cell", "um2/bit", "GU/cell",
       "GU/bit", "density vs binary", "8x8 array incl. tap row (um2)", "8x8 um2/bit"], rows)

P("Model (rom.py, 130nm, cell only, no periphery), GU/bit:\n")
rows = []
for S in (2, 3, 4, 8):
    r = [S]
    for c in ("opt", "central", "pess", "sky130_1l", "sky130_2l"):
        r.append(f"{rom.cell_gu(S, c, '130nm') / math.log2(S):.2f}")
    mm = [meta[k]["cell_um2"] / GU / math.log2(S) for k in meta if meta[k]["S"] == S]
    r.append(" / ".join(f"{x:.2f}" for x in mm))
    rows.append(r)
table(["S", "opt", "central", "pess", "fit sky130_1l", "fit sky130_2l", "measured (m1 / lim2)"], rows)

P("Extracted wire capacitance per row (Magic, fF; device junctions come from the BSIM model):\n")
table(["variant", "BL", "worst SL (incl. li/met1 straps)", "WL wire per column"],
      [[v, ext[v]["bl_fF_per_row"], max(ext[v]["sl_fF_per_row"].values()), ext[v]["wl_fF_per_col"]] for v in ORDER])

P("Periphery ESTIMATE per column (not laid out). Unit = sky130_fd_sc_hd inv_1/inv_2 footprint 1.38 x 2.72 =\n"
  "3.75 um2. Precharge PMOS + sense inverter ~ 2 units; one W=1/1 um driver per select line per column\n"
  "(S-1 units), or ~0 if the lines of all columns are tied to S-1 global drivers (the phase pattern is the\n"
  "same for every column); substrate tap row (0.68 um) every <= 43 rows (Magic LU.2: n-diff within 15 um of a tap).\n")
U = 3.75
rows = []
for v in ORDER:
    m = meta[v]
    S = m["S"]
    for R in (256, 512):
        col = R * m["cell_um2"]
        pc = 2 * U + (S - 1) * U * (S > 2)
        tap = 0.68 / (32 * 0.69)
        rows.append([v, R, f"{col:.0f}", f"{2*U:.1f}", f"{(S-1)*U*(S>2):.1f}", f"{pc/col*100:.1f}%",
                     f"{(1 + pc/col + tap):.3f}", f"{(1 + 2*U/col + tap):.3f}"])
table(["variant", "R", "column cell area um2", "precharge+sense um2", "per-column SL drivers um2",
       "periphery/column", "factor (per-col drivers, tap/32 rows)", "factor (global drivers)"], rows)
P("Row decoder / WL drivers (shared by all columns of a macro) are not included; at 0.69 um row pitch they\n"
  "add ~15 um2 per row, i.e. 12-50% for a 64-column binary macro and less for wider macros/columns.\n")

if not res:
    sys.exit()


# ---------------------------------------------------------------- spice
def get(v, R, c, t, p=0, seg=8):
    return res.get(f"{v}_R{R}_{c}_{t}_p{p}_s{seg}", {}).get("meas", {})


CORN = [(c, t) for c in ("tt", "ss", "ff") for t in (-40, 27, 125)]
P("### SPICE: read delay (WL 50% -> sense-inverter output 50%, ns), far-end row, worst-case data\n")
rows = []
for v in ORDER:
    for R in (128, 256, 512):
        r = [v, R]
        ok = True
        for c, t in CORN:
            m = get(v, R, c, t)
            d = m.get("tout1")
            r.append(f"{d*1e9:.2f}" if d else ("FAIL" if m else "-"))
            ok &= bool(d)
        rows.append(r)
table(["variant", "R"] + [f"{c} {t}C" for c, t in CORN], rows)

P("### SPICE: hold margin (read-0 columns, every other cell on a LOW line) and correctness\n")
rows = []
for v in ORDER:
    for R in (128, 256, 512):
        lo, outmax, worst = 9, 0, ""
        allok = True
        for c, t in CORN:
            m = get(v, R, c, t)
            if not m:
                allok = False
                continue
            for k, ko in (("vbl0_min", "vout0_max"), ("vblh_min", "vouth_max")):
                if k in m:
                    if m[k] < lo:
                        lo, worst = m[k], f"{c} {t}C"
                    outmax = max(outmax, m[ko])
            d = m.get("tout1")
            allok &= bool(d) and m.get("vout1_end", 0) > 1.6 and m.get("vout0_max", 9) < 0.2 and \
                m.get("vouth_max", 0) < 0.2
        rows.append([v, R, f"{lo:.3f} ({worst})", f"{VDD - lo:.3f}", f"{outmax:.3f}", "yes" if allok else "NO"])
table(["variant", "R", "min BL in hold cases over 20 ns (V, corner)", "worst droop (V)",
       "max sense-out in hold (V)", "all 9 corners correct"], rows)

P("### SPICE: energy per bit read at tt 27C (fJ)\n")
P("E_BL = full-swing recharge of a discharged BL x 0.5 (half the bits are 1). E_WL = active cell gate + WL wire\n"
  "per column. E_SL = energy to toggle one select line (rising), measured from its driver supply.\n"
  "Phase-major order (all rows of phase p, then p+1): lines toggle once per R reads. Row-major order\n"
  "(b phases of one row back to back): about half the S-1 lines toggle on every read.\n")
rows = []
for v in ORDER:
    S = meta[v]["S"]
    for R in (128, 256, 512):
        m = get(v, R, "tt", 27)
        if not m:
            continue
        ncol = 2 if S == 2 else 3
        e_bl = abs(m["q_pre1"]) * VDD * 1e15
        c_bl = abs(m["q_pre1"]) / VDD * 1e15
        e_wl = abs(m["q_wl"]) / ncol * VDD * 1e15 + ext[v]["wl_fF_per_col"] * VDD ** 2
        e_sa = abs(m["q_sa"]) / ncol * VDD * 1e15
        rows.append((v, R, S, c_bl, e_bl, e_wl, e_sa, m))
# select-line energy per line
out = []
for v, R, S, c_bl, e_bl, e_wl, e_sa, m in rows:
    if S > 2:
        nlow = sum(1 for x in range(1, S) if x & 1)
        e_sl = abs(m["q_drv1"]) * VDD * 1e15 / nlow
    else:
        e_sl = 0.0
    tog = (S - 1) / 2
    e_pm = 0.5 * e_bl + e_wl + e_sa + tog * e_sl / R
    e_rm = 0.5 * e_bl + e_wl + e_sa + tog * e_sl
    e_lim = c_bl * VDD * 0.2 * 0.5      # limited-swing (200 mV) sensing, for reference
    out.append([v, R, f"{c_bl:.1f}", f"{0.5*e_bl:.1f}", f"{e_wl:.2f}", f"{e_sa:.2f}", f"{e_sl:.1f}",
                f"{e_pm:.1f}", f"{e_rm:.1f}", f"{e_lim + e_wl + tog*e_sl/R:.1f}"])
table(["variant", "R", "C_BL (fF)", "0.5 E_BL", "E_WL", "E_sense", "E_SL per line toggle",
       "E/bit phase-major", "E/bit row-major", "E/bit phase-major, 200 mV swing"], out)

# max R
P("### SPICE: long columns (seg=32 ladders), read delay ns / min hold BL V\n")
rows = []
for v in ORDER:
    r = [v]
    for R in (1024, 2048, 4096):
        for c, t in (("ss", 125), ("ff", 125)):
            m = get(v, R, c, t, seg=32)
            if not m:
                r.append("-")
                continue
            d = m.get("tout1")
            hold = min(m.get("vbl0_min", 9), m.get("vblh_min", 9))
            r.append(f"{d*1e9:.2f}/{hold:.2f}" if d else f"FAIL/{hold:.2f}")
    rows.append(r)
table(["variant"] + [f"R={R} {c} {t}C" for R in (1024, 2048, 4096) for c, t in (("ss", 125), ("ff", 125))], rows)

# strapped li1 lines
st = [(k, d) for k, d in res.items() if d["variant"].endswith("s") and d["variant"][:-1] in ORDER]
if st:
    P("### SPICE: li1 lines strapped by met3 every 64 rows (R=512), read delay ns, all hold cases correct?\n")
    rows = []
    for v in sorted({d["variant"] for _, d in st}):
        r = [v]
        for c, t in CORN:
            m = get(v, 512, c, t)
            d = m.get("tout1")
            r.append(f"{d*1e9:.2f}" if d else ("FAIL" if m else "-"))
        hold = min(min(get(v, 512, c, t).get("vbl0_min", 9), get(v, 512, c, t).get("vblh_min", 9)) for c, t in CORN)
        r.append(f"{hold:.3f}")
        rows.append(r)
    table(["variant", *[f"{c} {t}C" for c, t in CORN], "min hold BL V"], rows)

# extra phases
ph = [(k, d) for k, d in res.items() if d.get("p", 0) > 0]
if ph:
    P("### SPICE: other phases (R=512)\n")
    rows = []
    for k, d in sorted(ph):
        m = d["meas"]
        rows.append([d["variant"], d["p"], f"{d['corner']} {d['temp']}C", f"{m.get('tout1', float('nan'))*1e9:.2f}",
                     f"{min(m.get('vbl0_min', 9), m.get('vblh_min', 9)):.3f}"])
    table(["variant", "phase", "corner", "delay ns", "min hold BL V"], rows)

fn = os.path.join(O, "sim", "func.txt")
if os.path.exists(fn):
    P("### SPICE: functional bit-plane readout with random data\n")
    P("```")
    for ln in open(fn):
        if ln.startswith(("PASS", "FAIL", "  mismatch")):
            P(ln.rstrip())
    P("```")
