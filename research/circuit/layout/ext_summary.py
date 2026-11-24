"""Per-row wire capacitance (fF) of BL and select lines from Magic-extracted 16-row columns.
Total C of a net = sum of every extracted capacitor touching it (to substrate and coupling to any other net,
all treated as grounded for the line being switched). Device junction/overlap caps are NOT included here:
they come from the BSIM model via AD/AS/PD/PS in the SPICE netlists."""
import glob, json, os, re, sys
from collections import defaultdict
d = sys.argv[1]
res = {}
for f in sorted(glob.glob(os.path.join(d, "col_*.spice"))):
    v = os.path.basename(f)[4:-6]
    tot = defaultdict(float)
    nfet = 0
    for ln in open(f):
        t = ln.split()
        if not t:
            continue
        if t[0].startswith("X") and "nfet" in ln:
            nfet += 1
        if t[0].startswith("C") and len(t) >= 4:
            val = t[3]
            m = re.match(r"([0-9.eE+-]+)([fpa]?)", val)
            x = float(m.group(1)) * {"f": 1, "p": 1e3, "a": 1e-3, "": 1e15}[m.group(2)]
            for n in t[1:3]:
                tot[n] += x
    rows = 16
    bl = tot.get("BL0", 0) / rows
    sls = {n: c / rows for n, c in tot.items() if n.startswith("SL")}
    res[v] = dict(nfet=nfet, bl_fF_per_row=round(bl, 4),
                  sl_fF_per_row={k: round(c, 4) for k, c in sorted(sls.items())},
                  wl_fF_per_col=round(sum(c for n, c in tot.items() if n.startswith("WL")) / rows, 4))
    print(f"{v:9s} nfet={nfet} BL {bl:.3f} fF/row  SL max {max(sls.values()):.3f} fF/row  "
          f"WL {res[v]['wl_fF_per_col']:.3f} fF/col(wire)")
json.dump(res, open(os.path.join(d, "ext_summary.json"), "w"), indent=1)
