"""LVS-style programming check: Magic-extract each ARRAY_<v> (8x8, programmed with layout_meta data8) and
verify that every transistor (gate WLr, drain BLc) has its other terminal on SL{v}_c for stored value v>0,
or on an unlabelled (floating) node for v=0. usage: python3 check_conn.py out"""
import json, os, re, subprocess, sys
out = os.path.realpath(sys.argv[1]); here = os.path.dirname(os.path.realpath(__file__))
pdk = os.environ.get("PDK_ROOT", os.path.expanduser("~/.volare"))
meta = json.load(open(os.path.join(out, "layout_meta.json")))
os.makedirs(os.path.join(out, "ext"), exist_ok=True)
allok = True
for v, m in meta.items():
    sp = os.path.join(out, "ext", f"array_{v}.spice")
    env = dict(os.environ, PDK_ROOT=pdk, GDS=os.path.join(out, f"rom_{v}.gds"), TOP=f"ARRAY_{v}", OUTSP=sp)
    subprocess.run(["magic", "-dnull", "-noconsole", "-rcfile", f"{pdk}/sky130A/libs.tech/magic/sky130A.magicrc",
                    os.path.join(here, "magic_ext.tcl")], cwd=os.path.join(out, "ext"), env=env,
                   capture_output=True, timeout=600)
    devs = [ln.split() for ln in open(sp) if ln.startswith("X") and "nfet" in ln]
    seen, bad = set(), []
    for t in devs:
        d, g, s_ = t[1], t[2], t[3]
        r = int(re.match(r"WL(\d+)$", g).group(1))
        if re.match(r"BL\d+$", s_):
            d, s_ = s_, d
        c = int(re.match(r"BL(\d+)$", d).group(1))
        want = m["data8"][r][c]
        mm = re.match(r"SL(\d+)_(\d+)$", s_)
        got = int(mm.group(1)) if mm and int(mm.group(2)) == c else (0 if not re.match(r"(SL|BL|WL|VSS)", s_) else -1)
        seen.add((r, c))
        if got != want:
            bad.append((r, c, want, s_))
    ok = len(devs) == 64 and len(seen) == 64 and not bad
    allok &= ok
    print(f"{v:9s} devices={len(devs)} cells_matched={64 - len(bad) if len(seen) == 64 else len(seen)} "
          f"{'OK' if ok else 'MISMATCH ' + str(bad[:4])}")
sys.exit(0 if allok else 1)
