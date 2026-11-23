"""Generate the tables used in research/hw/REPORT.md -> research/hw/tables.md (and tables.json).

    .venv/bin/python research/hw/make_tables.py
"""
from __future__ import annotations
import json
import math
from pathlib import Path
from opentalas.frontend import load_hf_config
from opentalas.estimate import estimate
from opentalas.arch import rom
from opentalas.arch import lanes as L
from opentalas.arch.stream_rom import StreamROMConfig, stream_rom, LANE_TR
from opentalas.nodes import NODES, grid_unit_um2

HERE = Path(__file__).resolve().parent
CFG = HERE.parent.parent / "examples" / "configs"
MODELS = {"Llama-3.2-1B": "llama-3.2-1b.json", "Llama-3.2-3B": "llama-3.2-3b.json", "Llama-3.1-8B": "llama-3.1-8b.json"}
out, js = [], {}
P = out.append


def table(head, rows):
    P("| " + " | ".join(head) + " |")
    P("|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        P("| " + " | ".join(str(x) for x in r) + " |")
    P("")


# ------------------------------------------------------------------ lanes
lj = json.loads((HERE / "lane_synth.json").read_text())
P("## Lane synthesis (MEASURED, Yosys generic gates -> transistors)\n")
P(f"Huffman test distribution: entropy {lj['meta']['entropy']:.3f} b, canonical Huffman (lmax 12) mean {lj['meta']['mean_len']:.3f} b.\n")
rows = []
for r in lj["results"]:
    i = r["info"]
    cfg = ", ".join(f"{k}={v}" for k, v in i.items() if k in ("W", "b", "P", "lmax", "F", "qbits", "share3x"))
    rows.append((r["name"], cfg, f"{r['gates']:,}", f"{r['transistors']:,}", f"{r['ff_transistors']:,}",
                 f"{r['weights_per_clock']:g}", f"{r['tr_per_wpc']:,.0f}"))
table(["variant", "params", "gates", "transistors", "of which FF", "weights/clk", "tr per (weight/clk)"], rows)

# Huffman overhead vs entropy
P("### Canonical Huffman overhead over entropy (Laplacian q in [-31,31], MODELED)\n")
rows = []
for scale in (0.6, 0.8, 1.0, 1.2, 1.5):
    p = L.laplace_probs(31, scale)
    H = L.entropy(p)
    rows.append([f"{H:.2f}", f"{p[0]:.2f}"] + [f"{L.build_code(p, lm).mean_length(p) - H:+.3f}" for lm in (8, 10, 12, 16)])
table(["entropy b", "p(q=0)", "lmax 8", "lmax 10", "lmax 12", "lmax 16"], rows)

# ------------------------------------------------------------------ ROM
P("## ROM cell model (MODELED)\n")
cc = rom.calibration_check()
js["rom_calibration"] = cc
P("Calibration check: " + ", ".join(f"{k}={v:.2f}" for k, v in cc.items() if not isinstance(v, dict)) + "\n")
P("6T SRAM bitcell in GU: " + ", ".join(f"{k} {v:.1f}" for k, v in cc["sram_gu"].items()) + "\n")
rows = []
for node in NODES:
    row = [node, f"{grid_unit_um2(node) * 1e3:.2f}"]
    for c in ("opt", "central", "pess"):
        row.append(f"{rom.um2_per_bit('binary', 1, c, node):.4f}")
    for c in ("opt", "central", "pess"):
        row.append(f"{rom.um2_per_bit('onehot', 3, c, node):.4f}")
    row.append(f"{NODES[node]['bitcell'] * 1.6:.4f}")
    rows.append(row)
table(["node", "GU (1e-3 um2)", "binary opt", "binary central", "binary pess", "onehot3 opt", "onehot3 central",
       "onehot3 pess", "6T SRAM array"], rows)
P("Values are um^2 per stored bit including macro periphery. One-hot vs binary, GU per bit incl. periphery (N6):\n")
rows = []
for b in range(1, 7):
    row = [("binary" if b == 1 else f"one-hot b={b}"), 2 ** b - 1]
    for c in ("opt", "central", "pess"):
        row.append(f"{rom.gu_per_bit('binary' if b == 1 else 'onehot', b, c, 'N6'):.2f}")
    rows.append(row)
table(["cell", "select lines", "opt GU/bit", "central GU/bit", "pess GU/bit"], rows)


# ------------------------------------------------------------------ Taalas sanity check
P("## Taalas HC1 sanity check (Llama 3.1 8B, N6, 17k tok/s, single die up to reticle)\n")
spec8 = load_hf_config(CFG / "llama-3.1-8b.json")
rows = []
js["taalas"] = []
for cell, cb, bpw, lane in (("binary", 1, 3.6, "sq"), ("onehot", 3, 3.6, "sq"), ("onehot", 4, 4.0, "sq")):
    for corner in ("opt", "central", "pess"):
        for ctx, kvb in ((1024, 16), (2048, 16), (4096, 16), (4096, 8)):
            cfg = StreamROMConfig(bpw=bpw, tps=17000, kv="sram", kv_bits=kvb, ctx=ctx, cell=cell, cell_bits=cb,
                                  corner=corner, lane=lane)
            r = stream_rom(spec8, "N6", cfg, max_die=858)
            tr = r["transistors"]
            js["taalas"].append(dict(cell=cell, cell_bits=cb, bpw=bpw, corner=corner, ctx=ctx, kv_bits=kvb,
                                     total_mm2=r["total_mm2"], n_dies=r["n_dies"], tr=tr))
            rows.append((f"{cell}{'' if cell == 'binary' else cb}", bpw, corner, f"{ctx}/{kvb}b",
                         f"{r['rom_mm2']:.0f}", f"{r['kv_mm2']:.0f}", f"{r['lanes_mm2'] + r['attn_mm2']:.1f}",
                         f"{r['total_mm2']:.0f}", r["n_dies"], f"{tr['total'] / 1e9:.1f}",
                         f"{tr['rom'] / 1e9:.1f}/{tr['sram'] / 1e9:.1f}/{tr['logic'] / 1e9:.1f}"))
table(["cell", "bpw", "corner", "ctx/KV", "ROM mm2", "KV mm2", "compute mm2", "total mm2", "dies", "Gtr total",
       "Gtr ROM/SRAM/logic"], rows)

# implied ROM density if HC1 = 815 mm2
P("Implied ROM area per bit if the die is exactly 815 mm2 (central compute/misc/IO, KV SRAM as listed):\n")
rows = []
for ctx, kvb in ((1024, 16), (2048, 16), (4096, 16), (8192, 16), (4096, 8)):
    cfg = StreamROMConfig(bpw=3.6, tps=17000, kv="sram", kv_bits=kvb, ctx=ctx, lane="sq")
    r = stream_rom(spec8, "N6", cfg, max_die=858)
    nonrom = r["total_mm2"] - r["rom_mm2"] * (1 + cfg.misc_frac)
    rom_budget = (815 - nonrom) / (1 + cfg.misc_frac)
    a = rom_budget / r["rom_bits"] * 1e6
    rows.append((f"{ctx}/{kvb}b", f"{r['kv_mm2']:.0f}", f"{rom_budget:.0f}", f"{a:.4f}",
                 f"{a / grid_unit_um2('N6'):.1f}", f"{a * 4 / grid_unit_um2('N6'):.1f}"))
table(["ctx/KV", "KV mm2", "ROM budget mm2", "um2/bit @3.6 bpw", "GU/bit", "GU per 4-bit cell"], rows)


# ------------------------------------------------------------------ scenarios
def kvcol(r):
    s = f"{r['kv_gbps']:.0f}"
    if r["n_dies"] > 1:
        s += f" ({r['kv_gbps_per_die']:.0f}/die)"
    return s + ("" if r["kv_bw_ok"] else " OVER")


def scen_rows(spec, node, max_die=400.0):
    res = []
    anc = estimate(spec, 3.6, [node], ctx=8192, kv_bits=8, max_die=max_die, tokens_per_s=150)[0]
    res.append(dict(name="taalas-anchor 3.6b (6.6 tr/param x bits/4)", total=anc["total_mm2"], rom=None,
                    kv=anc["kv_mm2"], comp=None, dies=anc["n_dies"], die=anc["max_die_mm2"], unit=anc["unit_usd"],
                    kvbw="-"))
    for bpw, lane in ((4.5, "nvfp4"), (3.6, "sq"), (3.0, "ecsq"), (2.5, "ecsq"), (2.25, "ecsq")):
        for tps, kv in ((150, "sram"), (150, "lpddr"), (17000, "sram")):
            cfg = StreamROMConfig(bpw=bpw, tps=tps, kv=kv, kv_bits=8, ctx=8192, lane=lane)
            r = stream_rom(spec, node, cfg, max_die=max_die)
            res.append(dict(name=f"stream {bpw}b {lane} {tps} t/s KV {kv}", total=r["total_mm2"], rom=r["rom_mm2"],
                            kv=r["kv_mm2"], comp=r["lanes_mm2"] + r["attn_mm2"], dies=r["n_dies"],
                            die=r["max_die_mm2"], unit=r["unit_usd"],
                            kvbw=kvcol(r) if kv == "lpddr" else "-",
                            other=r["total_mm2"] - r["rom_mm2"] - r["kv_mm2"] - r["lanes_mm2"] - r["attn_mm2"]))
    # one-hot storage cell variant for the densest case
    cfg = StreamROMConfig(bpw=2.5, tps=150, kv="lpddr", kv_bits=8, ctx=8192, lane="ecsq", cell="onehot", cell_bits=3)
    r = stream_rom(spec, node, cfg, max_die=max_die)
    res.append(dict(name="stream 2.5b ecsq 150 t/s KV lpddr, one-hot b=3 storage cells", total=r["total_mm2"],
                    rom=r["rom_mm2"], kv=r["kv_mm2"], comp=r["lanes_mm2"] + r["attn_mm2"], dies=r["n_dies"],
                    die=r["max_die_mm2"], unit=r["unit_usd"],
                    kvbw=kvcol(r),
                    other=r["total_mm2"] - r["rom_mm2"] - r["kv_mm2"] - r["lanes_mm2"] - r["attn_mm2"]))
    return res


P("## Area breakdown scenarios (central corner, binary cell, 8K context, int8 KV, max die 400 mm2, 100k units)\n")
js["scenarios"] = {}
for mname, f in MODELS.items():
    spec = load_hf_config(CFG / f)
    for node in ("N6", "28nm"):
        rs = scen_rows(spec, node)
        js["scenarios"][f"{mname}@{node}"] = rs
        P(f"### {mname} @ {node}\n")
        table(["scenario", "total mm2", "ROM", "KV SRAM", "lanes+attn", "other (PHY/IO/misc)", "dies", "max die",
               "unit $", "KV GB/s"],
              [(r["name"], f"{r['total']:.0f}", "-" if r["rom"] is None else f"{r['rom']:.0f}", f"{r['kv']:.0f}",
                "-" if r["comp"] is None else f"{r['comp']:.2f}",
                "-" if r.get("other") is None else f"{r['other']:.0f}", r["dies"], f"{r['die']:.0f}",
                f"{r['unit']:,.0f}", r["kvbw"]) for r in rs])

# corner sensitivity for the headline consumer case
P("## Corner sensitivity: Llama-3.1-8B, 2.5 b ecsq, 150 tok/s, KV lpddr int8 8K, N6\n")
rows = []
for cell, cb in (("binary", 1), ("onehot", 3)):
    for c in ("opt", "central", "pess"):
        r = stream_rom(spec8, "N6", StreamROMConfig(bpw=2.5, tps=150, kv="lpddr", kv_bits=8, ctx=8192, lane="ecsq",
                                                     cell=cell, cell_bits=cb, corner=c), max_die=400)
        rows.append((f"{cell}{'' if cell == 'binary' else cb}", c, f"{r['um2_per_bit']:.4f}", f"{r['rom_mm2']:.0f}",
                     f"{r['total_mm2']:.0f}", r["n_dies"], f"{r['unit_usd']:,.0f}"))
table(["cell", "corner", "um2/bit", "ROM mm2", "total mm2", "dies", "unit $"], rows)

(HERE / "tables.md").write_text("\n".join(out) + "\n")
(HERE / "tables.json").write_text(json.dumps(js, indent=1, default=str))
print("\n".join(out))
