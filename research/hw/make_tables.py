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
from opentalas.arch.stream_rom import (StreamROMConfig, stream_rom, LANE_TR, taalas_corner_check, taalas_range,
                                       volume_sweep, HC1)
from opentalas.nodes import NODES, grid_unit_um2

HERE = Path(__file__).resolve().parent
CFG = HERE.parent.parent / "examples" / "configs"
MODELS = {"Llama-3.2-1B": "llama-3.2-1b.json", "Llama-3.2-3B": "llama-3.2-3b.json", "Llama-3.1-8B": "llama-3.1-8b.json"}
CORNERS5 = ["opt", "sky130_1l", "sky130_2l", "central", "pess"]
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
    for c in CORNERS5:
        row.append(f"{rom.um2_per_bit('binary', 1, c, node):.4f}")
    for c in CORNERS5:
        row.append(f"{rom.um2_per_bit('onehot', 3, c, node):.4f}")
    row.append(f"{NODES[node]['bitcell'] * 1.6:.4f}")
    rows.append(row)
table(["node", "GU (1e-3 um2)"] + [f"binary {c}" for c in CORNERS5] + [f"onehot3 {c}" for c in CORNERS5]
      + ["6T SRAM array"], rows)
P("Values are um^2 per stored bit including macro periphery. One-hot vs binary, GU per bit incl. periphery (N6):\n")
rows = []
for b in range(1, 7):
    row = [("binary" if b == 1 else f"one-hot b={b}"), 2 ** b - 1]
    for c in CORNERS5:
        row.append(f"{rom.gu_per_bit('binary' if b == 1 else 'onehot', b, c, 'N6'):.2f}")
    rows.append(row)
table(["cell", "select lines"] + [f"{c} GU/bit" for c in CORNERS5], rows)
P("`central` is the primary corner; `opt`, `sky130_1l`, `sky130_2l` are optimistic sensitivities and `pess` a pessimistic "
  "one (they are not equally likely: see Section 5).\n")


# ------------------------------------------------------------------ Taalas consistency check
spec8 = load_hf_config(CFG / "llama-3.1-8b.json")
spec1 = load_hf_config(CFG / "llama-3.2-1b.json")
P("## Taalas HC1 consistency check (Llama 3.1 8B, N6, 17k tok/s, single die up to reticle)\n")
P("Prediction of the HC1 configuration (3.6 bpw everywhere, 17,000 tok/s single stream, KV in on-die SRAM) for every "
  "ROM corner, over the unknown context (1K-8K) and KV precision (8/16 b). Real HC1: ~815 mm2, ~53B transistors "
  "(press-level). 'flat' = the old model with a flat periphery factor (no throughput term). 815 inside = the "
  "real area lies inside the predicted range, i.e. the corner is consistent with the anchor. Our consumer design runs at "
  "150 tok/s with KV in LPDDR; HC1 numbers are 17,000 tok/s and unknown KV location/context, and there is no measured "
  "power for either.\n")
trows = taalas_corner_check(spec8)
js["taalas_corners"] = trows
rng = taalas_range(trows)
js["taalas_range"] = rng
table(["corner", "role", "range mm2 (readout term)", "range mm2 (flat periphery)", "815 inside", "closest to 815 (ctx/KV)"],
      [(c, rom.CORNER_ROLE[c], f"{g['lo']:.0f}-{g['hi']:.0f}",
        f"{g['flat_lo']:.0f}-{g['flat_hi']:.0f}", "yes" if g["contains_815"] else "**NO**",
        f"{g['closest'][2]:.0f} ({g['closest'][0]}/{g['closest'][1]}b)") for c, g in rng.items()])
P("Central corner detail, binary cell (area incl. throughput-dependent readout term; flat in brackets):\n")
rows = []
for r in trows:
    if r["corner"] == "central":
        rows.append((f"{r['ctx']}/{r['kv_bits']}b", f"{r['rom_mm2']:.0f}", f"{r['readout_mm2']:.0f}", f"{r['kv_mm2']:.0f}",
                     f"{r['mm2']:.0f} ({r['flat_mm2']:.0f})", r["n_dies"], f"{r['tr'] / 1e9:.1f}", f"{r['power_w']:.0f}",
                     f"{r['vs_real'] * 100:+.0f}%"))
table(["ctx/KV", "ROM mm2", "of which readout", "KV mm2", "total mm2 (flat)", "dies", "Gtr", "W (assumed model)",
       "vs 815"], rows)
P("One-hot cells at the central corner (3.6 bpw: 3-bit cells; 4.0 bpw: the 4-bit one-hot cell per weight of the CEO's description):\n")
rows = []
js["taalas_onehot"] = []
for cell, cb, bpw in (("onehot", 3, 3.6), ("onehot", 4, 4.0)):
    for ctx, kvb in ((1024, 16), (2048, 16), (4096, 16), (4096, 8), (8192, 16)):
        cfg = StreamROMConfig(bpw=bpw, embed_bpw=bpw, tps=17000, kv="sram", kv_bits=kvb, ctx=ctx, cell=cell, cell_bits=cb,
                              corner="central", lane="sq")
        r = stream_rom(spec8, "N6", cfg, max_die=858)
        tr = r["transistors"]
        js["taalas_onehot"].append(dict(cell_bits=cb, bpw=bpw, ctx=ctx, kv_bits=kvb, total_mm2=r["total_mm2"], n_dies=r["n_dies"], tr=tr))
        rows.append((f"{cell}{cb}", bpw, f"{ctx}/{kvb}b", f"{r['rom_mm2']:.0f}", f"{r['kv_mm2']:.0f}", f"{r['total_mm2']:.0f}",
                     r["n_dies"], f"{tr['total'] / 1e9:.1f}", f"{tr['rom'] / 1e9:.1f}/{tr['sram'] / 1e9:.1f}/{tr['logic'] / 1e9:.1f}"))
table(["cell", "bpw", "ctx/KV", "ROM mm2", "KV mm2", "total mm2", "dies", "Gtr total", "Gtr ROM/SRAM/logic"], rows)

P("Effective ROM area per bit (incl. readout term) if the die is exactly 815 mm2 (central compute/misc/IO, KV SRAM as listed):\n")
rows = []
for ctx, kvb in ((1024, 16), (2048, 16), (4096, 16), (8192, 16), (4096, 8)):
    cfg = StreamROMConfig(bpw=3.6, embed_bpw=3.6, tps=17000, kv="sram", kv_bits=kvb, ctx=ctx, lane="sq")
    r = stream_rom(spec8, "N6", cfg, max_die=858)
    nonrom = r["total_mm2"] - r["rom_mm2"] * (1 + cfg.misc_frac)
    rom_budget = (815 - nonrom) / (1 + cfg.misc_frac)
    a = rom_budget / r["rom_bits"] * 1e6
    rows.append((f"{ctx}/{kvb}b", f"{r['kv_mm2']:.0f}", f"{rom_budget:.0f}", f"{a:.4f}",
                 f"{a / grid_unit_um2('N6'):.1f}", f"{a * 4 / grid_unit_um2('N6'):.1f}"))
table(["ctx/KV", "KV mm2", "ROM budget mm2", "um2/bit @3.6 bpw", "GU/bit", "GU per 4-bit cell"], rows)


# ------------------------------------------------------------------ matched-quality scenarios
# Bits to match come from research/quant (results*.json; research/review/interp.py re-derives them):
#   3/6-mix quality: ECSQ 2.74 (1.5B) - 2.78 (0.5B); NVFP4-RTN quality: ECSQ 3.17; INT3 g64+Had+GPTQ quality: ECSQ 2.89.
MATCHED = {
    "3/6-mix quality": [
        ("Taalas-style 3/6 mix g64 + GPTQ, no rotation (our proxy)", 3.76, "sq"),
        ("INT3 g64 + Had + GPTQ (fixed rate; better quality than the target)", 3.30, "sq"),
        ("ECSQ + Had + GPTQ (entropy coded; 2.74-2.78, 2.78 used)", 2.78, "ecsq")],
    "NVFP4-RTN quality": [
        ("NVFP4 RTN", 4.50, "nvfp4"),
        ("INT4 per-row + Had + GPTQ (fixed rate; better quality than the target)", 4.02, "sq4"),
        ("ECSQ + Had + GPTQ (3.16-3.21, 3.17 used)", 3.17, "ecsq")],
    "INT3 g64 + Had + GPTQ quality": [
        ("INT3 g64 + Had + GPTQ", 3.30, "sq"),
        ("ECSQ + Had + GPTQ (2.89-2.91, 2.89 used)", 2.89, "ecsq")],
}
SCEN = dict(tps=150, kv="lpddr", kv_bits=8, ctx=4096)      # consumer scenario; 8B at 4K int8 KV needs 40 GB/s < 68
EMBED = 8.0                                                  # embedding / LM head bits in every format (as in the quality study)


def run(spec, node, bpw, lane, corner="central", cell="binary", cb=3, max_die=858.0, **kw):
    cfg = StreamROMConfig(bpw=bpw, embed_bpw=EMBED, lane=lane, corner=corner, cell=cell, cell_bits=cb, **{**SCEN, **kw})
    return stream_rom(spec, node, cfg, max_die=max_die)


def rowof(name, bpw, r):
    return (name, f"{bpw:.2f}", f"{r['all_in_bpw']:.2f}", f"{r['total_mm2']:.0f}", f"{r['rom_mm2']:.0f}",
            f"{r['lanes_mm2'] + r['attn_mm2']:.2f}", f"{r['phy_mm2'] + r['io_mm2'] + r['misc_mm2']:.0f}", r["n_dies"],
            f"{r['unit_usd_no_nre']:,.0f}", f"{r['unit_usd']:,.0f}", f"{r['unit_usd_all']:,.0f}",
            f"{r['power']['total_w']:.1f}", f"{r['j_per_token']:.3f}")


SH = ["format", "block bpw", "all-in bpw", "total mm2", "ROM", "lanes+attn", "PHY/IO/misc", "dies", "$ no NRE",
      "+mask NRE", "+mask+eng NRE", "W", "J/token"]
P("## Matched-quality scenarios\n")
P("Every comparison below is between formats of EQUAL perplexity, using the measured bits-to-match numbers from "
  "research/quant (`results.json`, `results_1p5b.json`; `research/review/interp.py` re-derives them): ECSQ + Had + GPTQ "
  "needs 2.74-2.78 bpw for 3/6-mix quality, 3.16-3.21 bpw for NVFP4-RTN quality and 2.89-2.91 bpw for INT3 g64 + Had + GPTQ "
  "quality (block linears, including scales and code tables). Embedding / LM head are 8-bit in every row (all-in bpw column). "
  "Consumer configuration: 150 tok/s single stream, KV in LPDDR5X int8, 4K context, max die 858 mm2, 100k units; "
  "'$ no NRE' = silicon + package + DRAM, '+mask NRE' adds $12M/volume (N6) or $4.5M/volume (28nm), '+mask+eng NRE' adds "
  "the ASSUMED engineering NRE ($30M N6, $8M 28nm, nodes.py). Power/energy use ASSUMED constants (no measured power).\n")
js["matched"] = {}
for mname, f in MODELS.items():
    spec = load_hf_config(CFG / f)
    for node in ("N6", "28nm"):
        for group, items in MATCHED.items():
            rs = [(nm, bpw, run(spec, node, bpw, lane)) for nm, bpw, lane in items]
            js["matched"][f"{mname}@{node}/{group}"] = [dict(name=nm, bpw=bpw, total_mm2=r["total_mm2"], all_in_bpw=r["all_in_bpw"],
                     n_dies=r["n_dies"], usd_no_nre=r["unit_usd_no_nre"], usd_mask=r["unit_usd"], usd_all=r["unit_usd_all"],
                     power_w=r["power"]["total_w"], j_per_token=r["j_per_token"]) for nm, bpw, r in rs]
            P(f"### {mname} @ {node}: {group}\n")
            rows = [rowof(nm, bpw, r) for nm, bpw, r in rs]
            a, b = rs[0][2]["total_mm2"], rs[-1][2]["total_mm2"]
            table(SH, rows)
            P(f"ECSQ vs the first row (a different format at the same quality): area {100 * (b / a - 1):+.0f}%; vs the INT3/INT4 "
              f"+Had row: {100 * (b / rs[1][2]['total_mm2'] - 1):+.0f}%.\n" if len(rs) == 3 else
              f"ECSQ vs INT3 g64 + Had + GPTQ at equal quality: area {100 * (b / a - 1):+.0f}%.\n")

# ---- one-hot cells and the optimistic corners, at 3/6-mix-matched quality, 8B and 1B
P("## ROM cell and corner sensitivity at 3/6-mix-matched quality (ECSQ 2.78 bpw, 8-bit embedding)\n")
P("`central` is the primary corner. `sky130_*` and `opt` are optimistic sensitivities (the sky130 corners predict the "
  "HC1 configuration at ~497 mm2 under the old flat periphery against the real 815 mm2, Section 5), so their rows are "
  "lower bounds on area, not predictions; the b=2 one-hot rows additionally rely on an undrawn met3 strap. Never quote them as "
  "the headline.\n")
js["corner_sens"] = {}
for mname, f in (("Llama-3.1-8B", "llama-3.1-8b.json"), ("Llama-3.2-1B", "llama-3.2-1b.json")):
    spec = load_hf_config(CFG / f)
    for node in ("N6", "28nm"):
        rows, js["corner_sens"][f"{mname}@{node}"] = [], []
        for corner in ("central", "sky130_2l", "sky130_1l", "opt", "pess"):
            for cell, cb in (("binary", 1), ("onehot", 2), ("onehot", 3)):
                r = run(spec, node, 2.78, "ecsq", corner=corner, cell=cell, cb=cb)
                nm = f"{corner} {cell}{'' if cell == 'binary' else cb}"
                rows.append(rowof(nm, 2.78, r)[:1] + rowof(nm, 2.78, r)[2:])
                js["corner_sens"][f"{mname}@{node}"].append(dict(corner=corner, cell=cell, cell_bits=cb, total_mm2=r["total_mm2"],
                    usd_no_nre=r["unit_usd_no_nre"], usd_mask=r["unit_usd"], usd_all=r["unit_usd_all"], n_dies=r["n_dies"],
                    power_w=r["power"]["total_w"], j_per_token=r["j_per_token"], all_in_bpw=r["all_in_bpw"]))
        P(f"### {mname} @ {node}\n")
        table(["corner / cell", "all-in bpw", "total mm2", "ROM", "lanes+attn", "PHY/IO/misc", "dies", "$ no NRE",
               "+mask NRE", "+mask+eng NRE", "W", "J/token"], rows)

# ---- cost vs volume (10k / 100k / 1M)
P("## Unit cost vs volume (3/6-mix-matched ECSQ 2.78 bpw, central binary, 150 tok/s, LPDDR int8 KV 4K)\n")
P("Unit cost = silicon + package + DRAM ('no NRE') + mask NRE/volume + engineering NRE/volume. The engineering NRE "
  "(design, verification, IP licences, bring-up) is an ASSUMPTION (nodes.py `eng_nre_usd`; override with `--eng-nre`), "
  "chosen for a simple regular streaming chip, far below full-SoC figures. Mask-set costs are analyst estimates "
  "(nodes.py). Per-model masks are charged once; metal-only weight programming is not assumed.\n")
rows = []
js["volume"] = []
for mname, f in MODELS.items():
    spec = load_hf_config(CFG / f)
    for node in ("N6", "28nm"):
        for nm, bpw, lane in (("ECSQ 2.78", 2.78, "ecsq"), ("INT3 g64+Had 3.30", 3.30, "sq"), ("3/6 mix 3.76", 3.76, "sq")):
            r = run(spec, node, bpw, lane)
            sw = volume_sweep(r)
            js["volume"].append(dict(model=mname, node=node, fmt=nm, sweep=sw, mask_nre=r["mask_nre_usd"], eng_nre=r["eng_nre_usd"]))
            rows.append((mname, node, nm, f"{r['total_mm2']:.0f}", r["n_dies"], f"{r['unit_usd_no_nre']:,.0f}") +
                        tuple(f"{x['with_mask']:,.0f} / {x['with_all']:,.0f}" for x in sw))
table(["model", "node", "format", "mm2", "dies", "$ no NRE", "10k: +mask / +mask+eng", "100k: +mask / +mask+eng",
       "1M: +mask / +mask+eng"], rows)

# ---- HC1 comparison (same quality, with the caveats spelled out)
P("## Comparison with HC1 (all the caveats)\n")
P("HC1 (press-level): ~815 mm2 at N6, ~53B transistors, 17,000 tok/s. Our rows differ: 150 vs 17,000 tok/s; KV in LPDDR "
  "(150 tok/s rows) or on-die SRAM (17k rows); context 4K (assumed for HC1, unknown); our lane/compute areas are untimed "
  "(Yosys gate counts, no P&R or timing); there is no measured power for HC1 and our power is a model with assumed "
  "constants. Same quality (3/6-mix) for ours; HC1's real quality is not public.\n")
rows = []
js["hc1_cmp"] = []
for nm, bpw, lane, tps, kv, kvb, ctx in (("our ECSQ 2.78", 2.78, "ecsq", 150, "lpddr", 8, 4096),
                                         ("our ECSQ 2.78", 2.78, "ecsq", 17000, "sram", 16, 4096),
                                         ("our 3/6-mix proxy 3.76 (sq lane)", 3.76, "sq", 17000, "sram", 16, 4096),
                                         ("our ECSQ 2.78", 2.78, "ecsq", 17000, "sram", 8, 4096)):
    r = stream_rom(spec8, "N6", StreamROMConfig(bpw=bpw, embed_bpw=EMBED, lane=lane, tps=tps, kv=kv, kv_bits=kvb, ctx=ctx), max_die=858)
    js["hc1_cmp"].append(dict(name=nm, tps=tps, kv=kv, kv_bits=kvb, ctx=ctx, total_mm2=r["total_mm2"], n_dies=r["n_dies"],
                              power_w=r["power"]["total_w"], j_per_token=r["j_per_token"], tr=r["transistors"]))
    rows.append((nm, f"{tps:,}", f"{kv} {kvb}b", ctx, f"{r['total_mm2']:.0f}", r["n_dies"], f"{r['transistors']['total'] / 1e9:.1f}",
                 f"{r['power']['total_w']:.0f}", f"{r['j_per_token']:.3f}"))
rows.append(("Taalas HC1 (press)", "17,000", "unknown", "unknown", "~815", 1, "~53", "n/a (press-level only)", "n/a"))
table(["design (8B, N6, central, 8-bit embed)", "tok/s", "KV", "ctx", "mm2", "dies", "Gtr", "W (model)", "J/token"], rows)

(HERE / "tables.md").write_text("\n".join(out) + "\n")
(HERE / "tables.json").write_text(json.dumps(js, indent=1, default=str))
print("\n".join(out))
