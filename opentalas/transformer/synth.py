"""Yosys synthesis of ot_core with ROM/RAM modules as blackboxes; transistor counts per block (same cell table as
opentalas/synth.py) and separate storage-bit accounting."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..arch.lanes import cell_transistors
from ..synth import run_yosys

# block -> top module synthesised (flattened) for that block
BLOCKS = {
    "sequencer": "ot_seq",
    "matvec_engine": "ot_mv",          # lanes (decoders + MACs) + row requant + stream control
    "vector_unit": "ot_vu",
    "lane_only": "ot_ecsq_lane",       # sub-block of the matvec engine (L decoders + int MAC + accumulator)
    "huffdec_1": "ot_huffdec",         # one Huffman decoder
    "core_total": "ot_core",           # everything (glue = total - seq - mv - vu)
}
SRAM_T_PER_BIT = 6          # 6T SRAM bitcell (array only, no periphery)
FF_T_PER_BIT = 24           # master-slave D flip-flop (register-file style storage)


def _synth_one(b: Path, top: str):
    stats = (b / f"stat_{top}.json").resolve()
    run_yosys(f"read_verilog -lib ot_rom.v ot_ram.v; read_verilog ot_core.v; hierarchy -top {top}; "
              f"synth -flatten -top {top}; abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX; opt_clean; "
              f"tee -q -o {stats} stat -json", cwd=b, timeout=3000)
    d = json.loads(stats.read_text())["design"]
    cells = {k: v for k, v in d["num_cells_by_type"].items() if k.startswith("$_")}
    bb = {k: v for k, v in d["num_cells_by_type"].items() if not k.startswith("$_")}
    tr = sum(n * cell_transistors(k) for k, n in cells.items())
    ff = sum(n * cell_transistors(k) for k, n in cells.items() if "DFF" in k)
    nff = sum(n for k, n in cells.items() if "DFF" in k)
    return dict(top=top, cells=cells, blackboxes=bb, gates=sum(cells.values()), transistors=tr, ff_transistors=ff,
                n_ff=nff)


def synthesize(build_dir, meta=None, jobs=6) -> dict:
    b = Path(build_dir)
    with ThreadPoolExecutor(jobs) as ex:
        futs = {name: ex.submit(_synth_one, b, top) for name, top in BLOCKS.items()}
        res = {name: f.result() for name, f in futs.items()}
    glue = res["core_total"]["transistors"] - sum(res[k]["transistors"] for k in ("sequencer", "matvec_engine", "vector_unit"))
    out = dict(blocks=res, glue_transistors=glue)
    if meta:
        rams = meta["rams"]
        roms = meta["roms"]
        wbits = sum(roms[f"w{i}"]["bits"] for i in range(meta["L"]))
        out["storage"] = dict(
            ram_bits=rams, ram_bits_total=sum(rams.values()),
            ram_bits_ex_kv=sum(v for k, v in rams.items() if k not in ("kc", "vc")),
            kv_bits_at_512=2 * 8 * meta["n_layers"] * 512 * meta["kv_dim"],
            sram_transistors_6T=SRAM_T_PER_BIT * sum(rams.values()),
            flop_transistors_if_regfile=FF_T_PER_BIT * sum(rams.values()),
            rom_bits={k: v["bits"] for k, v in roms.items() if not k.startswith("w")},
            weight_rom_bits=wbits,
            rom_bits_total=sum(v["bits"] for v in roms.values()))
    (b / "synth_transformer.json").write_text(json.dumps(out, indent=1))
    return out


def format_report(res, params=None) -> str:
    B = res["blocks"]
    L = ["Synthesis of ot_core (generic gates, Yosys; ROM/RAM modules are blackboxes):",
         f"  {'block':<18}{'gates':>9}{'flops':>8}{'transistors':>14}{'of which FF':>13}"]
    rows = [("sequencer", "sequencer"), ("matvec_engine", "matvec engine"), ("  lane_only", "  of which lanes"),
            ("  huffdec_1", "  1 Huffman dec"), ("vector_unit", "vector unit")]
    for k, label in rows:
        r = B[k.strip()]
        L.append(f"  {label:<18}{r['gates']:>9,}{r['n_ff']:>8,}{r['transistors']:>14,}{r['ff_transistors']:>13,}")
    L.append(f"  {'top - sum(blocks)':<18}{'':>9}{'':>8}{res['glue_transistors']:>14,}   (T-RAM write mux glue minus cross-module constant folding)")
    t = B["core_total"]
    L.append(f"  {'TOTAL logic':<18}{t['gates']:>9,}{t['n_ff']:>8,}{t['transistors']:>14,}{t['ff_transistors']:>13,}")
    if "storage" in res:
        s = res["storage"]
        L.append("Storage (blackboxes, bits):")
        L.append("  RAM: " + ", ".join(f"{k}={v:,}" for k, v in s["ram_bits"].items()) + f"  (total {s['ram_bits_total']:,};"
                 f" KV at 512 ctx = {s['kv_bits_at_512']:,})")
        L.append(f"  ROM: weights {s['weight_rom_bits']:,}  other " + ", ".join(f"{k}={v:,}" for k, v in s["rom_bits"].items())
                 + f"  (total {s['rom_bits_total']:,})")
        L.append(f"  RAM transistors at 6T/bit = {s['sram_transistors_6T']:,}; as flop regfile = {s['flop_transistors_if_regfile']:,}")
    return "\n".join(L)
