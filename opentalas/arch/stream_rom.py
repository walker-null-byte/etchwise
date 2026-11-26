"""Stream-ROM chip model: weights in mask ROM, streamed every token in a fixed order through compute lanes.

Area = ROM (bits x ROM cell model) + KV cache (on-die SRAM, or external LPDDR + PHY) + compute block
(lanes + shared precompute + attention MACs, from the Yosys lane numbers) + misc. Dies/yield/cost reuse
estimate.partition_and_cost / die_economics.

Provenance of numbers
  MEASURED  lane transistors per (weight/clock): LANE_TR below, from research/hw/run_lanes.py (Yosys).
  MODELED   ROM area per bit (arch/rom.py: GU scaling + calibrated cell/periphery corners), SRAM area
            (nodes.py bitcell x 1.6), transistors -> mm2 via nodes.py achieved logic density.
  ASSUMED   power constants (POWER below), readout constants (rom.READOUT), engineering NRE (nodes.py eng_nre_usd),
            everything in StreamROMConfig defaults (utilisation, datapath overhead, misc, IO, PHY area,
            DRAM price) and the single-stream timing model below.

Timing model (single user, decode): every streamed weight is read from ROM and multiplied once per token,
so weights/clock = streamed_params x tok/s / (clock x utilisation). Lanes and sense amplifiers are shared
by all layers on a die (each ROM macro holds rows from every layer; the fixed order walks through them).
With a pipeline of several dies and one user, only one die works at a time, so EVERY die carries a compute
block sized for the full rate (conservative; batching several users would amortise it).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict, field
from ..estimate import param_breakdown, kv_bits_per_layer, partition_and_cost
from ..nodes import NODES, SRAM_ARRAY_OVERHEAD
from . import rom

# MEASURED (research/hw/lane_synth.json, W=16 lanes, min of default and -booth Yosys mapping where both ran).
# transistors per (weight / clock); "pre" = shared precompute transistors per activation (nvfp4: 3x) or per
# activation pair (vq), shared by all lanes that see the same activations in the same clock.
LANE_TR = {
    "nvfp4":    dict(tr_wpc=1602, pre=207, pre_per="activation"),
    "ecsq":     dict(tr_wpc=6537, pre=0, pre_per=None),       # 16 Huffman decoders (lmax 12) + MAC
    "sq":       dict(tr_wpc=2399, pre=0, pre_per=None),       # int6 q x int8, fixed-length codes
    "sq4":      dict(tr_wpc=2002, pre=0, pre_per=None),
    "vq4":      dict(tr_wpc=1739, pre=10356, pre_per="pair"),  # 2-D VQ, 4-bit index per pair (2 bpw)
    "vq6":      dict(tr_wpc=6164, pre=24064, pre_per="pair"),  # 3 bpw
    "vq8":      dict(tr_wpc=24733, pre=65190, pre_per="pair"),  # 4 bpw
    "mac_int8": dict(tr_wpc=2809, pre=0, pre_per=None),       # attention q.K / p.V MAC
}
# POWER model constants (ASSUMED unless marked). Energies at N6 / 0.75 V; scaled by (Vdd/0.75)^2 x (cpp/57) for other nodes.
POWER = dict(
    rom_bit_fj_sky130=283.0,   # MEASURED (research/circuit SPICE): full-swing bitline recharge per bit, R=512, SKY130 1.8 V
    rom_periph_mult=3.0,       # ASSUMED: sense amp + decode + clock multiply the bitline energy
    wire_pj_bit_mm=0.06,       # ASSUMED: on-chip wire ~0.2 pF/mm x V^2 x activity 0.5 at 0.75 V
    sram_pj_bit=0.10,          # ASSUMED: on-die SRAM read energy per bit incl. periphery
    lpddr_pj_bit=5.0,          # ASSUMED: LPDDR5X access energy ~4-5 pJ/bit (typical datasheet-level figure)
    dram_static_w_per_gb=0.1,  # ASSUMED: LPDDR background/refresh
    leak_w_mm2_logic=0.03,     # ASSUMED: logic + SRAM + misc leakage, W/mm2 (N6-ish, typical-temperature)
    leak_w_mm2_rom=0.005,      # ASSUMED: ROM array (1 off-state transistor per cell, high-Vt)
)
VDD = {"N4": 0.75, "N6": 0.75, "N7": 0.75, "12nm": 0.8, "16nm": 0.8, "28nm": 0.9, "40nm": 1.0, "65nm": 1.1, "130nm": 1.8}
HUFFDEC_TR = 4130            # one decoder alone, lmax 12, 16-bit fetch (MEASURED)

DATAPATH_FACTOR = {"opt": 1.5, "central": 2.0, "pess": 3.0}   # ASSUMED: FIFOs, act buffers, control, wiring
DATAPATH_FACTOR.update(sky130_1l=2.0, sky130_2l=2.0)   # measured-cell ROM corners reuse the central datapath
# ASSUMED LPDDR5X x64 PHY + controller area (mm2); PHYs/IO scale poorly with node.
LPDDR_PHY_MM2 = {"N4": 8.0, "N6": 8.0, "N7": 8.0, "12nm": 10.0, "16nm": 10.0, "28nm": 12.0,
                 "40nm": 15.0, "65nm": 18.0, "130nm": 25.0}


@dataclass
class StreamROMConfig:
    bpw: float = 4.5                 # bits per weight, block linears (entropy-coded average allowed)
    embed_bpw: float | None = 8.0    # embeddings / LM head bits. Default 8 = what the quality study kept (review C2); None = bpw
    tps: float = 150.0               # tokens/s per user (single stream)
    clock_ghz: float = 1.0
    kv: str = "sram"                 # 'sram' on die | 'lpddr' external
    kv_bits: int = 16
    ctx: int = 8192
    embed: str = "rom"               # 'rom' | 'external' (untied models only: 1 row per token)
    cell: str = "binary"             # 'binary' | 'onehot'
    cell_bits: int = 3               # bits per one-hot cell
    corner: str = "central"          # central = primary; opt / sky130_1l / sky130_2l = optimistic sensitivities (rom.py)
    lane: str | None = None          # nvfp4|ecsq|sq|sq4|vq4|vq6|vq8 (default: nvfp4 if bpw>=4.5 else ecsq)
    lane_w: int = 16
    util: float = 0.8                # ASSUMED lane utilisation (pipeline bubbles, attention phases)
    share_lanes: int = 1024          # lanes sharing one activation chunk / precompute (ASSUMED)
    lpddr_gbps: float = 68.0         # LPDDR5X x64 budget
    dram_usd_per_gb: float = 4.0     # ASSUMED
    dram_min_gb: float = 1.0
    misc_frac: float = 0.10          # ASSUMED clock tree, power grid, control, test, nonlinear units
    io_mm2: float = 4.0              # ASSUMED host interface, PLL, pads per die
    eng_nre_usd: float | None = None  # ASSUMED engineering NRE (design+verification+IP) for the first die design; None = nodes.py
    eng_extra_die_frac: float = 0.3  # ASSUMED fraction of eng NRE for each further (different) die design
    readout_ref_tps: float = 150.0   # tok/s at which the corner periphery factor is calibrated (rom.readout_mm2)

    def lane_kind(self):
        if self.lane:
            return self.lane
        return "nvfp4" if self.bpw >= 4.5 else "ecsq"


def _attn_macs_per_token(spec, ctx):
    tot = 0
    for i in range(spec.num_layers):
        c = ctx
        if spec.sliding_window and spec.global_every and (i + 1) % spec.global_every != 0:
            c = min(ctx, spec.sliding_window)
        tot += 2 * spec.num_heads * spec.head_dim * c
    return tot


def compute_block(spec, cfg: StreamROMConfig, streamed: float, node) -> dict:
    """Per-die compute block sized for the full single-stream rate."""
    c, _ = rom._corner(cfg.corner)
    f = cfg.clock_ghz * 1e9
    lane = cfg.lane_kind()
    lt = LANE_TR[lane]
    wpc = streamed * cfg.tps / (f * cfg.util)
    n_lanes = math.ceil(wpc / cfg.lane_w)
    lane_tr = wpc * lt["tr_wpc"]
    groups = math.ceil(n_lanes / cfg.share_lanes)
    pre_tr = 0.0
    if lt["pre_per"] == "activation":
        pre_tr = groups * cfg.lane_w * lt["pre"]
    elif lt["pre_per"] == "pair":
        pre_tr = groups * cfg.lane_w / 2 * lt["pre"]
    macs = _attn_macs_per_token(spec, cfg.ctx)
    mpc = macs * cfg.tps / (f * cfg.util)
    attn_tr = mpc * LANE_TR["mac_int8"]["tr_wpc"] * (1.0 if cfg.kv_bits <= 8 else 2.0)  # 16-bit KV: ASSUMED 2x
    dp = DATAPATH_FACTOR[c]
    dens = NODES[node]["density"] * 1e6
    return dict(lane=lane, wpc=wpc, n_lanes=n_lanes, lane_tr=lane_tr, pre_tr=pre_tr, attn_macs_per_token=macs,
                attn_mpc=mpc, attn_tr=attn_tr, datapath_factor=dp,
                logic_tr=(lane_tr + pre_tr + attn_tr) * dp,
                lanes_mm2=(lane_tr + pre_tr) * dp / dens, attn_mm2=attn_tr * dp / dens)


def stream_rom(spec, node="N6", cfg: StreamROMConfig | None = None, max_die=858.0, volume=100000,
               pkg_per_die=8.0, pkg_per_mm2=0.03, custom_mask_fraction=1.0) -> dict:
    cfg = cfg or StreamROMConfig()
    n = NODES[node]
    pb = param_breakdown(spec)
    ebpw = cfg.embed_bpw if cfg.embed_bpw is not None else cfg.bpw
    embed_where = cfg.embed
    notes = []
    if embed_where == "external" and spec.tie_embeddings:
        notes.append("tied embeddings: LM head needs the matrix every token, so it stays in ROM")
        embed_where = "rom"
    lin = pb["attn"] + pb["mlp"]
    a_bit = rom.um2_per_bit(cfg.cell, cfg.cell_bits, cfg.corner, node) * 1e-6        # mm2 per stored bit
    sram = lambda bits: bits * n["bitcell"] * 1e-6 * SRAM_ARRAY_OVERHEAD
    kv_layer = [kv_bits_per_layer(spec, i, cfg.ctx, cfg.kv_bits) for i in range(spec.num_layers)]
    kv_total_bits = sum(kv_layer)
    m = 1 + cfg.misc_frac
    items, rom_bits, kv_mm2, rom_mm2 = [], 0.0, 0.0, 0.0
    head_params = pb["embed"] if spec.tie_embeddings else pb["lm_head"]
    stream_bits = spec.num_layers * lin * cfg.bpw + head_params * ebpw        # weight bits read per token
    rom_bits_pre = (spec.num_layers * (lin * cfg.bpw + pb["norms"] * 16) + pb["final_norm"] * 16
                    + (pb["embed"] * ebpw if (spec.tie_embeddings or embed_where == "rom") else 0.0)
                    + (pb["lm_head"] * ebpw if not spec.tie_embeddings else 0.0))
    # throughput-dependent readout periphery: relative to the corner factor's calibration throughput
    ro_static_mm2 = rom_bits_pre * a_bit
    ro_len_mm2 = min(ro_static_mm2, max_die)       # wire length scales with the per-die array, not the multi-die total
    ro_extra = (rom.readout_mm2(stream_bits * cfg.tps, ro_len_mm2, node)
                - rom.readout_mm2(stream_bits * cfg.readout_ref_tps, ro_len_mm2, node))
    ro_scale = max(0.95, 1.0 + ro_extra / ro_static_mm2) if ro_static_mm2 > 0 else 1.0
    a_bit_static = a_bit
    a_bit = a_bit * ro_scale

    def add(name, rbits, kvbits=0.0):
        nonlocal rom_bits, kv_mm2, rom_mm2
        ra = rbits * a_bit
        ka = sram(kvbits) if cfg.kv == "sram" else 0.0
        rom_bits += rbits
        rom_mm2 += ra
        kv_mm2 += ka
        items.append((name, (ra + ka) * m))

    if spec.tie_embeddings:
        add("embed+head(tied)", pb["embed"] * ebpw)
    elif embed_where == "rom":
        add("embed", pb["embed"] * ebpw)
    for i in range(spec.num_layers):
        add(f"layer{i}", lin * cfg.bpw + pb["norms"] * 16, kv_layer[i])
    if not spec.tie_embeddings:
        add("lm_head", pb["lm_head"] * ebpw + pb["final_norm"] * 16)
    elif pb["final_norm"]:
        rom_bits += pb["final_norm"] * 16
    streamed = spec.num_layers * lin + head_params

    cb = compute_block(spec, cfg, streamed, node)
    phy = LPDDR_PHY_MM2[node] if cfg.kv == "lpddr" else 0.0
    fixed = (cb["lanes_mm2"] + cb["attn_mm2"] + phy) * m + cfg.io_mm2
    r = partition_and_cost(spec, items, node, min(max_die, 858.0), volume, cfg.tps, 2, pkg_per_die, pkg_per_mm2,
                           custom_mask_fraction, per_die_fixed=fixed)
    nd = r["n_dies"]
    kv_bytes = kv_total_bits / 8
    kv_gbps = kv_bytes * cfg.tps / 1e9
    ext_embed_bytes = pb["embed"] * ebpw / 8 if (embed_where == "external" and not spec.tie_embeddings) else 0.0
    dram_gb = 0.0
    if cfg.kv == "lpddr":
        dram_gb = max(cfg.dram_min_gb * nd, (kv_bytes + ext_embed_bytes) / 1e9)   # one x64 PHY + DRAM per die
    dram_usd = dram_gb * cfg.dram_usd_per_gb
    per_die_kv_gbps = kv_gbps if nd == 1 else max(
        sum(kv_layer[int(nm[5:].split("[")[0])] for nm, _ in d.items if nm.startswith("layer")) / 8 * cfg.tps / 1e9
        for d in r["dies"])
    bpc = rom.bits_per_cell(cfg.cell, cfg.cell_bits)
    # ---- cost split: silicon+package+DRAM | mask NRE | engineering NRE (see nodes.py eng_nre_usd, ASSUMED) ----
    eng1 = cfg.eng_nre_usd if cfg.eng_nre_usd is not None else n["eng_nre_usd"]
    eng_nre = eng1 * (1 + (nd - 1) * cfg.eng_extra_die_frac)
    var_usd = r["silicon_usd"] + r["package_usd"] + dram_usd
    # ---- power / energy (POWER constants ASSUMED; no measured power) ----
    P = POWER
    vs = (VDD[node] / 0.75) ** 2
    nscale = vs * (n["cpp_nm"] / 57.0)
    rom_pj = P["rom_bit_fj_sky130"] * 1e-3 * (VDD[node] / 1.8) ** 2 * (n["cpp_nm"] / 460.0) * P["rom_periph_mult"]
    wire_mm = rom.READOUT["wire_len_frac"] * math.sqrt(rom_mm2 / max(nd, 1)) if rom_mm2 > 0 else 0.0
    wire_pj = P["wire_pj_bit_mm"] * vs * wire_mm
    rate_bits = stream_bits * cfg.tps
    p_rom = rate_bits * rom_pj * 1e-12
    p_wire = rate_bits * wire_pj * 1e-12
    p_mac = cfg.tps * (streamed + cb["attn_macs_per_token"]) * n["pj"] * 1e-12
    kv_read_bits = kv_total_bits * cfg.tps
    p_kv = kv_read_bits * (P["sram_pj_bit"] * nscale if cfg.kv == "sram" else P["lpddr_pj_bit"]) * 1e-12
    p_dram_static = dram_gb * P["dram_static_w_per_gb"]
    logic_mm2 = r["total_mm2"] - rom_mm2 * (1 + cfg.misc_frac)
    p_leak = (P["leak_w_mm2_rom"] * rom_mm2 * (1 + cfg.misc_frac) + P["leak_w_mm2_logic"] * logic_mm2)
    power = dict(rom_read_w=p_rom, wire_w=p_wire, mac_w=p_mac, kv_w=p_kv, dram_static_w=p_dram_static, leak_w=p_leak)
    power["total_w"] = sum(power.values())
    r.update(
        arch="stream-rom", cfg=asdict(cfg), params=pb["total"], streamed_params=streamed, bits=cfg.bpw,
        embed_bpw=ebpw, rom_bits=rom_bits, rom_mm2=rom_mm2, kv_mm2=kv_mm2,
        lanes_mm2=cb["lanes_mm2"] * nd, attn_mm2=cb["attn_mm2"] * nd, phy_mm2=phy * nd,
        io_mm2=cfg.io_mm2 * nd, misc_mm2=(rom_mm2 + kv_mm2 + (cb["lanes_mm2"] + cb["attn_mm2"] + phy) * nd) * cfg.misc_frac,
        um2_per_bit=a_bit * 1e6, compute=cb, kv_bytes_per_token=kv_bytes, kv_gbps=kv_gbps,
        kv_gbps_per_die=per_die_kv_gbps if cfg.kv == "lpddr" else 0.0,
        kv_bw_ok=(cfg.kv != "lpddr") or per_die_kv_gbps <= cfg.lpddr_gbps,
        dram_gb=dram_gb, dram_usd=dram_usd, unit_usd=r["unit_usd"] + dram_usd, chip_unit_usd=r["unit_usd"],
        # unit_usd = silicon + package + DRAM + mask NRE/volume (the original definition, kept for compatibility)
        unit_usd_no_nre=var_usd, mask_nre_usd=r["nre_usd"], eng_nre_usd=eng_nre, volume=volume,
        unit_usd_all=var_usd + (r["nre_usd"] + eng_nre) / volume,
        all_in_bpw=rom_bits / pb["total"], stream_bits_per_token=stream_bits, rom_read_tbps=rate_bits / 1e12,
        readout_mm2=rom_bits * (a_bit - a_bit_static), readout_scale=ro_scale,
        power=power, j_per_token=power["total_w"] / cfg.tps,
        transistors=dict(rom=rom_bits / bpc, sram=(kv_total_bits * 6 if cfg.kv == "sram" else 0.0),
                         logic=cb["logic_tr"] * nd),
        power_w=power["total_w"], power_mac_lb_w=p_mac, notes=notes)
    r["transistors"]["total"] = sum(r["transistors"].values())
    return r


def estimate_stream_rom(spec, nodes, cfg, max_die=858.0, volume=100000, custom_mask_fraction=1.0):
    from ..nodes import get_nodes
    nodes = nodes if isinstance(nodes, list) else get_nodes(nodes)
    return [stream_rom(spec, nd, cfg, max_die, volume, custom_mask_fraction=custom_mask_fraction) for nd in nodes]


HC1 = dict(mm2=815.0, transistors=53e9, tps=17000.0, params=8.03e9)   # Taalas HC1 (press-level: cnx-software, heise)


def taalas_corner_check(spec, corners=None, ctxs=(1024, 2048, 4096, 8192), kv_bits=(8, 16), node="N6", bpw=3.6,
                        tps=17000.0, cell="binary", cell_bits=3, lane="sq", max_die=858.0) -> list[dict]:
    """HC1-configuration prediction for every ROM corner over the free unknowns (context, KV bits).

    Llama-3.1-8B-like spec, `bpw` b/w everywhere (embeddings too: the press numbers give 8.03B params at a 3/6-bit
    mix), 17k tok/s single stream, KV in on-die SRAM, single die up to the reticle. Each row also carries the area
    with the old FLAT periphery (readout_ref_tps = tps, i.e. no throughput term). This is a consistency check against
    ONE press-level data point (815 mm2, ~53B transistors), not a validation: central was committed together with the
    check, N6 logic density is derived from HC1 itself, and context/KV precision are unknown.
    """
    corners = corners or list(rom.CORNERS)
    rows = []
    for corner in corners:
        for ctx in ctxs:
            for kvb in kv_bits:
                kw = dict(bpw=bpw, embed_bpw=bpw, tps=tps, kv="sram", kv_bits=kvb, ctx=ctx, cell=cell,
                          cell_bits=cell_bits, corner=corner, lane=lane)
                r = stream_rom(spec, node, StreamROMConfig(**kw), max_die=max_die)
                flat = stream_rom(spec, node, StreamROMConfig(**kw, readout_ref_tps=tps), max_die=max_die)
                rows.append(dict(corner=corner, ctx=ctx, kv_bits=kvb, mm2=r["total_mm2"], flat_mm2=flat["total_mm2"],
                                 n_dies=r["n_dies"], rom_mm2=r["rom_mm2"], kv_mm2=r["kv_mm2"],
                                 readout_mm2=r["readout_mm2"], tr=r["transistors"]["total"],
                                 power_w=r["power"]["total_w"], vs_real=r["total_mm2"] / HC1["mm2"] - 1))
    return rows


def taalas_range(rows) -> dict:
    """Per corner: min/max predicted area over the free unknowns, and the nearest-to-815 setting."""
    out = {}
    for c in dict.fromkeys(r["corner"] for r in rows):
        rs = [r for r in rows if r["corner"] == c]
        best = min(rs, key=lambda r: abs(r["mm2"] - HC1["mm2"]))
        out[c] = dict(lo=min(r["mm2"] for r in rs), hi=max(r["mm2"] for r in rs),
                      flat_lo=min(r["flat_mm2"] for r in rs), flat_hi=max(r["flat_mm2"] for r in rs),
                      contains_815=min(r["mm2"] for r in rs) <= HC1["mm2"] <= max(r["mm2"] for r in rs),
                      closest=(best["ctx"], best["kv_bits"], best["mm2"]),
                      p_w_closest=best["power_w"])
    return out


def format_taalas_check(rows) -> str:
    rng = taalas_range(rows)
    lines = ["Taalas HC1 consistency check (Llama-3.1-8B, N6, 17k tok/s, 3.6 b everywhere, KV in SRAM, single die; "
             "real HC1: ~815 mm2, ~53B transistors; 150 vs 17,000 tok/s matters: our consumer design is 150)"]
    lines.append(f"  {'corner':<10} {'mm2 range':>11} {'flat-periph':>12} {'815 inside':>10}  closest to 815 (ctx/KV)   role")
    for c, g in rng.items():
        lines.append(f"  {c:<10} {g['lo']:5.0f}-{g['hi']:<5.0f} {g['flat_lo']:5.0f}-{g['flat_hi']:<6.0f} "
                     f"{'yes' if g['contains_815'] else 'NO':>10}  {g['closest'][2]:5.0f} @ {g['closest'][0]}/{g['closest'][1]}b"
                     f"{'':<8}{rom.CORNER_ROLE[c].split(':')[0]}")
    lines.append("  Consistent with (not validated by) the press data point only if 815 mm2 lies inside the range; "
                 "no power model is validated (HC1 power is press-level only).")
    return "\n".join(lines)


def volume_sweep(r, volumes=(10_000, 100_000, 1_000_000)) -> list[dict]:
    """Unit cost split at several volumes: silicon+package+DRAM | + mask NRE/volume | + engineering NRE/volume."""
    out = []
    for v in volumes:
        no = r["unit_usd_no_nre"]
        mask = no + r["mask_nre_usd"] / v
        out.append(dict(volume=v, no_nre=no, with_mask=mask, with_all=mask + r["eng_nre_usd"] / v))
    return out


def format_stream_table(rows, spec, cfg: StreamROMConfig, volume, max_die) -> str:
    r0 = rows[0]
    head = (f"{spec.name}: stream-ROM | {r0['params'] / 1e9:.3f}B params | {cfg.bpw:g} b/w (embed {r0['embed_bpw']:g}; "
            f"all-in {r0['all_in_bpw']:.2f} b/w) | "
            f"cell={cfg.cell}{'' if cfg.cell == 'binary' else f'/{cfg.cell_bits}b'} corner={cfg.corner} | "
            f"lane={r0['compute']['lane']} | {cfg.tps:g} tok/s @ {cfg.clock_ghz:g} GHz | KV {cfg.kv} {cfg.kv_bits}b "
            f"ctx={cfg.ctx} | embed={cfg.embed} | volume={volume:,} | max die={max_die:g} mm2")
    cols = ["node", "area mm2", "ROM", "KV", "lanes", "attn", "PHY+IO", "misc", "dies", "die mm2", "yield",
            "$ no NRE", "+mask", "+eng", "KV GB/s", "W", "J/token"]
    lines = [head, "  ".join(f"{c:>9}" for c in cols)]
    for r in rows:
        kvbw = f"{r['kv_gbps']:.0f}" + ("" if r["kv_bw_ok"] else "!")
        if r["cfg"]["kv"] == "lpddr" and r["n_dies"] > 1:
            kvbw += f" ({r['kv_gbps_per_die']:.0f}/die)"
        lines.append("  ".join(f"{v:>9}" for v in [
            r["node"], f"{r['total_mm2']:.0f}", f"{r['rom_mm2']:.0f}", f"{r['kv_mm2']:.0f}", f"{r['lanes_mm2']:.1f}",
            f"{r['attn_mm2']:.1f}", f"{r['phy_mm2'] + r['io_mm2']:.0f}", f"{r['misc_mm2']:.0f}",
            f"{r['n_dies']}{'*' if r['sliced'] else ''}", f"{r['max_die_mm2']:.0f}", f"{r['yield_min']:.2f}",
            f"{r['unit_usd_no_nre']:,.0f}", f"{r['unit_usd']:,.0f}", f"{r['unit_usd_all']:,.0f}", kvbw,
            f"{r['power']['total_w']:.1f}", f"{r['j_per_token']:.3f}"]))
    lines.append("  Columns sum to area (misc = misc_frac x the others). Cost per unit: '$ no NRE' = silicon + package + "
                 "external DRAM; '+mask' adds mask NRE/volume; '+eng' adds the ASSUMED engineering NRE/volume "
                 "(design + verification + IP; nodes.py eng_nre_usd or cfg.eng_nre_usd). "
                 "KV GB/s = full KV read per token x tok/s ('!' = exceeds the LPDDR budget). * = tensor-sliced stage. "
                 "Lanes: Yosys-measured; ROM: modeled; rest assumed. W / J per token: ASSUMED-constant model, no measured power.")
    lines.append(f"  ROM read {r0['rom_read_tbps']:.1f} Tbit/s; readout periphery term {r0['readout_mm2']:.1f} mm2 "
                 f"(calibrated at {cfg.readout_ref_tps:g} tok/s).")
    for r in rows:
        eng = r["eng_nre_usd"]
        lines.append(f"  {r['node']}: mask NRE ${r['mask_nre_usd'] / 1e6:.1f}M, engineering NRE ${eng / 1e6:.1f}M (assumed); "
                     f"power W: " + ", ".join(f"{k[:-2]} {v:.2f}" for k, v in r["power"].items() if k != "total_w"))
        sw = volume_sweep(r)
        lines.append("    volume sweep ($/unit no NRE | +mask | +mask+eng): " + "; ".join(
            f"{x['volume']:,}: {x['no_nre']:,.0f} | {x['with_mask']:,.0f} | {x['with_all']:,.0f}" for x in sw))
    for r in rows:
        for nt in r["notes"]:
            lines.append(f"  note: {nt}")
        break
    return "\n".join(lines)
