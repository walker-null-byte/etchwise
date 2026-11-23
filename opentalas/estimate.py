"""Analytical area / cost / power model for LLM-scale hardwired chips (all rough; see nodes.py)."""
from __future__ import annotations
import json
import math
from pathlib import Path
from .formats import BITS_PER_WEIGHT
from .frontend import ArchSpec
from .nodes import NODES, RETICLE_MM2, WAFER_DIAMETER_MM, SRAM_ARRAY_OVERHEAD
from .chiplet import partition, interdie_bandwidth

TAALAS_TR_PER_PARAM_4B = 53e9 / 8.03e9   # ~6.6 transistors per ~4-bit parameter (HC1 / Llama 3.1 8B)
# Measured by `opentalas demo` on the unrolled digits MLP (tr per weight, incl. zero weights); see README.
MEASURED_FALLBACK = {"mxfp4": None, "nvfp4": None}


def param_breakdown(s: ArchSpec) -> dict:
    H, hd = s.hidden_size, s.head_dim
    q = H * s.num_heads * hd
    kv = 2 * H * s.num_kv_heads * hd
    o = s.num_heads * hd * H
    attn = q + kv + o
    if s.attention_bias:
        attn += s.num_heads * hd + 2 * s.num_kv_heads * hd + H
    mlp = (3 if s.gated_mlp else 2) * H * s.intermediate_size
    if s.mlp_bias:
        mlp += (2 if s.gated_mlp else 1) * s.intermediate_size + H
    norms = s.norms_per_layer * H + (2 * hd if s.qk_norm else 0)
    embed = s.vocab_size * H
    head = 0 if s.tie_embeddings else embed
    layer = attn + mlp + norms
    return dict(embed=embed, lm_head=head, attn=attn, mlp=mlp, norms=norms, layer=layer,
                final_norm=H, total=embed + head + s.num_layers * layer + H)


def bits_for(fmt) -> float:
    if isinstance(fmt, (int, float)):
        return float(fmt)
    f = str(fmt).lower()
    if f in BITS_PER_WEIGHT:
        return BITS_PER_WEIGHT[f]
    return float(f)  # "custom bits" given as a number string


def resolve_tpp(tpp, bits, fmt=None, build_root="build"):
    """Transistors per parameter. 'taalas-anchor' scales linearly with bits/4;
    'measured' reads build/*/<fmt>/synth.json from this repo's unrolled design; or a number."""
    if tpp in (None, "taalas-anchor"):
        return TAALAS_TR_PER_PARAM_4B * bits / 4.0
    if tpp == "measured":
        cands = sorted(Path(build_root).glob(f"**/{fmt}/synth.json")) if fmt else []
        if cands:
            return json.loads(cands[-1].read_text())["tr_per_param"]
        raise RuntimeError("no measured synth.json found; run `opentalas demo` first or pass a number")
    return float(tpp)


def kv_bits_per_layer(s: ArchSpec, layer_idx, ctx, kv_dtype_bits):
    c = ctx
    if s.sliding_window and s.global_every and (layer_idx + 1) % s.global_every != 0:
        c = min(ctx, s.sliding_window)
    return 2 * s.num_kv_heads * s.head_dim * c * kv_dtype_bits


def murphy_yield(area_mm2, d0):
    ad = area_mm2 / 100.0 * d0
    return 1.0 if ad == 0 else ((1 - math.exp(-ad)) / ad) ** 2


def dies_per_wafer(area_mm2, d=WAFER_DIAMETER_MM):
    return max(1, int(math.pi * (d / 2) ** 2 / area_mm2 - math.pi * d / math.sqrt(2 * area_mm2)))


def stage_items(spec, fmt_bits, tpp, ctx, kv_bits, node, overhead, embed_on_chip=True):
    """Ordered pipeline stages with area (mm^2) at one node."""
    n = NODES[node]
    pb = param_breakdown(spec)
    tr_area = lambda params: params * tpp / (n["density"] * 1e6)
    sram_area = lambda bits: bits * n["bitcell"] * 1e-6 * SRAM_ARRAY_OVERHEAD
    items = []
    if embed_on_chip:
        if spec.tie_embeddings:
            items.append(("embed+head(tied)", tr_area(pb["embed"]) * overhead))
        else:
            items.append(("embed", tr_area(pb["embed"]) * overhead))
    for i in range(spec.num_layers):
        a = tr_area(pb["layer"]) + sram_area(kv_bits_per_layer(spec, i, ctx, kv_bits))
        items.append((f"layer{i}", a * overhead))
    if embed_on_chip and not spec.tie_embeddings:
        items.append(("lm_head", tr_area(pb["lm_head"] + pb["final_norm"]) * overhead))
    return items, pb


def estimate(spec: ArchSpec, fmt="nvfp4", nodes=None, ctx=8192, volume=100000, max_die=400.0,
             tpp="taalas-anchor", kv_bits=16, overhead=1.10, embed_on_chip=True, tokens_per_s=100.0,
             act_bytes=2, pkg_per_die=8.0, pkg_per_mm2=0.03, custom_mask_fraction=1.0, build_root="build"):
    from .nodes import get_nodes
    nodes = nodes if isinstance(nodes, list) else get_nodes(nodes)
    bits = bits_for(fmt)
    t = resolve_tpp(tpp, bits, fmt if isinstance(fmt, str) else None, build_root)
    max_die = min(max_die, RETICLE_MM2)
    rows = []
    for node in nodes:
        n = NODES[node]
        items, pb = stage_items(spec, bits, t, ctx, kv_bits, node, overhead, embed_on_chip)
        r = partition_and_cost(spec, items, node, max_die, volume, tokens_per_s, act_bytes,
                               pkg_per_die, pkg_per_mm2, custom_mask_fraction)
        kv_total = sum(kv_bits_per_layer(spec, i, ctx, kv_bits) for i in range(spec.num_layers))
        r.update(kv_mm2=kv_total * n["bitcell"] * 1e-6 * SRAM_ARRAY_OVERHEAD * overhead,
                 power_w=tokens_per_s * pb["total"] * n["pj"] * 1e-12, tpp=t, params=pb["total"], bits=bits)
        rows.append(r)
    return rows


def die_economics(areas, node, volume, pkg_per_die=8.0, pkg_per_mm2=0.03, custom_mask_fraction=1.0) -> dict:
    """Yield, silicon, packaging, NRE and unit cost for a set of die areas (one of each per unit) at a node."""
    n = NODES[node]
    silicon, yields = 0.0, []
    for a in areas:
        y = murphy_yield(a, n["d0"])
        yields.append(y)
        silicon += n["wafer"] / (dies_per_wafer(a) * y)
    pkg = sum(pkg_per_die + pkg_per_mm2 * a for a in areas)
    nre = n["nre"] * (1 + (len(areas) - 1) * custom_mask_fraction)
    return dict(total_mm2=sum(areas), n_dies=len(areas), max_die_mm2=max(areas), min_die_mm2=min(areas),
                yield_min=min(yields), dpw_max=dies_per_wafer(max(areas)), silicon_usd=silicon,
                package_usd=pkg, nre_usd=nre, unit_usd=silicon + pkg + nre / volume)


def partition_and_cost(spec, items, node, max_die, volume, tokens_per_s=100.0, act_bytes=2, pkg_per_die=8.0,
                       pkg_per_mm2=0.03, custom_mask_fraction=1.0, per_die_fixed=0.0) -> dict:
    """Pipeline-partition ordered stage items [(name, mm2)] into dies of at most max_die (each die also
    carries `per_die_fixed` mm2, e.g. a compute/IO block) and cost them."""
    cap = max_die - per_die_fixed
    if cap <= 0:
        raise ValueError(f"per-die fixed area {per_die_fixed:.1f} mm2 exceeds max die {max_die:.0f} mm2")
    dies, slices = partition(items, cap)
    for d in dies:
        d.area += per_die_fixed
    r = die_economics([d.area for d in dies], node, volume, pkg_per_die, pkg_per_mm2, custom_mask_fraction)
    links = interdie_bandwidth(spec, dies, slices, tokens_per_s, act_bytes)
    r.update(node=node, link_gbps_max=max(links) if links else 0.0, sliced=bool(slices), dies=dies)
    return r


def format_table(rows, spec, fmt, ctx, volume, max_die) -> str:
    r0 = rows[0]
    head = (f"{spec.name}: {r0['params'] / 1e9:.3f}B params | format={fmt} ({r0['bits']:.2f} b/w) | "
            f"{r0['tpp']:.2f} tr/param | ctx={ctx} | volume={volume:,} | max die={max_die:g} mm2")
    cols = ["node", "area mm2", "KV mm2", "dies", "die mm2", "yield", "Si $/unit", "pkg $", "NRE $M", "unit $", "W@100t/s*"]
    lines = [head, "  ".join(f"{c:>10}" for c in cols)]
    for r in rows:
        flag = "!" if r["sliced"] else " "
        lines.append("  ".join(f"{v:>10}" for v in [
            r["node"], f"{r['total_mm2']:.0f}", f"{r['kv_mm2']:.0f}", f"{r['n_dies']}{flag}",
            f"{r['max_die_mm2']:.0f}", f"{r['yield_min']:.2f}", f"{r['silicon_usd']:,.0f}",
            f"{r['package_usd']:,.0f}", f"{r['nre_usd'] / 1e6:.1f}", f"{r['unit_usd']:,.0f}",
            f"{r['power_w']:.1f}"]))
    lines.append("  ! = at least one layer exceeds a die and is tensor-sliced across dies. "
                 "*switching-energy lower bound (no leakage, clock, SRAM, IO) at --tps; scales linearly. Rough estimates; see opentalas/nodes.py.")
    return "\n".join(lines)
