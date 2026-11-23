"""Verilog emitter: fully unrolled, weights hardwired as shift/add networks.

Architecture (per layer module `ot_layerN`, registered output, valid bit):
  * input x_i = signed int8 slices of in_vec.
  * per neuron j, per block b: group inputs by |m| and sign:  s_m = sum(+x) - sum(-x)
    P_jb = p1 + 3*p3, p1 = s1 + 2 s2 + 4 s4 + 8 s8,  p3 = s3 + 2 s6 + 4 s12
    (3*p3 = (p3<<1)+p3, so 3x/6x/12x are shift-add; zero weights emit nothing).
  * block scale S_jb: canonical-signed-digit shift/add of P_jb (a single shift when S is a
    power of two, i.e. always for MXFP4; a few adders for NVFP4). No `*` operators are emitted.
  * acc_j = sum_b t_jb + B_j, then (hidden) CSD multiply by M, +rounding constant, arithmetic
    shift right by sh, clamp to [lo,127]; (final) acc_j is the output.
All intermediate wires have exact worst-case widths from golden.layer_widths.
Throughput 1 inference/clock; latency = number of layers cycles.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .golden import layer_widths, sbits
from .ir import HWModel

TOP = "opentalas_top"


def csd(n: int):
    """Canonical signed digit decomposition: list of (sign, shift) with n = sum sign*2^shift."""
    out, k = [], 0
    while n:
        if n & 1:
            d = 2 - (n & 3)  # +1 if n%4==1, -1 if n%4==3
            out.append((d, k))
            n -= d
        n >>= 1
        k += 1
    return out


def shl(v, k):
    return v if k == 0 else f"({v} <<< {k})"


def csd_expr(v: str, n: int) -> str:
    """Expression for v*n using shifts and adds only (n >= 0)."""
    t = csd(n)
    if not t:
        return "0"
    s = ""
    for i, (sg, k) in enumerate(t):
        term = shl(v, k)
        s += (("-" if sg < 0 else "") + term) if i == 0 else (" - " if sg < 0 else " + ") + term
    return s


def const(w, v):
    return f"{w}'sd{v}" if v >= 0 else f"(-{w}'sd{-v})"


def sum_expr(terms):
    """terms: list of (sign, name)."""
    s = ""
    for i, (sg, nm) in enumerate(terms):
        s += (("-" if sg < 0 else "") + nm) if i == 0 else (" - " if sg < 0 else " + ") + nm
    return s


def emit_layer(L, idx: int) -> str:
    wd = layer_widths(L)
    WA = wd["WA"]
    ow = WA if L.final else 8
    nb = L.S.shape[1]
    bs = L.block_size
    o = []
    w = o.append
    w(f"module ot_layer{idx} (")
    w("  input clk, input rst, input in_valid,")
    w(f"  input [{L.in_dim * 8 - 1}:0] in_vec,")
    w(f"  output reg out_valid, output reg [{L.out_dim * ow - 1}:0] out_vec);")
    for i in range(L.in_dim):
        w(f"  wire signed [7:0] x{i} = in_vec[{i * 8 + 7}:{i * 8}];")
    for j in range(L.out_dim):
        accterms = []
        for b in range(nb):
            S = int(L.S[j, b])
            row = L.codes[j, b * bs:(b + 1) * bs]
            if S == 0 or not row.any():
                continue
            groups = {}
            for ii, m in enumerate(row):
                if m:
                    groups.setdefault(abs(int(m)), []).append((1 if m > 0 else -1, f"x{b * bs + ii}"))
            pre = f"n{j}_b{b}"
            for m, terms in groups.items():
                bound = len(terms) * L.xmax
                w(f"  wire signed [{sbits(bound) - 1}:0] {pre}_s{m} = {sum_expr(terms)};")
            cnt = {m: len(t) for m, t in groups.items()}

            def comb(ms):  # ms: list of (m, shift)
                present = [(m, k) for m, k in ms if m in groups]
                if not present:
                    return None
                bound = sum(cnt[m] << k for m, k in present) * L.xmax
                return present, bound

            parts = []
            for tag, ms in (("p1", [(1, 0), (2, 1), (4, 2), (8, 3)]), ("p3", [(3, 0), (6, 1), (12, 2)])):
                c = comb(ms)
                if c:
                    present, bound = c
                    expr = " + ".join(shl(f"{pre}_s{m}", k) for m, k in present)
                    w(f"  wire signed [{sbits(bound) - 1}:0] {pre}_{tag} = {expr};")
                    parts.append((tag, bound))
            pbound = int(wd["P_bound"][j, b])
            pw = sbits(pbound)
            pexpr = []
            for tag, _ in parts:
                pexpr.append(f"{pre}_p1" if tag == "p1" else f"({pre}_p3 <<< 1) + {pre}_p3")
            w(f"  wire signed [{pw - 1}:0] {pre}_p = {' + '.join(pexpr)};")
            tw = sbits(pbound * S)
            w(f"  wire signed [{tw - 1}:0] {pre}_t = {csd_expr(pre + '_p', S)};")
            accterms.append(f"{pre}_t")
        bias = int(L.B[j])
        expr = " + ".join(accterms) if accterms else "0"
        if bias:
            expr += (" + " if bias > 0 else " - ") + f"{WA}'sd{abs(bias)}"
        w(f"  wire signed [{WA - 1}:0] acc{j} = {expr};")
        if not L.final:
            WPR = wd["WPR"]
            w(f"  wire signed [{WPR - 1}:0] q{j} = {csd_expr(f'acc{j}', L.M)};")
            w(f"  wire signed [{WPR - 1}:0] r{j} = q{j} + {WPR}'sd{1 << (L.sh - 1)};")
            w(f"  wire signed [{WPR - 1}:0] z{j} = r{j} >>> {L.sh};")
            lo = 0 if L.relu else -128
            w(f"  wire signed [7:0] y{j} = (z{j} > 127) ? 8'sd127 : (z{j} < {lo}) ? {const(8, lo)} : $signed(z{j}[7:0]);")
    outs = ", ".join((f"acc{j}" if L.final else f"y{j}") for j in reversed(range(L.out_dim)))
    w("  always @(posedge clk) begin")
    w("    out_valid <= rst ? 1'b0 : in_valid;")
    w(f"    out_vec <= {{{outs}}};")
    w("  end")
    w("endmodule")
    return "\n".join(o) + "\n"


def emit_top(hw: HWModel) -> str:
    n = len(hw.layers)
    ows = [layer_widths(L)["WA"] if L.final else 8 for L in hw.layers]
    o = [f"module {TOP} (input clk, input rst, input in_valid,",
         f"  input [{hw.layers[0].in_dim * 8 - 1}:0] in_vec,",
         f"  output out_valid, output [{hw.layers[-1].out_dim * ows[-1] - 1}:0] out_vec);"]
    for i, L in enumerate(hw.layers):
        o.append(f"  wire v{i}; wire [{L.out_dim * ows[i] - 1}:0] d{i};")
        src_v = "in_valid" if i == 0 else f"v{i - 1}"
        src_d = "in_vec" if i == 0 else f"d{i - 1}"
        o.append(f"  ot_layer{i} u{i} (.clk(clk), .rst(rst), .in_valid({src_v}), .in_vec({src_d}), "
                 f".out_valid(v{i}), .out_vec(d{i}));")
    o.append(f"  assign out_valid = v{n - 1};")
    o.append(f"  assign out_vec = d{n - 1};")
    o.append("endmodule")
    return "\n".join(o) + "\n"


def emit_verilog(hw: HWModel) -> str:
    hdr = (f"// OpenTalas generated design: {hw.name}, format {hw.fmt}, F={hw.F}\n"
           f"// Fully unrolled, weights hardwired. Do not edit.\n")
    return hdr + "".join(emit_layer(L, i) for i, L in enumerate(hw.layers)) + emit_top(hw)


def manifest(hw: HWModel) -> dict:
    layers = []
    for i, L in enumerate(hw.layers):
        wd = layer_widths(L)
        layers.append(dict(
            index=i, in_dim=L.in_dim, out_dim=L.out_dim, params=int(L.codes.size),
            nonzero=int(np.count_nonzero(L.codes)), block_size=L.block_size,
            n_blocks=int(L.S.shape[1]), relu=L.relu, final=L.final, M=L.M, shift=L.sh,
            in_scale=L.in_scale, out_scale=L.out_scale, acc_width=wd["WA"],
            requant_product_width=wd.get("WPR"), out_width=wd["WA"] if L.final else 8,
            input_width=8))
    return dict(name=hw.name, format=hw.fmt, F=hw.F, in_scale=hw.in_scale, top=TOP,
                effective_bits_per_weight=hw.bits_per_weight,
                total_params=sum(l["params"] for l in layers),
                total_nonzero=sum(l["nonzero"] for l in layers),
                latency_cycles=len(layers), throughput="1 inference/clock", layers=layers)


def save_hw(hw: HWModel, outdir) -> None:
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    arr, meta = {}, []
    for i, L in enumerate(hw.layers):
        arr[f"codes{i}"], arr[f"S{i}"], arr[f"B{i}"] = L.codes, L.S, L.B
        meta.append(dict(in_dim=L.in_dim, out_dim=L.out_dim, block_size=L.block_size, M=L.M, sh=L.sh,
                         relu=L.relu, final=L.final, in_scale=L.in_scale, out_scale=L.out_scale, xmax=L.xmax))
    np.savez(out / "hw.npz", **arr)
    (out / "hw.json").write_text(json.dumps(dict(name=hw.name, fmt=hw.fmt, F=hw.F, in_scale=hw.in_scale,
                                                 bits_per_weight=hw.bits_per_weight, layers=meta), indent=1))


def load_hw(outdir) -> HWModel:
    from .ir import HWLayer
    out = Path(outdir)
    j = json.loads((out / "hw.json").read_text())
    z = np.load(out / "hw.npz")
    layers = [HWLayer(m["in_dim"], m["out_dim"], m["block_size"], z[f"codes{i}"], z[f"S{i}"], z[f"B{i}"],
                      m["M"], m["sh"], m["relu"], m["final"], m["in_scale"], m["out_scale"], m["xmax"])
              for i, m in enumerate(j["layers"])]
    return HWModel(j["name"], j["fmt"], j["F"], j["in_scale"], layers, j["bits_per_weight"])


def write_design(hw: HWModel, outdir, test_X=None, n_vectors=256) -> Path:
    """Write design.v, manifest.json, hw.npz/json and (optionally) test vectors to outdir."""
    from .golden import forward, quantize_input
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "design.v").write_text(emit_verilog(hw))
    (out / "manifest.json").write_text(json.dumps(manifest(hw), indent=1))
    save_hw(hw, out)
    if test_X is not None:
        xq = quantize_input(np.asarray(test_X)[:n_vectors], hw.in_scale)
        np.savetxt(out / "vectors_in.txt", xq, fmt="%d")
    return out
