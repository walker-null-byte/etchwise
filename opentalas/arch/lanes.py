"""Stream-ROM compute lanes: Verilog generators, bit-exact Python reference models, CXXRTL simulation
and Yosys synthesis (same transistor-per-cell table as opentalas/synth.py).

A *lane* computes one output row's dot product: every clock it receives W weights (streamed out of ROM
in a fixed order) and the W matching int8 activations (broadcast to all lanes from an activation buffer),
and adds the W products into an accumulator. `acc_clr` starts a new row. Variants:

  nvfp4  W E2M1 codes (sign + 3-bit magnitude index) + one E4M3 block scale per 16 weights. m*x for
         m = 2*|value| in {0,1,2,3,4,6,8,12} is a mux of x<<k / (3x)<<k; 3x is precomputed once per
         activation and broadcast to all lanes (`ot_x3_pre`, reported separately). Signs are folded into the
         adder tree (one's complement + popcount). Block partial sum P (16 weights) x E4M3 scale:
         P * m4 << (max(e,1)-1), m4 = (e?8:0)+mant (the result is P*scale*2^9, exact integer).
  ecsq   W canonical-Huffman decoders (`ot_huffdec`, one independent bitstream each, 1 symbol/clock)
         feeding W integer q x int8 multipliers (q in [-31,31]), adder tree, accumulator.
  sq     the ecsq MAC without decoders (fixed-length integer codes, e.g. from one-hot ROM cells);
         with qbits=8 it is the int8 x int8 MAC used for attention (q.K, p.V).
  vq     2-D VQ: weights in pairs, b-bit index into a 2^b-entry constant codebook (c0,c1).
         `ot_vq_pre` computes d_k = c0_k*x0 + c1_k*x1 for all k once per activation pair (shift/add with
         shared odd multiples); it is shared by every lane that sees the same pair, so it is reported
         separately. The lane is a 2^b:1 mux of the d bus per pair + adder tree + accumulator.

Per-row scales (ECSQ step, VQ row scale, NVFP4 per-tensor FP32 scale) are applied once per row at
requantisation, outside the lane (amortised over K inputs), and are not included.
"""
from __future__ import annotations
import json
import math
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from ..synth import run_yosys, TRANSISTORS
from ..rtl import csd_expr

E2M1_M = [0, 1, 2, 3, 4, 6, 8, 12]      # m = 2*|value| for magnitude index 0..7


def sbits(bound: int) -> int:
    return int(bound).bit_length() + 1


def to_s(u, w):
    u &= (1 << w) - 1
    return u - (1 << w) if u >> (w - 1) else u


def wrap(v, w):
    return to_s(v, w)


def pack(vals, w):
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & ((1 << w) - 1)) << (i * w)
    return out


def unpack(u, w, n, signed=True):
    vals = [(u >> (i * w)) & ((1 << w) - 1) for i in range(n)]
    return [to_s(v, w) for v in vals] if signed else vals


@dataclass
class Design:
    top: str
    verilog: str
    ins: list                 # [(name, width)] (clk is implicit)
    outs: list                # [(name, width)]
    weights_per_clock: float = 0.0
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------------------------- MAC body
def _mac_body(o, W, qnames, qb, acc_w, en="mac_en"):
    """Products q_w*x_w (signed), adder tree, accumulator. qnames[w] are signed wires of width qb."""
    pw = qb + 8
    for w in range(W):
        o.append(f"  wire signed [7:0] x_{w} = x[{w * 8 + 7}:{w * 8}];")
        o.append(f"  wire signed [{pw - 1}:0] pr_{w} = {qnames[w]} * x_{w};")
    sw = sbits(W * (1 << (qb - 1)) * 128)
    o.append(f"  wire signed [{sw - 1}:0] psum = {' + '.join(f'pr_{w}' for w in range(W))};")
    o.append(f"  always @(posedge clk) if ({en}) acc <= (acc_clr ? {acc_w}'sd0 : acc) + psum;")


def gen_sq_lane(W, qbits=6, acc_w=28) -> Design:
    o = ["module ot_sq_lane (input clk, input mac_en, input acc_clr,",
         f"  input [{W * qbits - 1}:0] q, input [{W * 8 - 1}:0] x,",
         f"  output reg signed [{acc_w - 1}:0] acc);"]
    for w in range(W):
        o.append(f"  wire signed [{qbits - 1}:0] q_{w} = q[{w * qbits + qbits - 1}:{w * qbits}];")
    _mac_body(o, W, [f"q_{w}" for w in range(W)], qbits, acc_w)
    o.append("endmodule")
    return Design("ot_sq_lane", "\n".join(o) + "\n",
                  [("mac_en", 1), ("acc_clr", 1), ("q", W * qbits), ("x", W * 8)], [("acc", acc_w)],
                  W, dict(kind="sq", W=W, qbits=qbits, acc_w=acc_w))


def model_sq(W, qbits, acc_w, stim):
    acc, out = 0, []
    for st in stim:
        if st["mac_en"]:
            q, x = unpack(st["q"], qbits, W), unpack(st["x"], 8, W)
            acc = wrap((0 if st["acc_clr"] else acc) + sum(a * b for a, b in zip(q, x)), acc_w)
        out.append(dict(acc=acc & ((1 << acc_w) - 1)))
    return out


# ----------------------------------------------------------------------------------------------- NVFP4
def gen_nvfp4_lane(W, acc_w=44, share3x=True) -> Design:
    assert 16 % W == 0, "W must divide the NVFP4 block size 16"
    PW = sbits(16 * 12 * 128)
    o = ["module ot_nvfp4_lane (input clk, input en, input blk_first, input blk_last, input acc_clr,",
         f"  input [{W * 8 - 1}:0] x, " + (f"input [{W * 10 - 1}:0] x3, " if share3x else "")
         + f"input [{W * 4 - 1}:0] c, input [7:0] s,",
         f"  output reg signed [{acc_w - 1}:0] acc);"]
    for w in range(W):
        o.append(f"  wire signed [7:0] x_{w} = x[{w * 8 + 7}:{w * 8}];")
        o.append(f"  wire signed [9:0] t_{w} = " + (f"x3[{w * 10 + 9}:{w * 10}];" if share3x
                                                     else f"x_{w} + (x_{w} <<< 1);"))
        o.append(f"  reg signed [11:0] g_{w};")
        o.append(f"  always @* case (c[{w * 4 + 2}:{w * 4}])")
        for k, e in enumerate(["12'sd0", f"x_{w}", f"x_{w} <<< 1", f"t_{w}", f"x_{w} <<< 2",
                               f"t_{w} <<< 1", f"x_{w} <<< 3", f"t_{w} <<< 2"]):
            o.append(f"    3'd{k}: g_{w} = {e};")
        o.append("  endcase")
        o.append(f"  wire signed [11:0] h_{w} = g_{w} ^ {{12{{c[{w * 4 + 3}]}}}};")
    terms = [f"h_{w}" for w in range(W)] + [f"$signed({{1'b0, c[{w * 4 + 3}]}})" for w in range(W)]
    if W < 16:
        o.append(f"  reg signed [{PW - 1}:0] P;")
        terms = [f"(blk_first ? {PW}'sd0 : P)"] + terms
    o.append(f"  wire signed [{PW - 1}:0] psum = {' + '.join(terms)};")
    o += ["  wire [3:0] e = s[6:3];",
          "  wire [4:0] m4 = {1'b0, (e != 4'd0), s[2:0]};",
          "  wire [3:0] sh = (e == 4'd0) ? 4'd0 : e - 4'd1;",
          f"  wire signed [{PW + 4}:0] prod = psum * $signed(m4);",
          f"  wire signed [{acc_w - 1}:0] pe = prod;",
          f"  wire signed [{acc_w - 1}:0] t = pe <<< sh;"]
    if W == 16:
        o.append(f"  always @(posedge clk) if (en) acc <= (acc_clr ? {acc_w}'sd0 : acc) + t;")
    else:
        o.append("  always @(posedge clk) if (en) begin")
        o.append(f"    if (blk_last) acc <= (acc_clr ? {acc_w}'sd0 : acc) + t; else P <= psum;")
        o.append("  end")
    o.append("endmodule")
    ins = [("en", 1), ("blk_first", 1), ("blk_last", 1), ("acc_clr", 1), ("x", W * 8)]
    if share3x:
        ins.append(("x3", W * 10))
    ins += [("c", W * 4), ("s", 8)]
    return Design("ot_nvfp4_lane", "\n".join(o) + "\n", ins, [("acc", acc_w)], W,
                  dict(kind="nvfp4", W=W, acc_w=acc_w, share3x=share3x))


def gen_x3_pre(W) -> Design:
    o = [f"module ot_x3_pre (input clk, input [{W * 8 - 1}:0] x, output [{W * 10 - 1}:0] x3);"]
    for w in range(W):
        o.append(f"  wire signed [7:0] x_{w} = x[{w * 8 + 7}:{w * 8}];")
        o.append(f"  wire signed [9:0] t_{w} = x_{w} + (x_{w} <<< 1);")
        o.append(f"  assign x3[{w * 10 + 9}:{w * 10}] = t_{w};")
    o.append("endmodule")
    return Design("ot_x3_pre", "\n".join(o) + "\n", [("x", W * 8)], [("x3", W * 10)], W, dict(kind="x3_pre", W=W))


def e4m3_int(s):
    """E4M3 byte -> (m4, shift) with value*2^9 = m4 << shift."""
    e, m = (s >> 3) & 15, s & 7
    return ((8 if e else 0) + m, max(e, 1) - 1)


def model_nvfp4(W, acc_w, stim):
    P, acc, out = 0, 0, []
    for st in stim:
        if st["en"]:
            xs = unpack(st["x"], 8, W)
            cs = unpack(st["c"], 4, W, signed=False)
            ps = sum(E2M1_M[c & 7] * x * (-1 if c & 8 else 1) for c, x in zip(cs, xs))
            psum = ps + (0 if (W == 16 or st["blk_first"]) else P)
            if W == 16 or st["blk_last"]:
                m4, sh = e4m3_int(st["s"])
                acc = wrap((0 if st["acc_clr"] else acc) + ((psum * m4) << sh), acc_w)
            else:
                P = psum
        out.append(dict(acc=acc & ((1 << acc_w) - 1)))
    return out


def nvfp4_stimulus(W, rows, K, rng, share3x=True):
    """Random rows of K weights (E2M1 codes) and activations; returns (stim, per-row exact results)."""
    stim, nb = [], K // 16
    for r in range(rows):
        codes = rng.integers(0, 16, size=K)
        xs = rng.integers(-128, 128, size=K)
        scales = rng.integers(0, 0x7F, size=nb)       # E4M3 bytes, positive, excluding NaN 0x7F
        for k0 in range(0, K, W):
            b = k0 // 16
            st = dict(en=1, blk_first=int(k0 % 16 == 0), blk_last=int((k0 + W) % 16 == 0),
                      acc_clr=int(b == 0), x=pack(xs[k0:k0 + W], 8), c=pack(codes[k0:k0 + W], 4),
                      s=int(scales[b]))
            if share3x:
                st["x3"] = pack([3 * int(v) for v in xs[k0:k0 + W]], 10)
            stim.append(st)
    stim.append(dict(en=0, blk_first=0, blk_last=0, acc_clr=0, x=0, c=0, s=0, **({"x3": 0} if share3x else {})))
    return stim


# ----------------------------------------------------------------------------------------------- Huffman
def huffman_lengths(probs, lmax):
    """Optimal length-limited prefix code lengths (package-merge). probs: list of positive floats."""
    n = len(probs)
    assert n >= 2 and (1 << lmax) >= n
    order = sorted(range(n), key=lambda i: probs[i])
    leaves = [(probs[i], (i,)) for i in order]
    cur = list(leaves)
    for _ in range(lmax - 1):
        pk = [(cur[k][0] + cur[k + 1][0], cur[k][1] + cur[k + 1][1]) for k in range(0, len(cur) - 1, 2)]
        cur = sorted(leaves + pk, key=lambda t: t[0])
    lens = [0] * n
    for _, syms in cur[:2 * n - 2]:
        for s in syms:
            lens[s] += 1
    return lens


@dataclass
class HuffCode:
    """Canonical prefix code. symbols[i] = q value of canonical index i; lengths nondecreasing."""
    lmax: int
    symbols: list
    lengths: list
    qbits: int = 6

    def __post_init__(self):
        L = self.lmax
        self.count = [0] * (L + 2)
        for l in self.lengths:
            self.count[l] += 1
        self.first_code, self.first_index, self.limit = [0] * (L + 2), [0] * (L + 2), [0] * (L + 2)
        code, idx = 0, 0
        for l in range(1, L + 1):
            self.first_code[l], self.first_index[l] = code, idx
            self.limit[l] = code + self.count[l]
            code = (code + self.count[l]) << 1
            idx += self.count[l]
        self.codes = []
        nxt = list(self.first_code)
        for l in self.lengths:
            self.codes.append((nxt[l], l))
            nxt[l] += 1
        self.enc = {s: c for s, c in zip(self.symbols, self.codes)}
        self.ibits = max(1, math.ceil(math.log2(len(self.symbols))))

    def mean_length(self, probs: dict):
        return sum(p * self.enc[s][1] for s, p in probs.items())


def build_code(probs: dict, lmax=12, qbits=6) -> HuffCode:
    syms = list(probs)
    lens = huffman_lengths([max(probs[s], 1e-12) for s in syms], lmax)
    order = sorted(range(len(syms)), key=lambda i: (lens[i], abs(syms[i]), syms[i]))
    return HuffCode(lmax, [syms[i] for i in order], [lens[i] for i in order], qbits)


def laplace_probs(qmax=31, scale=1.5, floor=1e-7):
    """Discretised Laplacian over q in [-qmax, qmax]; floor keeps every symbol codable."""
    p = {q: math.exp(-abs(q) / scale) + floor for q in range(-qmax, qmax + 1)}
    z = sum(p.values())
    return {q: v / z for q, v in p.items()}


def entropy(probs: dict):
    return -sum(p * math.log2(p) for p in probs.values() if p > 0)


def encode_words(code: HuffCode, qs, F, pad_words=3):
    """Huffman-encode the symbol sequence ``qs`` MSB first into F-bit words (vectorised).  Returns (words, nbits)."""
    qs = np.asarray(qs, dtype=np.int64).ravel()
    syms = sorted(code.enc)
    lo = syms[0]
    cv = np.zeros(syms[-1] - lo + 1, dtype=np.int64)
    lv = np.zeros(syms[-1] - lo + 1, dtype=np.int64)
    for s, (c, l) in code.enc.items():
        cv[s - lo], lv[s - lo] = c, l
    c, l = cv[qs - lo], lv[qs - lo]
    assert len(qs) == 0 or l.min() > 0, "symbol without a code"
    lmax = int(l.max()) if len(qs) else 1
    j = np.arange(lmax)[None, :]
    bits = ((c[:, None] >> np.maximum(l[:, None] - 1 - j, 0)) & 1)[j < l[:, None]].astype(np.uint8)
    bits = np.concatenate([bits, np.zeros((-len(bits)) % F + pad_words * F, dtype=np.uint8)])
    w = bits.reshape(-1, F).astype(np.int64) @ (1 << np.arange(F - 1, -1, -1, dtype=np.int64))
    return [int(v) for v in w], len(bits)


def _huffdec_module(code: HuffCode, F) -> str:
    L, qb, ib = code.lmax, code.qbits, code.ibits
    assert F >= L and F & (F - 1) == 0, "F must be a power of two >= lmax"
    pb = int(math.log2(F))
    lb = max(1, L.bit_length())
    o = ["module ot_huffdec (input clk, input load, input en, input [%d:0] in_word," % (F - 1),
         f"  output fetch, output reg signed [{qb - 1}:0] q);",
         f"  reg [{2 * F - 1}:0] bufr;", f"  reg [{pb - 1}:0] p;",
         f"  wire [{2 * F - 1}:0] shf = bufr << p;",
         f"  wire [{L - 1}:0] win = shf[{2 * F - 1}:{2 * F - L}];",
         f"  reg [{lb - 1}:0] len; reg [{ib - 1}:0] idx;",
         "  always @* begin"]
    first = True
    final = False
    for l in range(1, L + 1):
        if code.count[l] == 0:
            continue
        top = f"win[{L - 1}:{L - l}]"
        base = (code.first_index[l] - code.first_code[l]) % (1 << ib)
        body = f"begin len = {lb}'d{l}; idx = {top} + {ib}'d{base}; end"
        if code.limit[l] >= (1 << l):
            o.append(("    " if first else "    else ") + body)
            final = True
            break
        cond = f"({{1'b0, {top}}} < {l + 1}'d{code.limit[l]})"
        o.append(("    if " if first else "    else if ") + f"{cond} {body}")
        first = False
    if not final:
        base = (code.first_index[L] - code.first_code[L]) % (1 << ib)
        o.append(f"    else begin len = {lb}'d{L}; idx = win + {ib}'d{base}; end")
    o.append("  end")
    o.append(f"  reg [{qb - 1}:0] sym;")
    o.append("  always @* case (idx)")
    for i, s in enumerate(code.symbols):
        o.append(f"    {ib}'d{i}: sym = {qb}'d{s & ((1 << qb) - 1)};")
    o.append(f"    default: sym = {qb}'d0;")
    o.append("  endcase")
    o += [f"  wire [{pb}:0] pn = p + len;",
          f"  assign fetch = load | (en & pn[{pb}]);",
          "  always @(posedge clk) begin",
          f"    if (load) begin bufr <= {{bufr[{F - 1}:0], in_word}}; p <= {pb}'d0; end",
          "    else if (en) begin",
          "      q <= sym;",
          f"      if (pn[{pb}]) bufr <= {{bufr[{F - 1}:0], in_word}};",
          f"      p <= pn[{pb - 1}:0];",
          "    end",
          "  end",
          "endmodule"]
    return "\n".join(o) + "\n"


def gen_huffdec(code: HuffCode, F=16) -> Design:
    return Design("ot_huffdec", _huffdec_module(code, F),
                  [("load", 1), ("en", 1), ("in_word", F)], [("fetch", 1), ("q", code.qbits)], 1,
                  dict(kind="huffdec", lmax=code.lmax, F=F, nsym=len(code.symbols)))


class DecModel:
    """Cycle model of ot_huffdec (mirrors the RTL exactly, including invalid-code behaviour)."""

    def __init__(self, code: HuffCode, F):
        self.c, self.F, self.buf, self.p, self.q = code, F, 0, 0, 0

    def decode(self):
        c, F, L = self.c, self.F, self.c.lmax
        win = ((self.buf << self.p) & ((1 << 2 * F) - 1)) >> (2 * F - L)
        ib = c.ibits
        for l in range(1, L + 1):
            if c.count[l] == 0:
                continue
            top = win >> (L - l)
            if c.limit[l] >= (1 << l) or top < c.limit[l]:
                return l, (top + c.first_index[l] - c.first_code[l]) % (1 << ib)
        return L, (win + c.first_index[L] - c.first_code[L]) % (1 << ib)

    def fetch(self, load, en):
        if load:
            return 1
        return int(bool(en) and self.p + self.decode()[0] >= self.F)

    def step(self, load, en, word):
        F = self.F
        if load:
            self.buf = ((self.buf << F) | word) & ((1 << 2 * F) - 1)
            self.p = 0
        elif en:
            l, idx = self.decode()
            self.q = self.c.symbols[idx] if idx < len(self.c.symbols) else 0
            pn = self.p + l
            if pn >= F:
                self.buf = ((self.buf << F) | word) & ((1 << 2 * F) - 1)
            self.p = pn % F


def dec_stimulus(code: HuffCode, F, streams_q):
    """Stimulus for W lock-step decoders: 2 load cycles then one en cycle per symbol (+1 flush).
    Returns (stim list with in_words packed, decoder models' q trace per cycle)."""
    W = len(streams_q)
    words = [encode_words(code, qs, F)[0] for qs in streams_q]
    ptr = [0] * W
    models = [DecModel(code, F) for _ in range(W)]
    n = len(streams_q[0])
    stim, qtrace = [], []
    for cyc in range(2 + n + 1):
        load, en = int(cyc < 2), int(2 <= cyc < 2 + n)
        ws = [words[w][ptr[w]] if ptr[w] < len(words[w]) else 0 for w in range(W)]
        st = dict(load=load, en=en, in_words=pack(ws, F))
        for w in range(W):
            if models[w].fetch(load, en):
                ptr[w] += 1
            models[w].step(load, en, ws[w])
        stim.append(st)
        qtrace.append([m.q for m in models])
    return stim, qtrace


def gen_ecsq_lane(W, code: HuffCode, F=16, acc_w=28) -> Design:
    qb = code.qbits
    o = [_huffdec_module(code, F),
         "module ot_ecsq_lane (input clk, input load, input en, input mac_en, input acc_clr,",
         f"  input [{W * F - 1}:0] in_words, input [{W * 8 - 1}:0] x,",
         f"  output [{W - 1}:0] fetch, output reg signed [{acc_w - 1}:0] acc);"]
    for w in range(W):
        o.append(f"  wire signed [{qb - 1}:0] q_{w};")
        o.append(f"  ot_huffdec d{w} (.clk(clk), .load(load), .en(en), .in_word(in_words[{w * F + F - 1}:{w * F}]), "
                 f".fetch(fetch[{w}]), .q(q_{w}));")
    _mac_body(o, W, [f"q_{w}" for w in range(W)], qb, acc_w)
    o.append("endmodule")
    return Design("ot_ecsq_lane", "\n".join(o) + "\n",
                  [("load", 1), ("en", 1), ("mac_en", 1), ("acc_clr", 1), ("in_words", W * F), ("x", W * 8)],
                  [("fetch", W), ("acc", acc_w)], W,
                  dict(kind="ecsq", W=W, lmax=code.lmax, F=F, nsym=len(code.symbols), acc_w=acc_w))


def ecsq_stimulus(code, F, W, rows, K, probs, rng):
    """Rows of K weights split over W streams (stream w gets weights w, w+W, ...). The MAC consumes the
    decoder register one cycle after decode, so x/mac_en/acc_clr are aligned to cycle+1."""
    n = rows * K // W
    syms, ps = list(probs), np.array(list(probs.values()))
    Q = rng.choice(syms, size=(rows, K), p=ps / ps.sum())
    X = rng.integers(-128, 128, size=(rows, K))
    streams = [[int(Q[r, k]) for r in range(rows) for k in range(w, K, W)] for w in range(W)]
    stim, qtrace = dec_stimulus(code, F, streams)
    for st in stim:
        st.update(mac_en=0, acc_clr=0, x=0)
    for i in range(n):          # symbol i is decoded at cycle 2+i, visible to the MAC at cycle 3+i
        r, j = divmod(i, K // W)
        st = stim[3 + i]
        st.update(mac_en=1, acc_clr=int(j == 0), x=pack(X[r, j * W:(j + 1) * W], 8))
    return stim, qtrace, Q, X


def model_ecsq(W, acc_w, qtrace, stim):
    acc, out, qprev = 0, [], [0] * W
    for st, q in zip(stim, qtrace):
        if st["mac_en"]:
            xs = unpack(st["x"], 8, W)
            acc = wrap((0 if st["acc_clr"] else acc) + sum(a * b for a, b in zip(qprev, xs)), acc_w)
        out.append(dict(acc=acc & ((1 << acc_w) - 1)))
        qprev = q
    return out


# ----------------------------------------------------------------------------------------------- 2-D VQ
def make_codebook(b, cmax=31, seed=0, iters=25):
    """Deterministic 2^b-entry 2-D codebook: k-means on Gaussian pairs, scaled to integers in [-cmax, cmax]."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(20000, 2))
    K = 1 << b
    C = X[rng.choice(len(X), K, replace=False)]
    for _ in range(iters):
        a = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        for k in range(K):
            if np.any(a == k):
                C[k] = X[a == k].mean(0)
    C = np.rint(C / np.abs(C).max() * cmax).astype(int)
    return [(int(c0), int(c1)) for c0, c1 in C]


def _odd_part(c):
    c, s = abs(int(c)), 0
    if c == 0:
        return 0, 0
    while c % 2 == 0:
        c //= 2
        s += 1
    return c, s


def gen_vq_pre(b, P, cb, cmax=31) -> Design:
    K, DW = 1 << b, sbits(2 * cmax * 128)
    o = [f"module ot_vq_pre (input clk, input [{2 * P * 8 - 1}:0] x, output [{P * K * DW - 1}:0] d);"]
    for p in range(P):
        for j in range(2):
            i = 2 * p + j
            o.append(f"  wire signed [{DW - 1}:0] x{j}_{p} = $signed(x[{i * 8 + 7}:{i * 8}]);")
            for od in sorted({_odd_part(c[j])[0] for c in cb} - {0, 1}):
                o.append(f"  wire signed [{DW - 1}:0] m{j}_{p}_{od} = {csd_expr(f'x{j}_{p}', od)};")
        for k, c in enumerate(cb):
            terms = []
            for j in range(2):
                od, s = _odd_part(c[j])
                if od == 0:
                    continue
                v = f"x{j}_{p}" if od == 1 else f"m{j}_{p}_{od}"
                v = v if s == 0 else f"({v} <<< {s})"
                terms.append(("-" if c[j] < 0 else "+") + v)
            expr = " ".join(terms).lstrip("+") if terms else f"{DW}'sd0"
            o.append(f"  wire signed [{DW - 1}:0] d_{p}_{k} = {expr};")
            base = (p * K + k) * DW
            o.append(f"  assign d[{base + DW - 1}:{base}] = d_{p}_{k};")
    o.append("endmodule")
    return Design("ot_vq_pre", "\n".join(o) + "\n", [("x", 2 * P * 8)], [("d", P * K * DW)], 2 * P,
                  dict(kind="vq_pre", b=b, P=P, DW=DW))


def _vq_lane_module(b, P, acc_w, cmax=31) -> str:
    K, DW = 1 << b, sbits(2 * cmax * 128)
    o = ["module ot_vq_lane (input clk, input mac_en, input acc_clr,",
         f"  input [{P * K * DW - 1}:0] d, input [{P * b - 1}:0] code,",
         f"  output reg signed [{acc_w - 1}:0] acc);"]
    for p in range(P):
        o.append(f"  wire [{b - 1}:0] c_{p} = code[{p * b + b - 1}:{p * b}];")
        o.append(f"  wire signed [{DW - 1}:0] sel_{p} = d[{p * K * DW} + c_{p} * {DW} +: {DW}];")
    sw = sbits(P * 2 * cmax * 128)
    o.append(f"  wire signed [{sw - 1}:0] psum = {' + '.join(f'sel_{p}' for p in range(P))};")
    o.append(f"  always @(posedge clk) if (mac_en) acc <= (acc_clr ? {acc_w}'sd0 : acc) + psum;")
    o.append("endmodule")
    return "\n".join(o) + "\n"


def gen_vq_lane(b, P, acc_w=28, cmax=31) -> Design:
    K, DW = 1 << b, sbits(2 * cmax * 128)
    return Design("ot_vq_lane", _vq_lane_module(b, P, acc_w, cmax),
                  [("mac_en", 1), ("acc_clr", 1), ("d", P * K * DW), ("code", P * b)], [("acc", acc_w)], 2 * P,
                  dict(kind="vq", b=b, P=P, W=2 * P, acc_w=acc_w, DW=DW))


def gen_vq_top(b, P, cb, acc_w=28, cmax=31) -> Design:
    """Precompute + one lane, for simulation."""
    K, DW = 1 << b, sbits(2 * cmax * 128)
    pre = gen_vq_pre(b, P, cb, cmax).verilog
    o = [pre, _vq_lane_module(b, P, acc_w, cmax),
         "module ot_vq_top (input clk, input mac_en, input acc_clr,",
         f"  input [{2 * P * 8 - 1}:0] x, input [{P * b - 1}:0] code, output signed [{acc_w - 1}:0] acc);",
         f"  wire [{P * K * DW - 1}:0] d;",
         "  ot_vq_pre u_pre (.clk(clk), .x(x), .d(d));",
         "  ot_vq_lane u_lane (.clk(clk), .mac_en(mac_en), .acc_clr(acc_clr), .d(d), .code(code), .acc(acc));",
         "endmodule"]
    return Design("ot_vq_top", "\n".join(o) + "\n",
                  [("mac_en", 1), ("acc_clr", 1), ("x", 2 * P * 8), ("code", P * b)], [("acc", acc_w)], 2 * P,
                  dict(kind="vq_top", b=b, P=P))


def model_vq(b, P, cb, acc_w, stim):
    acc, out = 0, []
    for st in stim:
        if st["mac_en"]:
            xs, cs = unpack(st["x"], 8, 2 * P), unpack(st["code"], b, P, signed=False)
            s = sum(cb[cs[p]][0] * xs[2 * p] + cb[cs[p]][1] * xs[2 * p + 1] for p in range(P))
            acc = wrap((0 if st["acc_clr"] else acc) + s, acc_w)
        out.append(dict(acc=acc & ((1 << acc_w) - 1)))
    return out


# ----------------------------------------------------------------------------------------------- sim
def _mangle(name):
    return "p_" + name.replace("_", "__")


def _harness(top, ins, outs):
    cls = _mangle(top)
    setters = "\n".join(f"    setv(t.{_mangle(n)}, tok[{i}]);" for i, (n, _) in enumerate(ins))
    getters = "\n".join(f'    fout << getv(t.{_mangle(n)}) << "{" " if i + 1 < len(outs) else ""}";'
                        for i, (n, _) in enumerate(outs))
    return f'''#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include "design.h"
using namespace std;
using namespace cxxrtl;
static int hv(char c) {{ return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }}
template<size_t N> void setv(value<N> &v, const string &h) {{
  for (size_t i = 0; i < value<N>::chunks; i++) v.data[i] = 0;
  size_t bit = 0;
  for (int i = (int)h.size() - 1; i >= 0; --i, bit += 4) {{
    int d = hv(h[i]);
    for (int k = 0; k < 4; k++) if (((d >> k) & 1) && bit + k < N) v.data[(bit + k) / 32] |= 1u << ((bit + k) % 32);
  }}
}}
template<size_t N> void setv(wire<N> &w, const string &h) {{ setv(w.next, h); }}
template<size_t N> string getv(const value<N> &v) {{
  string s;
  for (size_t b = 0; b < N; b += 4) {{
    int d = 0;
    for (size_t k = 0; k < 4 && b + k < N; k++) d |= ((v.data[(b + k) / 32] >> ((b + k) % 32)) & 1) << k;
    s.push_back("0123456789abcdef"[d]);
  }}
  reverse(s.begin(), s.end());
  return s;
}}
template<size_t N> string getv(const wire<N> &w) {{ return getv(w.curr); }}
int main(int argc, char **argv) {{
  ifstream fin(argv[1]); ofstream fout(argv[2]);
  cxxrtl_design::{cls} t;
  string line;
  while (getline(fin, line)) {{
    istringstream ss(line); vector<string> tok; string x;
    while (ss >> x) tok.push_back(x);
{setters}
    t.p_clk.set<bool>(false); t.step(); t.p_clk.set<bool>(true); t.step(); t.step();  // settle outputs
{getters}
    fout << "\\n";
  }}
  return 0;
}}
'''


def simulate(d: Design, stim, workdir=None, opt="-O1"):
    """Run CXXRTL simulation: one clock per stimulus dict; returns per-cycle dict of output ints (unsigned)."""
    from ..sim import cxxrtl_include
    wd = Path(workdir or tempfile.mkdtemp(prefix="ot_lane_"))
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "design.v").write_text(d.verilog)
    run_yosys(f"read_verilog design.v; hierarchy -top {d.top}; proc; flatten; opt_clean; "
              "write_cxxrtl -header design.cc", cwd=wd)
    (wd / "harness.cc").write_text(_harness(d.top, d.ins, d.outs))
    inc = cxxrtl_include()
    subprocess.run(["g++", opt, "-std=c++17", "-w", f"-I{inc}", f"-I{inc}/backends/cxxrtl/runtime", "-I.",
                    "harness.cc", "design.cc", "-o", "sim.bin"], cwd=wd, check=True)
    with open(wd / "stim.txt", "w") as f:
        for st in stim:
            f.write(" ".join(format(int(st[n]) & ((1 << w) - 1), "x") for n, w in d.ins) + "\n")
    subprocess.run(["./sim.bin", "stim.txt", "out.txt"], cwd=wd, check=True)
    res = []
    for line in (wd / "out.txt").read_text().splitlines():
        vals = line.split()
        res.append({n: int(v, 16) for (n, _), v in zip(d.outs, vals)})
    return res


# ----------------------------------------------------------------------------------------------- synth
def cell_transistors(cell: str) -> int:
    """synth.TRANSISTORS plus flip-flop variants it lacks (enable/sync-reset combos: DFF 24 + 6 enable + 4 reset)."""
    if cell in TRANSISTORS:
        return TRANSISTORS[cell]
    if cell.startswith(("$_SDFFE_", "$_SDFFCE_")):
        return 34
    if cell.startswith("$_DFFE_"):
        return 30
    if cell.startswith("$_SDFF_"):
        return 28
    if cell.startswith("$_DFF_"):
        return 24
    raise KeyError(f"no transistor count for cell {cell}")


def synth_design(d: Design, workdir=None, booth=False, timeout=900) -> dict:
    # yowasp's ABC fails silently in directories under /tmp, so work inside the repo's build/ by default
    if workdir is None:
        root = Path(__file__).resolve().parents[2] / "build" / "arch"
        root.mkdir(parents=True, exist_ok=True)
        workdir = tempfile.mkdtemp(prefix=f"{d.top}_", dir=root)
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    (wd / "design.v").write_text(d.verilog)
    stats = (wd / "stat.json").resolve()
    run_yosys(f"read_verilog design.v; synth -flatten {'-booth ' if booth else ''}-top {d.top}; "
              "abc -g AND,NAND,OR,NOR,XOR,XNOR,ANDNOT,ORNOT,MUX; opt_clean; "
              f"tee -q -o {stats} stat -json", cwd=wd, timeout=timeout)
    cells = json.loads(stats.read_text())["design"]["num_cells_by_type"]
    cells = {k: v for k, v in cells.items() if k.startswith("$_")}
    tr = sum(n * cell_transistors(k) for k, n in cells.items())
    ff = sum(n * cell_transistors(k) for k, n in cells.items() if "DFF" in k)
    return dict(top=d.top, info=d.info, cells=cells, gates=sum(cells.values()), transistors=tr,
                ff_transistors=ff, weights_per_clock=d.weights_per_clock,
                tr_per_wpc=tr / d.weights_per_clock if d.weights_per_clock else None, booth=booth)


def synth_many(designs, jobs=8, booth=False):
    with ThreadPoolExecutor(jobs) as ex:
        return list(ex.map(lambda d: synth_design(d, booth=booth), designs))
