"""Bit-exact integer model of the OpenTalas transformer core ("ot_core") for one decode step.

The core executes a microcode program (list of ops, see ``program.py``).  This module defines the exact integer
semantics of every op (pure functions on numpy int64) and ``GoldenCore``, an interpreter that runs a program on the same
memories the RTL has.  Every op below is mirrored 1:1 in ``rtl.py``.

Fixed-point spec (see also research/transformer/REPORT.md).  ``Layout`` (program.py) derives every size from the model
config; defaults below are for stories260K (dim 64, head_dim 8, rot 64).
==========================================================================================================
 name            width / format                              notes
 --------------  ------------------------------------------  ----------------------------------------------------
 RES             int(res_bits=16), real = RES / 2^RES_FRAC   residual stream (dim words); RES_FRAC calibrated (<= 10)
 embedding       int8 per row + uint16 row multiplier M_r    RES = sat(res_bits)((q*M_r + 2^(SH-1)) >> SH)
 NORM acc        sum x^2 (>= 2(res_bits-1)+clog2(dim)+2 b)   m = (ss>>nsh) + eps, nsh = round(log2 dim); eps = max(1,
                                                             round(1e-5*2^(2 RES_FRAC)*dim/2^nsh)); for non power-of-2
                                                             dim the output is scaled by sqrt(2^nsh/dim) (folded into
                                                             the next matvec constant by the compiler)
 rsqrt           LUT192 (Q16) + 1 Newton step                r1 = r0 (3 - m' r0^2)/2 in Q16, m' = mantissa in [1,4)
 NORM out        int, Q7 (unit RMS = 128), saturate to T     y = (x r1 + 2^(s-1)) >> s, s = 9 + e2/2; gains folded
 T (scratch)     int(t_bits=20) saturating                   vector scratch RAM, Layout.t_depth words
 FWHT            unnormalised +-1 butterflies, saturating    random signs first (1 bit/channel ROM), ``rot``-point blocks
                                                             (rot = 64 default); lanes >= nvalid are zeroed first
 QUANT           XQ = sat127((T + 2^(sh-1)) >> sh)           sh calibrated per site (static), or per token (dyn):
                                                             sh = max(sh_field, bitlen(max|T|) - 7); XSH := sh
 matvec          q (int6, Huffman) x XQ int8 -> acc          L lanes, one row at a time; acc width clog2(31*127*Kmax)+2
 requant         y = sat_ob((acc*m4*Mt + 2^(S-1)) >> S)      S = SH - she - XSH; (m4,she) E4M3 row step; Mt u16
 q / k           int20 (matvec, scale s16) -> ROPE -> int8   ROPE: Q14 cos/sin, out = sat127((a c - b s + rnd) >> (14+sh))
 v               int8 straight from the matvec into VC       static per-layer per-kv-head scale
 KV cache        int8 (KC, VC), static per layer/head scale  address ((l*ctx + pos)*kv_dim + kvh*head_dim + j)
 scores          s = q.k int (<= 2^(14+clog2(head_dim)));  z = sat20((s Ma + 2^(Sa-1)) >> Sa)   log2 units, Q8
 softmax         d = zmax - z;  p = EXP2[d & 255] >> min(d>>8, 31)          EXP2 Q15 (256 entries)
 reciprocal      S = sum p;  normalise to [1,2) Q16;  q0 = RECIP128[..];  q1 = q0 (2 - m q0)   (one Newton step)
 probabilities   p8 = min(P, (p*P*q1 + 2^(15+e)) >> (16+e)), P = 2^pbits-1   unsigned pbits (default 8), sums to ~P
 p.V             acc = sum p8 v (int32);  O = sat20((acc + 2^(shO-1)) >> shO)   per-head scale folded into wo columns
 SiLU            h1 int16 at 64 LSB/unit; LUT1024 on [-8,8) (Q8 out), x>=8: 4 h1, x<-8: 0
 gate            g = sat20((silu_q8 * h3 + 2^(shg-1)) >> shg)        h3 int16 (calibrated scale); zero padded to a multiple of rot
                 dyn: shg = max(shg_field, bitlen(max|silu_q8*h3|) - gt) per token.  ESH := shg; the next QUANT
                 sets XSH = its shift + ESH and clears ESH
 residual add    RES = sat(res_bits)(RES + T)
 logits          int24 = requant of the head matvec (4096 LSB per unit); argmax strict '>' (first max wins)
"""
from __future__ import annotations

import numpy as np

from ..arch.lanes import e4m3_int
from . import luts

T_BITS = 20
RES_BITS = 16
T_LIM = (1 << (T_BITS - 1)) - 1
RES_LIM = (1 << (RES_BITS - 1)) - 1
ZMAX = T_LIM
PB = 8
P8MAX = (1 << PB) - 1


def sat(x, lim):
    return np.clip(x, -lim, lim)


def rshr(x, s):
    """Arithmetic right shift with round-half-up: (x + 2^(s-1)) >> s  (s >= 1)."""
    return (x + (1 << (s - 1))) >> s


def e4m3_fields(byte):
    byte = np.asarray(byte)
    e, m = (byte >> 3) & 15, byte & 7
    return np.where(e > 0, 8, 0) + m, np.maximum(e, 1) - 1


# ---------------------------------------------------------------------------------------------------- ops
def op_embed(emb_q_row, M, sh, res_lim=RES_LIM):
    return sat(rshr(emb_q_row.astype(np.int64) * int(M), sh), res_lim)


def rsqrt_parts(m, rsqrt_lut):
    """m int >= 1 -> (r1, e2): rsqrt(m) ~ r1 / 2^16 / 2^(e2/2)."""
    e = int(m).bit_length() - 1
    e2 = e & ~1
    mt = (m >> (e2 - 16)) if e2 >= 16 else (m << (16 - e2))
    t = mt >> 10
    r0 = int(rsqrt_lut[t - luts.RSQRT_IDX_LO])
    r0sq = (r0 * r0) >> 16
    u = (mt * r0sq) >> 16
    r1 = (r0 * (3 * 65536 - u)) >> 17
    return r1, e2


def op_norm(x, eps, rsqrt_lut, nsh=6, t_lim=T_LIM):
    x = x.astype(np.int64)
    ss = int((x * x).sum())
    m = (ss >> nsh) + eps
    r1, e2 = rsqrt_parts(m, rsqrt_lut)
    s = 9 + e2 // 2
    return sat(rshr(x * r1, s), t_lim)


def op_fwht(v, signs_neg, nblk, nvalid=None, rot=64, t_lim=T_LIM):
    """Random sign flip (entries >= nvalid are zeroed) then unnormalised ``rot``-point Walsh-Hadamard per block,
    saturating after every stage."""
    v = np.where(signs_neg, -v, v).astype(np.int64)
    if nvalid is not None:
        v[nvalid:] = 0
    v = sat(v, t_lim)
    ns = rot.bit_length() - 1
    for b in range(nblk):
        blk = v[b * rot:(b + 1) * rot].copy()
        for s in range(ns):
            r = blk.reshape(-1, 2, 1 << s)
            a, c = r[:, 0, :].copy(), r[:, 1, :].copy()
            r[:, 0, :], r[:, 1, :] = sat(a + c, t_lim), sat(a - c, t_lim)
            blk = r.reshape(-1)
        v[b * rot:(b + 1) * rot] = blk
    return v


def op_quant(v, sh):
    v = v.astype(np.int64)
    return sat(rshr(v, sh) if sh > 0 else v, 127)


def quant_shift(v, sh_min, dyn):
    """Shift of a QUANT op: the static ``sh`` field, or (dyn) the per-token shift max(sh, bitlen(max|v|) - 7), so the
    largest element maps to [64, 127] (it may round up to 128 and saturate to 127)."""
    if not dyn:
        return int(sh_min)
    mx = int(np.abs(v).max()) if len(v) else 0
    return max(int(sh_min), mx.bit_length() - 7)


def op_mv_rows(C, x, step_bytes, Mt, SH, ob, xsh=0):
    """C [rows, K] int codes (or an exact float copy of them), x int8 [K]; per-row requant with right shift
    SH - she - xsh (xsh: shift of the QUANT that produced x)."""
    if C.dtype.kind == "f":
        acc = np.rint(C @ x.astype(C.dtype)).astype(np.int64)
    else:
        acc = C.astype(np.int64) @ x.astype(np.int64)
    m4, she = e4m3_fields(step_bytes)
    prod = acc * m4 * int(Mt)
    S = SH - she - xsh
    assert np.all(S >= 1), "requant shift < 1"
    y = (prod + (np.int64(1) << (S - 1))) >> S
    lim = (1 << (ob - 1)) - 1
    return sat(y, lim), acc


def op_rope(v, cos, sin, sh):
    """v [2n] interleaved pairs; cos/sin [n] Q14 -> int8 values."""
    a, b = v[0::2].astype(np.int64), v[1::2].astype(np.int64)
    out = np.empty_like(v, dtype=np.int64)
    r = 14 + sh
    out[0::2] = sat(rshr(a * cos - b * sin, r), 127)
    out[1::2] = sat(rshr(a * sin + b * cos, r), 127)
    return out


def op_attn(q, K, V, Ma, Sa, shO, lut, t_lim=T_LIM, pmax=P8MAX):
    """q [hd], K/V [n, hd] int8 -> O [hd] (int20)."""
    s = K.astype(np.int64) @ q.astype(np.int64)
    z = sat((s * int(Ma) + (1 << (Sa - 1))) >> Sa, t_lim)
    d = z.max() - z
    p = lut["exp2"][d & 255] >> np.minimum(d >> 8, 31)
    S = int(p.sum())
    e = S.bit_length() - 1
    mt = (S >> (e - 16)) if e >= 16 else (S << (16 - e))
    q0 = int(lut["recip"][(mt >> 9) & 127])
    u = (mt * q0) >> 16
    q1 = (q0 * (2 * 65536 - u)) >> 16
    p8 = np.minimum(pmax, (p * pmax * q1 + (1 << (15 + e))) >> (16 + e))
    acc = p8 @ V.astype(np.int64)
    return sat(rshr(acc, shO) if shO else acc, t_lim), p8


def op_silu_gate(h1, h3, shg, silu_lut, t_lim=T_LIM, dyn=0, gt=12):
    """-> (gate, shift).  Static: shift = shg.  Dynamic: shift = max(shg, bitlen(max |silu * h3|) - gt)."""
    h1 = h1.astype(np.int64)
    idx = np.clip(h1 + luts.SILU_RANGE, 0, 2 * luts.SILU_RANGE - 1)
    sa = np.where(h1 >= luts.SILU_RANGE, h1 << 2, np.where(h1 < -luts.SILU_RANGE, 0, silu_lut[idx]))
    prod = sa * h3.astype(np.int64)
    sh = int(shg)
    if dyn:
        mx = int(np.abs(prod).max()) if len(prod) else 0
        sh = max(sh, mx.bit_length() - int(gt))
    return sat(rshr(prod, sh) if sh > 0 else prod, t_lim), sh


# ---------------------------------------------------------------------------------------------------- core
class GoldenCore:
    """Interpreter of a ``program.Program`` on the memories of ot_core."""

    def __init__(self, prog, qm, instrument=None):
        self.prog, self.qm = prog, qm
        self.lay = prog.lay
        self.ctx = prog.params["ctx"]
        cfg = prog.cfg
        self.lut = dict(exp2=luts.exp2_table(), recip=luts.recip_table(), rsqrt=luts.rsqrt_table(),
                        silu=luts.silu_table())
        self.cos, self.sin = luts.cossin_tables(self.ctx, cfg.head_dim, cfg.rope_theta)
        self.signs = prog.sign_bits()                       # bool [sum of padded site widths]
        self.instrument = instrument                        # dict idx -> list collecting max|.| before QUANT
        self._cf = {}                                       # tensor name -> exact float copy of the codes
        self.reset_cache()

    def _codes(self, name):
        t = self.qm.tensors[name]
        if name not in self._cf:
            fdt = np.float32 if 31 * 127 * t.K < (1 << 24) else np.float64        # exact integer accumulation
            self._cf[name] = t.codes.astype(fdt)
        return self._cf[name]

    def reset_cache(self):
        lay = self.lay
        self.KC = np.zeros(lay.kv_depth, dtype=np.int64)
        self.VC = np.zeros(lay.kv_depth, dtype=np.int64)
        # RES / T / XQ keep their contents between decode steps, exactly like the RAMs (no clearing in hardware)
        self.RES = np.zeros(lay.dim, dtype=np.int64)
        self.T = np.zeros(lay.t_depth, dtype=np.int64)
        self.XQ = np.zeros(lay.kmax, dtype=np.int64)
        self.XSH = 0                                        # shift of the last QUANT (register)
        self.ESH = 0                                        # pending exponent of the T vector (SILU shift)

    def step(self, token, pos, snap=None):
        """Run the program for (token, pos). ``snap``: set of instruction indices after which to record the memory
        state -> returned in ``out['snaps'][idx] = dict(RES=, T=, XQ=)``."""
        P, lay = self.prog, self.lay
        RES, T, XQ = self.RES, self.T, self.XQ
        hd, kvd, tl, rl = lay.hd, lay.kv_dim, lay.t_lim, lay.res_lim
        best, bidx, logits = None, 0, None
        snaps = {}
        for idx, ins in enumerate(P.instrs):
            op = ins["op"]
            if op == "RESET":
                best, bidx = -(1 << 62), 0
            elif op == "EMBED":
                M = P.emb_m[token]
                RES[:] = op_embed(self.qm.emb_q[token], M, ins["SH"], rl)
            elif op == "NORM":
                T[ins["dst"]:ins["dst"] + lay.dim] = op_norm(RES, ins["eps"], self.lut["rsqrt"], lay.nsh, tl)
            elif op == "FWHT":
                n = lay.rot * ins["nblk"]
                b = ins["base"]
                sb = ins["sbase"]
                T[b:b + n] = op_fwht(T[b:b + n], self.signs[sb:sb + n], ins["nblk"], ins["nvalid"], lay.rot, tl)
            elif op == "QUANT":
                n, b = ins["n"], ins["src"]
                if self.instrument is not None:
                    self.instrument.setdefault(idx, []).append(int(np.abs(T[b:b + n]).max()))
                qs = quant_shift(T[b:b + n], ins["sh"], ins.get("dyn", 0))
                XQ[:n] = op_quant(T[b:b + n], qs)
                self.XSH, self.ESH = qs + self.ESH, 0
                assert self.XSH < 64, "XSH register is 6 bits"
            elif op == "MV":
                t = self.qm.tensors[ins["_tensor"]]
                r0, R, K = ins["_r0"], ins["rows"], ins["K"]
                y, acc = op_mv_rows(self._codes(ins["_tensor"])[r0:r0 + R, :K], XQ[:K], t.step_bytes[r0:r0 + R],
                                    ins["Mt"], ins["SH"], ins["ob"], self.XSH)
                if self.instrument is not None:
                    self.instrument.setdefault(idx, []).append(int(np.abs(y).max()))
                if ins["dsel"] == P.DSEL_T:
                    T[ins["dbase"]:ins["dbase"] + R] = y
                elif ins["dsel"] == P.DSEL_VC:
                    a = ins["dbase"] + pos * kvd
                    self.VC[a:a + R] = y
                else:
                    logits = y
                    j = int(np.argmax(y))
                    if y[j] > best:
                        best, bidx = int(y[j]), j
            elif op == "ROPE":
                n = 2 * ins["npairs"]
                v = T[ins["src"]:ins["src"] + n]
                fi = np.arange(ins["npairs"]) % (hd // 2)
                out = op_rope(v, self.cos[pos][fi], self.sin[pos][fi], ins["sh"])
                if ins["dsel"] == 0:
                    T[ins["dbase"]:ins["dbase"] + n] = out
                else:
                    a = ins["dbase"] + pos * kvd
                    self.KC[a:a + n] = out
            elif op == "ATTN":
                n = pos + 1
                rows = ins["kbase"] + np.arange(n)[:, None] * kvd + np.arange(hd)[None, :]
                O, p8 = op_attn(T[ins["qaddr"]:ins["qaddr"] + hd], self.KC[rows], self.VC[rows], ins["Ma"], ins["Sa"],
                                ins["shO"], self.lut, tl, getattr(lay, "pmax", P8MAX))
                T[ins["saddr"]:ins["saddr"] + n] = p8
                T[ins["oaddr"]:ins["oaddr"] + hd] = O
            elif op == "SILU":
                nv, nt = ins["nvalid"], ins["ntotal"]
                g, self.ESH = op_silu_gate(T[ins["h1"]:ins["h1"] + nv], T[ins["h3"]:ins["h3"] + nv], ins["shg"],
                                           self.lut["silu"], tl, ins.get("dyn", 0), ins.get("gt", 12))
                T[ins["dst"]:ins["dst"] + nt] = 0
                T[ins["dst"]:ins["dst"] + nv] = g
            elif op == "ADD":
                RES[:] = sat(RES + T[ins["src"]:ins["src"] + lay.dim], rl)
            elif op == "HALT":
                pass
            else:
                raise ValueError(op)
            if snap is not None and idx in snap:
                snaps[idx] = dict(RES=RES.copy(), T=T.copy(), XQ=XQ.copy())
        return dict(token=bidx, logits=logits, snaps=snaps)
