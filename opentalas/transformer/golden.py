"""Bit-exact integer model of the OpenTalas transformer core ("ot_core") for one decode step.

The core executes a microcode program (list of ops, see ``program.py``).  This module defines the exact integer
semantics of every op (pure functions on numpy int64) and ``GoldenCore``, an interpreter that runs a program on the same
memories the RTL has.  Every op below is mirrored 1:1 in ``rtl.py``.

Fixed-point spec (see also research/transformer/REPORT.md)
==========================================================================================================
 name            width / format                              notes
 --------------  ------------------------------------------  ----------------------------------------------------
 RES             int16, real = RES / 2^RES_FRAC              residual stream; RES_FRAC calibrated (10 for stories260K)
 embedding       int8 per row + uint16 row multiplier M_r    RES = sat16((q*M_r + 2^(SH-1)) >> SH)
 NORM acc        sum x^2: int40; m = (ss>>6) + eps           eps = max(1, round(1e-5*2^(2 RES_FRAC)))
 rsqrt           LUT192 (Q16) + 1 Newton step                r1 = r0 (3 - m' r0^2)/2 in Q16, m' = mantissa in [1,4)
 NORM out        int, Q7 (unit RMS = 128), saturate to T     y = (x r1 + 2^(s-1)) >> s, s = 9 + e2/2; gains folded
 T (scratch)     int20 saturating (+-(2^19-1))               vector scratch RAM, 1024 words
 FWHT            unnormalised +-1 butterflies, saturating    random signs first (1 bit/channel ROM), 64-point blocks
 QUANT           XQ = sat127((T + 2^(sh-1)) >> sh)           sh calibrated per site; XQ = int8 matvec input
 matvec          q (int6, Huffman) x XQ int8 -> acc int28    L lanes, one row at a time
 requant         y = sat_ob((acc*m4*Mt + 2^(S-1)) >> S)      S = SH - she; (m4,she) from the E4M3 row step; Mt u16
 q / k           int20 (matvec, scale s16) -> ROPE -> int8   ROPE: Q14 cos/sin, out = sat127((a c - b s + rnd) >> (14+sh))
 v               int8 straight from the matvec into VC       static per-layer per-kv-head scale
 KV cache        int8 (KC, VC), static per layer/head scale  address ((l*ctx + pos)*32 + kvh*8 + j)
 scores          s = q.k int (<= 2^17);  z = sat20((s Ma + 2^(Sa-1)) >> Sa)   log2 units, Q8
 softmax         d = zmax - z;  p = EXP2[d & 255] >> min(d>>8, 31)          EXP2 Q15 (256 entries)
 reciprocal      S = sum p;  normalise to [1,2) Q16;  q0 = RECIP128[..];  q1 = q0 (2 - m q0)   (one Newton step)
 probabilities   p8 = min(255, (p*255*q1 + 2^(15+e)) >> (16+e))             uint8, sums to ~255
 p.V             acc = sum p8 v (int32);  O = sat20((acc + 2^(shO-1)) >> shO)   per-head scale folded into wo columns
 SiLU            h1 int16 at 64 LSB/unit; LUT1024 on [-8,8) (Q8 out), x>=8: 4 h1, x<-8: 0
 gate            g = sat20((silu_q8 * h3 + 2^(shg-1)) >> shg)        h3 int16 (calibrated scale); padded 172 -> 192 with 0
 residual add    RES = sat16(RES + T)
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
def op_embed(emb_q_row, M, sh):
    return sat(rshr(emb_q_row.astype(np.int64) * int(M), sh), RES_LIM)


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


def op_norm(x, eps, rsqrt_lut):
    x = x.astype(np.int64)
    ss = int((x * x).sum())
    m = (ss >> 6) + eps
    r1, e2 = rsqrt_parts(m, rsqrt_lut)
    s = 9 + e2 // 2
    return sat(rshr(x * r1, s), T_LIM)


def op_fwht(v, signs_neg, nblk):
    """Random sign flip then unnormalised 64-point Walsh-Hadamard per block, saturating after every stage."""
    v = np.where(signs_neg, -v, v).astype(np.int64)
    v = sat(v, T_LIM)
    for b in range(nblk):
        blk = v[b * 64:(b + 1) * 64].copy()
        for s in range(6):
            r = blk.reshape(-1, 2, 1 << s)
            a, c = r[:, 0, :].copy(), r[:, 1, :].copy()
            r[:, 0, :], r[:, 1, :] = sat(a + c, T_LIM), sat(a - c, T_LIM)
            blk = r.reshape(-1)
        v[b * 64:(b + 1) * 64] = blk
    return v


def op_quant(v, sh):
    return sat(rshr(v.astype(np.int64), sh), 127)


def op_mv_rows(C, x, step_bytes, Mt, SH, ob):
    """C [rows, K] int codes, x int8 [K]; per-row requant."""
    acc = C.astype(np.int64) @ x.astype(np.int64)
    m4, she = e4m3_fields(step_bytes)
    prod = acc * m4 * int(Mt)
    S = SH - she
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


def op_attn(q, K, V, Ma, Sa, shO, lut):
    """q [8], K/V [n, 8] int8 -> O [8] (int20)."""
    s = K.astype(np.int64) @ q.astype(np.int64)
    z = sat((s * int(Ma) + (1 << (Sa - 1))) >> Sa, ZMAX)
    d = z.max() - z
    p = lut["exp2"][d & 255] >> np.minimum(d >> 8, 31)
    S = int(p.sum())
    e = S.bit_length() - 1
    mt = (S >> (e - 16)) if e >= 16 else (S << (16 - e))
    q0 = int(lut["recip"][(mt >> 9) & 127])
    u = (mt * q0) >> 16
    q1 = (q0 * (2 * 65536 - u)) >> 16
    p8 = np.minimum(P8MAX, (p * P8MAX * q1 + (1 << (15 + e))) >> (16 + e))
    acc = p8 @ V.astype(np.int64)
    return sat(rshr(acc, shO) if shO else acc, T_LIM), p8


def op_silu_gate(h1, h3, shg, silu_lut):
    h1 = h1.astype(np.int64)
    idx = np.clip(h1 + luts.SILU_RANGE, 0, 2 * luts.SILU_RANGE - 1)
    sa = np.where(h1 >= luts.SILU_RANGE, h1 << 2, np.where(h1 < -luts.SILU_RANGE, 0, silu_lut[idx]))
    return sat(rshr(sa * h3.astype(np.int64), shg), T_LIM)


# ---------------------------------------------------------------------------------------------------- core
class GoldenCore:
    """Interpreter of a ``program.Program`` on the memories of ot_core."""

    def __init__(self, prog, qm, instrument=None):
        self.prog, self.qm = prog, qm
        self.ctx = prog.params["ctx"]
        cfg = prog.cfg
        self.lut = dict(exp2=luts.exp2_table(), recip=luts.recip_table(), rsqrt=luts.rsqrt_table(),
                        silu=luts.silu_table())
        self.cos, self.sin = luts.cossin_tables(self.ctx, cfg.head_dim)
        self.signs = prog.sign_bits()                       # bool [n_sites*192]
        self.instrument = instrument                        # dict idx -> list collecting max|.| before QUANT
        self.reset_cache()

    def reset_cache(self):
        n = self.prog.cfg.n_layers * self.ctx * 32
        self.KC = np.zeros(n, dtype=np.int64)
        self.VC = np.zeros(n, dtype=np.int64)
        # RES / T / XQ keep their contents between decode steps, exactly like the RAMs (no clearing in hardware)
        self.RES = np.zeros(64, dtype=np.int64)
        self.T = np.zeros(1024, dtype=np.int64)
        self.XQ = np.zeros(192, dtype=np.int64)

    def step(self, token, pos, snap=None):
        """Run the program for (token, pos). ``snap``: set of instruction indices after which to record the memory
        state -> returned in ``out['snaps'][idx] = dict(RES=, T=, XQ=)``."""
        P = self.prog
        RES, T, XQ = self.RES, self.T, self.XQ
        best, bidx, logits = None, 0, None
        snaps = {}
        for idx, ins in enumerate(P.instrs):
            op = ins["op"]
            if op == "RESET":
                best, bidx = -(1 << 62), 0
            elif op == "EMBED":
                M = P.emb_m[token]
                RES[:] = op_embed(self.qm.emb_q[token], M, ins["SH"])
            elif op == "NORM":
                T[ins["dst"]:ins["dst"] + 64] = op_norm(RES, ins["eps"], self.lut["rsqrt"])
            elif op == "FWHT":
                n = 64 * ins["nblk"]
                b = ins["base"]
                sb = ins["sbase"]
                T[b:b + n] = op_fwht(T[b:b + n], self.signs[sb:sb + n], ins["nblk"])
            elif op == "QUANT":
                n, b = ins["n"], ins["src"]
                if self.instrument is not None:
                    self.instrument.setdefault(idx, []).append(int(np.abs(T[b:b + n]).max()))
                XQ[:n] = op_quant(T[b:b + n], ins["sh"])
            elif op == "MV":
                t = self.qm.tensors[ins["_tensor"]]
                r0, R, K = ins["_r0"], ins["rows"], ins["K"]
                y, acc = op_mv_rows(t.codes[r0:r0 + R, :K], XQ[:K], t.step_bytes[r0:r0 + R], ins["Mt"], ins["SH"],
                                    ins["ob"])
                if self.instrument is not None:
                    self.instrument.setdefault(idx, []).append(int(np.abs(y).max()))
                if ins["dsel"] == P.DSEL_T:
                    T[ins["dbase"]:ins["dbase"] + R] = y
                elif ins["dsel"] == P.DSEL_VC:
                    a = ins["dbase"] + pos * 32
                    self.VC[a:a + R] = y
                else:
                    logits = y
                    j = int(np.argmax(y))
                    if y[j] > best:
                        best, bidx = int(y[j]), j
            elif op == "ROPE":
                n = 2 * ins["npairs"]
                v = T[ins["src"]:ins["src"] + n]
                fi = np.arange(ins["npairs"]) & 3
                out = op_rope(v, self.cos[pos][fi], self.sin[pos][fi], ins["sh"])
                if ins["dsel"] == 0:
                    T[ins["dbase"]:ins["dbase"] + n] = out
                else:
                    a = ins["dbase"] + pos * 32
                    self.KC[a:a + n] = out
            elif op == "ATTN":
                n = pos + 1
                rows = ins["kbase"] + np.arange(n)[:, None] * 32 + np.arange(8)[None, :]
                O, p8 = op_attn(T[ins["qaddr"]:ins["qaddr"] + 8], self.KC[rows], self.VC[rows], ins["Ma"], ins["Sa"],
                                ins["shO"], self.lut)
                T[ins["saddr"]:ins["saddr"] + n] = p8
                T[ins["oaddr"]:ins["oaddr"] + 8] = O
            elif op == "SILU":
                nv, nt = ins["nvalid"], ins["ntotal"]
                g = op_silu_gate(T[ins["h1"]:ins["h1"] + nv], T[ins["h3"]:ins["h3"] + nv], ins["shg"], self.lut["silu"])
                T[ins["dst"]:ins["dst"] + nt] = 0
                T[ins["dst"]:ins["dst"] + nv] = g
            elif op == "ADD":
                RES[:] = sat(RES + T[ins["src"]:ins["src"] + 64], RES_LIM)
            elif op == "HALT":
                pass
            else:
                raise ValueError(op)
            if snap is not None and idx in snap:
                snaps[idx] = dict(RES=RES.copy(), T=T.copy(), XQ=XQ.copy())
        return dict(token=bidx, logits=logits, snaps=snaps)
