"""Teacher-forced (whole-sequence) evaluation of an ot_core program, with per-mechanism exact / ideal switches.

``BatchCore.run(ids)`` executes the microcode program for positions 0..T-1 of one sequence at once (BLAS matmuls over
the position axis, causal attention masks) and returns the logits of every position.  With every mechanism exact it
is **bit-identical** to running ``golden.GoldenCore.step`` T times (tested), but one to two orders of magnitude faster,
so it is used for perplexity and for the QUANT shift calibration.

Error attribution: every integer approximation of the core is a named *mechanism*.  A mechanism can be switched to
*ideal*, which replaces it by the exact real arithmetic it approximates while keeping every value in the same integer
units (so exact and ideal ops compose).  With every mechanism ideal the core computes the float model with the ECSQ
weights (float + ECSQ) up to float64 rounding; so (golden - float+ECSQ) can be split by mechanism and by layer.

Mechanisms (``MECHS``); a key ``m`` applies to all layers, ``m@3`` to layer 3 only (the final norm / LM head is layer
``n_layers``), ``m.kind`` / ``m.kind@3`` to one matvec input site kind (attn, o, ffn, down, head) for the a8* keys:

  resr   rounding of residual-domain values (embedding, wo / w2 outputs at 2^-res_frac)
  ress   saturation of the residual (RES at res_bits, wo / w2 outputs at t_bits)
  rsqrt  RMSNorm 1/sqrt: integer mean, eps, LUT + Newton step
  normq  RMSNorm output rounding (Q7)
  tsat   saturation of T (norm output, FWHT stages, p.V output, gate)
  a8r    rounding of the int8 matvec inputs (QUANT)
  a8c    clipping of the int8 matvec inputs at +-127 (QUANT)
  qk16   rounding / saturation of the q, k matvec outputs (int20)
  rope   Q14 cos / sin tables
  qk8    int8 q / k after RoPE (rounding + clipping)
  v8     int8 v (rounding + clipping)
  score  score scale to Q8 log2 units (rounded multiplier, rounding, saturation)
  exp    exp2 LUT + shift
  recip  reciprocal of the softmax sum (LUT + Newton)
  p8     8-bit probabilities
  pvout  p.V output rounding
  h13    w1 / w3 outputs (int16: 64 LSB per unit for w1, calibrated scale for w3)
  silu   SiLU LUT (range +-8, linear / zero tails)
  gate   gate product rounding
  logit  logits rounding / int24 saturation
"""
from __future__ import annotations

import math

import numpy as np

from . import luts
from .golden import P8MAX, e4m3_fields, rsqrt_parts

MECHS = ["resr", "ress", "rsqrt", "normq", "tsat", "a8r", "a8c", "qk16", "rope", "qk8", "v8", "score", "exp", "recip",
         "p8", "pvout", "h13", "silu", "gate", "logit"]
KINDS = ["attn", "o", "ffn", "down", "head"]


def _rshr(x, s):
    """Round-half-up right shift of integer-valued (or real) float64 values; exact for |x| < 2^53."""
    return np.floor((x + 2.0 ** (s - 1)) / 2.0 ** s) if s > 0 else np.floor(x + 0.5)


def _sat(x, lim):
    return np.clip(x, -lim, lim)


def _is_int(x):
    return bool(np.all(x == np.floor(x)))


def _bitlen(m):
    """bit_length of positive int64 values (exact for m < 2^53)."""
    return np.frexp(m.astype(np.float64))[1].astype(np.int64)


def rsqrt_vec(m, lut):
    """Vectorised ``golden.rsqrt_parts`` over int64 m >= 1 -> (r1, e2)."""
    m = m.astype(np.int64)
    e = _bitlen(m) - 1
    e2 = e & ~1
    mt = np.where(e2 >= 16, m >> np.maximum(e2 - 16, 0), m << np.maximum(16 - e2, 0))
    t = mt >> 10
    r0 = lut[t - luts.RSQRT_IDX_LO]
    r0sq = (r0 * r0) >> 16
    u = (mt * r0sq) >> 16
    r1 = (r0 * (3 * 65536 - u)) >> 17
    return r1, e2


def recip_vec(S, lut):
    """Softmax reciprocal of int64 sums S >= 1 -> (q1, e) with 1/S ~ q1 / 2^(16+e)."""
    S = S.astype(np.int64)
    e = _bitlen(S) - 1
    mt = np.where(e >= 16, S >> np.maximum(e - 16, 0), S << np.maximum(16 - e, 0))
    q0 = lut[(mt >> 9) & 127]
    u = (mt * q0) >> 16
    q1 = (q0 * (2 * 65536 - u)) >> 16
    return q1, e


class BatchCore:
    """Whole-sequence interpreter of a ``program.Program``.

    ``ideal``: mechanism keys made ideal (see module docstring).  ``only``: if given, the keys that stay exact and every
    other mechanism is ideal.  ``instrument``: dict idx -> list, receives max |T| before every QUANT (as GoldenCore).
    ``probe``: optional dict filled with per-op statistics (see ``run``)."""

    def __init__(self, prog, qm, ideal=(), only=None, instrument=None):
        self.prog, self.qm, self.lay = prog, qm, prog.lay
        self.ideal, self.only = set(ideal), (None if only is None else set(only))
        self.instrument = instrument
        cfg = prog.cfg
        self.ctx = prog.params["ctx"]
        self.lut = dict(exp2=luts.exp2_table(), recip=luts.recip_table(), rsqrt=luts.rsqrt_table(),
                        silu=luts.silu_table())
        self.cos_i, self.sin_i = luts.cossin_tables(self.ctx, cfg.head_dim, cfg.rope_theta)
        freq = 1.0 / cfg.rope_theta ** (np.arange(0, cfg.head_dim, 2) / cfg.head_dim)
        ang = np.arange(self.ctx)[:, None] * freq[None, :]
        self.cos_f, self.sin_f = np.cos(ang) * 2.0 ** luts.COS_BITS, np.sin(ang) * 2.0 ** luts.COS_BITS
        self.signs = prog.sign_bits()
        self._c32, self._c64 = {}, {}

    # ------------------------------------------------------------------ switches
    def ex(self, mech, l, kind=None):
        keys = {mech, f"{mech}@{l}"}
        if kind is not None:
            keys |= {f"{mech}.{kind}", f"{mech}.{kind}@{l}"}
        if self.only is not None:
            return bool(keys & self.only)
        return not (keys & self.ideal)

    def _codes(self, name, exact):
        """Float copy of the codes: float32 when the integer accumulation is exact in it (or the input is not an
        integer anyway), else float64."""
        t = self.qm.tensors[name]
        if not exact or 31 * 127 * t.K < (1 << 24):
            if name not in self._c32:
                self._c32[name] = t.codes.astype(np.float32)
            return self._c32[name]
        if name not in self._c64:
            self._c64[name] = t.codes.astype(np.float64)
        return self._c64[name]

    # ------------------------------------------------------------------ ops
    def _norm(self, x, ins, l):
        lay = self.lay
        if self.ex("rsqrt", l):
            if _is_int(x):
                xi = x.astype(np.int64)
                ss = (xi * xi).sum(1)
                m = (ss >> lay.nsh) + ins["eps"]
            else:
                m = np.floor((x * x).sum(1) / 2.0 ** lay.nsh).astype(np.int64) + ins["eps"]
            r1, e2 = rsqrt_vec(np.maximum(m, 1), self.lut["rsqrt"])
            s = 9 + e2 // 2
            y = x * r1[:, None].astype(np.float64)
            y = (np.floor((y + 2.0 ** (s[:, None] - 1)) / 2.0 ** s[:, None]) if self.ex("normq", l)
                 else y / 2.0 ** s[:, None])
        else:
            r = 128.0 / np.sqrt((x * x).sum(1) / 2.0 ** lay.nsh + ins["_eps"])
            y = x * r[:, None]
            if self.ex("normq", l):
                y = np.floor(y + 0.5)
        return _sat(y, lay.t_lim) if self.ex("tsat", l) else y

    def _fwht(self, v, sgn, nblk, nvalid, l):
        lay, rot = self.lay, self.lay.rot
        sat = self.ex("tsat", l)
        v = np.where(sgn[None, :], -v, v)
        if nvalid is not None:
            v[:, nvalid:] = 0
        if sat:
            v = _sat(v, lay.t_lim)
        T = v.shape[0]
        ns = rot.bit_length() - 1
        b = v.reshape(T, nblk, rot)
        for s in range(ns):
            r = b.reshape(T, nblk, -1, 2, 1 << s)
            a, c = r[:, :, :, 0, :], r[:, :, :, 1, :]
            r = np.stack([a + c, a - c], axis=3)
            if sat:
                r = _sat(r, lay.t_lim)
            b = r.reshape(T, nblk, rot)
        return b.reshape(T, nblk * rot)

    def _mv(self, ins, XQ, XSH, l):
        name = ins["_tensor"]
        t = self.qm.tensors[name]
        r0, R, K = ins["_r0"], ins["rows"], ins["K"]
        kind = name.split(".")[-1]
        integral = _is_int(XQ) and np.abs(XQ).max() <= 127
        C = self._codes(name, integral)[r0:r0 + R, :K]
        acc = (XQ[:, :K].astype(C.dtype) @ C.T).astype(np.float64)
        rmech, smech = {"wq": ("qk16", "qk16"), "wk": ("qk16", "qk16"), "wv": ("v8", "v8"), "wo": ("resr", "ress"),
                        "w2": ("resr", "ress"), "w1": ("h13", "h13"), "w3": ("h13", "h13"),
                        "head": ("logit", "logit")}[kind]
        sb = t.step_bytes[r0:r0 + R]
        if self.ex(rmech, l) and integral:
            m4, she = e4m3_fields(sb)
            S = ins["SH"] - she[None, :] - XSH[:, None]
            assert np.all(S >= 1), "requant shift < 1"
            prod = acc * (m4 * int(ins["Mt"])).astype(np.float64)[None, :]
            y = np.floor((prod + 2.0 ** (S - 1)) / 2.0 ** S)
        else:
            y = acc * ((t.steps[r0:r0 + R] / t.g) * ins["_K"])[None, :] * 2.0 ** XSH[:, None]
            if self.ex(rmech, l):
                y = np.floor(y + 0.5)
        if self.ex(smech, l):
            y = _sat(y, (1 << (ins["ob"] - 1)) - 1)
        return y

    def _rope(self, v, ins, l, T):
        npairs = ins["npairs"]
        hd = self.lay.hd
        fi = np.arange(npairs) % (hd // 2)
        if self.ex("rope", l):
            c, s = self.cos_i[:T][:, fi].astype(np.float64), self.sin_i[:T][:, fi].astype(np.float64)
        else:
            c, s = self.cos_f[:T][:, fi], self.sin_f[:T][:, fi]
        a, b = v[:, 0::2], v[:, 1::2]
        out = np.empty_like(v)
        r = 14 + ins["sh"]
        x0, x1 = a * c - b * s, a * s + b * c
        if self.ex("qk8", l):
            out[:, 0::2], out[:, 1::2] = _sat(_rshr(x0, r), 127), _sat(_rshr(x1, r), 127)
        else:
            out[:, 0::2], out[:, 1::2] = x0 / 2.0 ** r, x1 / 2.0 ** r
        return out

    def _attn(self, q, Kc, Vc, ins, l, probe=None):
        lay = self.lay
        T = q.shape[0]
        valid = np.tril(np.ones((T, T), dtype=bool))
        s = q @ Kc.T                                                    # [T(query), T(key)]
        if self.ex("score", l):
            z = _sat(_rshr(s * float(ins["Ma"]), ins["Sa"]), lay.t_lim)
        else:
            z = s * ins["_Ka"]
        zm = np.where(valid, z, -np.inf).max(1, keepdims=True)
        d = np.where(valid, zm - z, 0.0)
        if self.ex("exp", l):
            di = np.rint(d).astype(np.int64)
            p = (self.lut["exp2"][di & 255] >> np.minimum(di >> 8, 31)).astype(np.float64)
        else:
            p = 2.0 ** luts.EXP2_BITS * 2.0 ** (-d / 2.0 ** luts.EXP2_FRAC)
        p = np.where(valid, p, 0.0)
        S = p.sum(1)
        pmax = float(getattr(lay, "pmax", P8MAX))
        if self.ex("recip", l):
            q1, e = recip_vec(np.maximum(np.floor(S), 1).astype(np.int64), self.lut["recip"])
            rr = p * pmax * q1[:, None].astype(np.float64) / 2.0 ** (16 + e[:, None])
        else:
            rr = p * pmax / S[:, None]
        p8 = np.minimum(pmax, np.floor(rr + 0.5)) if self.ex("p8", l) else rr
        acc = p8 @ Vc
        sh = ins["shO"]
        O = (_rshr(acc, sh) if sh else acc) if self.ex("pvout", l) else acc / 2.0 ** sh
        if probe is not None:
            probe.setdefault(f"p8@{l}", []).append(p8)
        return _sat(O, lay.t_lim) if self.ex("tsat", l) else O

    def _silu(self, h1, h3, ins, l):
        shg = ins["shg"]
        R = luts.SILU_RANGE
        if self.ex("silu", l):
            hi = np.floor(h1).astype(np.int64)
            idx = np.clip(hi + R, 0, 2 * R - 1)
            sa = np.where(hi >= R, h1 * 4.0, np.where(hi < -R, 0.0, self.lut["silu"][idx].astype(np.float64)))
        else:
            x = h1 / 2.0 ** luts.SILU_IN_FRAC
            sa = x / (1.0 + np.exp(-x)) * 2.0 ** luts.SILU_OUT_FRAC
        g = sa * h3
        if ins.get("dyn", 0):
            mx = np.abs(g).max(1)
            bl = np.where(mx >= 1, np.frexp(np.floor(mx))[1], 0)
            sh = np.maximum(shg, bl - ins["gt"]).astype(np.float64)[:, None]
        else:
            sh = np.full((g.shape[0], 1), float(shg))
        g = np.floor((g + np.where(sh > 0, 2.0 ** (sh - 1), 0.0)) / 2.0 ** sh) if self.ex("gate", l) else g / 2.0 ** sh
        return (_sat(g, self.lay.t_lim) if self.ex("tsat", l) else g), sh[:, 0]

    # ------------------------------------------------------------------ run
    def run(self, ids, probe=None):
        """ids: token sequence (len <= ctx).  Returns the head output [T, vocab] in integer logit units (float64;
        exact integers when every mechanism is exact).  ``probe`` (dict) receives, per QUANT op index, the T vector
        before quantisation (``probe['quant'][idx]``) if ``probe['want_quant']`` is set."""
        P, lay, qm = self.prog, self.lay, self.qm
        ids = np.asarray(ids, dtype=np.int64)
        T = len(ids)
        assert T <= self.ctx
        kvd, hd = lay.kv_dim, lay.hd
        RES = np.zeros((T, lay.dim))
        Tm = np.zeros((T, lay.t_depth))
        XQ = np.zeros((T, lay.kmax))
        XSH = np.zeros(T)
        ESH = np.zeros(T)
        KC = np.zeros((lay.nl, T, kvd))
        VC = np.zeros((lay.nl, T, kvd))
        blk = lay.ctx * kvd
        logits = None
        rf = P.params["res_frac"]
        for idx, ins in enumerate(P.instrs):
            op, l = ins["op"], ins.get("_l", 0)
            if op in ("RESET", "HALT"):
                continue
            if op == "EMBED":
                q = qm.emb_q[ids].astype(np.float64)
                if self.ex("resr", 0):
                    x = _rshr(q * P.emb_m[ids].astype(np.float64)[:, None], ins["SH"])
                else:
                    x = q * (qm.emb_step[ids] * 2.0 ** rf)[:, None]
                RES[:] = _sat(x, lay.res_lim) if self.ex("ress", 0) else x
            elif op == "NORM":
                Tm[:, ins["dst"]:ins["dst"] + lay.dim] = self._norm(RES, ins, l)
            elif op == "FWHT":
                n, b, sb = lay.rot * ins["nblk"], ins["base"], ins["sbase"]
                Tm[:, b:b + n] = self._fwht(Tm[:, b:b + n].copy(), self.signs[sb:sb + n], ins["nblk"], ins["nvalid"], l)
            elif op == "QUANT":
                n, b = ins["n"], ins["src"]
                v = Tm[:, b:b + n]
                if self.instrument is not None:
                    self.instrument.setdefault(idx, []).append(float(np.abs(v).max()))
                if probe is not None and probe.get("want_quant"):
                    probe.setdefault("quant", {})[idx] = v.copy()
                kind = ins["_site"].split(".")[-1]
                if ins.get("dyn", 0):
                    mx = np.abs(v).max(1)
                    bl = np.where(mx >= 1, np.frexp(np.floor(mx))[1], 0)
                    XSH = np.maximum(ins["sh"], bl - 7).astype(np.float64)
                else:
                    XSH = np.full(T, float(ins["sh"]))
                x = v / 2.0 ** XSH[:, None]
                XSH, ESH = XSH + ESH, np.zeros(T)
                if self.ex("a8r", l, kind):
                    x = np.floor(x + 0.5)
                if self.ex("a8c", l, kind):
                    x = _sat(x, 127)
                XQ[:, :n] = x
            elif op == "MV":
                y = self._mv(ins, XQ, XSH, l)
                R = ins["rows"]
                if ins["dsel"] == P.DSEL_T:
                    Tm[:, ins["dbase"]:ins["dbase"] + R] = y
                elif ins["dsel"] == P.DSEL_VC:
                    c = ins["dbase"] - l * blk
                    VC[l, :, c:c + R] = y
                else:
                    logits = y
            elif op == "ROPE":
                n = 2 * ins["npairs"]
                out = self._rope(Tm[:, ins["src"]:ins["src"] + n], ins, l, T)
                if ins["dsel"] == 0:
                    Tm[:, ins["dbase"]:ins["dbase"] + n] = out
                else:
                    c = ins["dbase"] - l * blk
                    KC[l, :, c:c + n] = out
            elif op == "ATTN":
                c = ins["kbase"] - l * blk
                Tm[:, ins["oaddr"]:ins["oaddr"] + hd] = self._attn(Tm[:, ins["qaddr"]:ins["qaddr"] + hd],
                                                                   KC[l, :, c:c + hd], VC[l, :, c:c + hd], ins, l, probe)
            elif op == "SILU":
                nv, nt = ins["nvalid"], ins["ntotal"]
                g, ESH = self._silu(Tm[:, ins["h1"]:ins["h1"] + nv], Tm[:, ins["h3"]:ins["h3"] + nv], ins, l)
                Tm[:, ins["dst"]:ins["dst"] + nt] = 0
                Tm[:, ins["dst"]:ins["dst"] + nv] = g
            elif op == "ADD":
                x = RES + Tm[:, ins["src"]:ins["src"] + lay.dim]
                RES[:] = _sat(x, lay.res_lim) if self.ex("ress", l) else x
            else:
                raise ValueError(op)
            if probe is not None and probe.get("want_res") and op == "ADD":
                probe.setdefault("res", []).append(RES.copy())
        return logits


def nll_of(logits_units, ids, logit_scale=4096.0):
    """Sum of next-token negative log-likelihoods and their count; ``logits_units`` [len(ids)-1 or more, vocab] are
    the outputs at positions 0.. in integer logit units."""
    tgt = np.asarray(ids[1:])
    lg = logits_units[:len(tgt)] / logit_scale
    lg = lg - lg.max(1, keepdims=True)
    lse = np.log(np.exp(lg).sum(1))
    return float((lse - lg[np.arange(len(tgt)), tgt]).sum()), len(tgt)


def perplexity(core: BatchCore, seqs, logit_scale=4096.0, per_seq=None):
    """Teacher-forced perplexity over token sequences.  ``per_seq`` (list) receives (nll, n) per sequence."""
    nll = n = 0
    for ids in seqs:
        a, b = nll_of(core.run(list(ids[:-1])), ids, logit_scale)
        if per_seq is not None:
            per_seq.append((a, b))
        nll += a
        n += b
    return float(math.exp(nll / n))
