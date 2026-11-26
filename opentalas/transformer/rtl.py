"""Verilog-2005 generator for ``ot_core``: a small sequential transformer decode processor, parameterised on the model.

Every width, counter, address and constant is derived from ``program.Layout`` (dim, hidden_dim, n_layers, n_heads,
n_kv_heads, head_dim, vocab, ctx, rotation block, residual / scratch widths) and the lane count L; there are no fixed
8/9-bit fields.  Templates below use ``@expr@`` placeholders evaluated against the constant table built in ``generate``.

Modules (files written to the build dir)
  ot_core.v : ot_core (top: RAM instances, interconnect, debug mux), ot_seq (sequencer + microcode ROM + address bases),
              ot_mv (matvec engine: L ECSQ lanes from arch/lanes.py + stream pointers + row requant),
              ot_vu (vector unit: EMBED NORM FWHT QUANT ROPE ATTN SILU ADD), ot_ecsq_lane / ot_huffdec (lanes.py)
  ot_rom.v  : constant tables, one module per ROM (blackbox for synthesis: attribute ot_rom).  Initialised with
              $readmemh unless compiled with -DOT_RT_ROM (the simulation harness then loads rom_*.bin at run time)
  ot_ram.v  : storage arrays (RES, T, XQ, KC, VC [, LG debug]) (blackbox for synthesis: attribute ot_ram)
  *.hex     : ROM images emitted by the compiler (microcode, weight bitstreams, scales, LUTs, ...)
Compile with ``-DOT_DEBUG`` to get the debug read port / single-step mode used by the testbench.

Shared vector-unit datapath
  The vector unit used to instantiate ~16 dedicated multipliers and ~10 wide shifters.  It now owns
    * NMUL signed multipliers (``mp0``, ``mp1``; NMUL = 1 or 2) with operand muxes (``ma*``/``mb*``), a MAC accumulator
      ``acc`` (acc +/- mp0) used for sums of squares, q.k, p.v and the RoPE cross terms,
    * ONE post unit: round-to-nearest right shifter + saturation (``sh_out``/``po``), which also performs the
      mantissa normalisation (priority encoder + shifter) and the exp2 shift of the softmax,
  and every op time-multiplexes them (the old per-op combinational datapaths are gone).  RoPE takes 4 cycles per
  pair with NMUL=1 and 2 with NMUL=2; everything else has the same cycle count as before.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from ..arch import lanes
from .golden import T_BITS, RES_BITS
from .program import OPCODE, OP_BITS, Layout, Program, clog2, bits_for

LS_T, LS_RES, LS_127, LS_255 = 0, 1, 2, 3      # saturation limit selects of the post unit
SH_POST, SH_NORM, SH_EXP2 = 0, 1, 2            # shifter modes


def sub(text, **kw):
    for k, v in kw.items():
        text = text.replace(f"@{k}@", str(v))
    return text


_PH = re.compile(r"@([A-Za-z_][A-Za-z0-9_+\-*/()<>]*)@")


def expand(text, consts):
    """Replace ``@expr@`` by eval(expr) over ``consts`` (integers)."""
    def f(m):
        return str(eval(m.group(1), {"__builtins__": {}}, consts))
    return _PH.sub(f, text)


def naf(c):
    """Non-adjacent form of a positive integer: list of (sign, shift)."""
    out, k = [], 0
    while c:
        if c & 1:
            d = 2 - (c & 3)
            out.append((d, k))
            c -= d
        c >>= 1
        k += 1
    return out


def cmul(sig, c, w):
    """Verilog expression: sig * c (constant c > 0) as shifts and adds, ``sig`` zero-extended to w bits."""
    s = ""
    for i, (d, k) in enumerate(naf(c)):
        t = f"(({w}'d0 + {sig}) << {k})"
        if i == 0:
            s = t if d > 0 else f"(-{t})"
        else:
            s += (" + " if d > 0 else " - ") + t
    return f"({s})"


def field_wires(lay, op, prefix="f"):
    lines, pos = [], OP_BITS
    for name, w in lay.fields[op]:
        lines.append(f"  wire [{w - 1}:0] {prefix}_{name} = ir[{pos + w - 1}:{pos}];")
        pos += w
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ ROM / RAM
def write_bin(path, words, width):
    """Binary ROM image for the simulation harness: each word as ceil(width/32) little-endian uint32 chunks."""
    nch = (width + 31) // 32
    if nch == 1:
        arr = np.asarray(words, dtype=np.uint64).astype(np.uint32)
    else:
        arr = np.zeros((len(words), nch), dtype=np.uint32)
        for i, w in enumerate(words):
            for k in range(nch):
                arr[i, k] = (int(w) >> (32 * k)) & 0xFFFFFFFF
    arr.astype("<u4").tofile(path)


def gen_rom(name, width, depth, hexfile):
    """Constant table. The array is padded to 2^aw words (zeros) so that any address an idle unit presents is legal."""
    aw = clog2(depth)
    return (f"(* ot_rom *) module ot_rom_{name} (input [{aw - 1}:0] a, output [{width - 1}:0] d);\n"
            f"  reg [{width - 1}:0] mem [0:{(1 << aw) - 1}];   // {depth} used words\n"
            f"`ifndef OT_RT_ROM\n  initial $readmemh(\"{hexfile}\", mem);\n`endif\n"
            f"  assign d = mem[a];\nendmodule\n")


def gen_ram(name, width, depth, nread=1, rd4=0):
    """Storage array (async read, sync write), padded to 2^aw words. ``da/dd``: debug read port."""
    aw = clog2(depth)
    size = (1 << aw) + (rd4 + 1 if rd4 else 0)
    ports = ["input clk", "input we", f"input [{aw - 1}:0] wa", f"input [{width - 1}:0] wd"]
    body = [f"  reg [{width - 1}:0] mem [0:{size - 1}];   // {depth} used words",
            "  always @(posedge clk) if (we) mem[wa] <= wd;"]
    if rd4:
        ports += [f"input [{aw - 1}:0] ra", f"output [{rd4 * width - 1}:0] rd"]
        body.append("  assign rd = {" + ", ".join(f"mem[ra + {k}]" for k in range(rd4 - 1, -1, -1)) + "};")
    else:
        for r in range(nread):
            sfx = "" if nread == 1 else chr(ord("a") + r)
            ports += [f"input [{aw - 1}:0] ra{sfx}", f"output [{width - 1}:0] rd{sfx}"]
            body.append(f"  assign rd{sfx} = mem[ra{sfx}];")
    ports += [f"input [{aw - 1}:0] da", f"output [{width - 1}:0] dd"]
    body.append("  assign dd = mem[da];   // debug read port (unused in synthesis)")
    return (f"(* ot_ram *) module ot_ram_{name} (" + ", ".join(ports) + ");\n" + "\n".join(body) + "\nendmodule\n")


# ------------------------------------------------------------------------------------------------ sequencer
SEQ = """
module ot_seq (input clk, input rst, input start, input [@TW-1@:0] token_in, input [@PW-1@:0] pos_in, input adv,
  input [@TW-1@:0] best_idx, input dbg_step, input dbg_go,
  output reg [@TW-1@:0] tok, output reg [@PW-1@:0] pos, output reg [@EMA-1@:0] tokd, output reg [@KVA-1@:0] posk,
  output reg [@CSA-1@:0] poscs, output run, output reg done, output reg [@TW-1@:0] token_out,
  output [3:0] op, output [@UW-1@:0] ir, output reg [@PCW-1@:0] pc, output dbg_wait);
  ot_rom_ucode u_ucode (.a(pc), .d(ir));
  assign op = ir[3:0];
  // address bases of this token / position (constant multiplications as shift-add networks)
  wire [@EMA-1@:0] tok_x = token_in;
  wire [@KVA-1@:0] pos_k = pos_in;
  wire [@CSA-1@:0] pos_c = pos_in;
  wire [@EMA-1@:0] tokd_n = @MUL_TOKD@;
  wire [@KVA-1@:0] posk_n = @MUL_POSK@;
  wire [@CSA-1@:0] poscs_n = @MUL_POSCS@;
  reg [1:0] st;                      // 0 idle (or done), 1 run, 2 wait for debug go
  assign run = (st == 2'd1);
  assign dbg_wait = (st == 2'd2);
  always @(posedge clk) begin
    if (rst) begin st <= 2'd0; done <= 1'b0; pc <= 0; token_out <= 0; tok <= 0; pos <= 0; tokd <= 0; posk <= 0; poscs <= 0; end
    else case (st)
      2'd0: if (start) begin tok <= token_in; pos <= pos_in; tokd <= tokd_n; posk <= posk_n; poscs <= poscs_n;
                             pc <= 0; st <= 2'd1; done <= 1'b0; end
      2'd1: if (op == 4'd@HALT@) begin done <= 1'b1; token_out <= best_idx; st <= 2'd0; end
            else if (adv) begin pc <= pc + 1'b1; if (dbg_step) st <= 2'd2; end
      default: if (dbg_go) st <= 2'd1;
    endcase
  end
endmodule
"""

# ------------------------------------------------------------------------------------------------ matvec engine
MV = """
module ot_mv (input clk, input run, input [3:0] op, input [@UW-1@:0] ir, input [@KVA-1@:0] posk,
  input [5:0] xsh,
  output reg adv,
  output [@XA-1@:0] xq_ra, input [@L*8-1@:0] xq_rd,
  output reg t_we, output reg [@TA-1@:0] t_wa, output reg signed [@TB-1@:0] t_wd,
  output reg vc_we, output reg [@KVA-1@:0] vc_wa, output reg [7:0] vc_wd,
  output reg [@TW-1@:0] best_idx
`ifdef OT_DEBUG
  , output reg lg_we, output [@TW-1@:0] lg_wa, output [31:0] lg_wd
`endif
  );
@FIELDS@
  reg [1:0] ph;                       // RESET: 0 clear, 1-2 load;  MV: 0 run row, 1 finish row
  reg [@WROWS-1@:0] row;              // output row within the op
  reg [@CNTW-1@:0] cnt;               // cycle within the row
  reg [@RWB-1@:0] rowctr;             // global row counter -> scale ROM address (fixed order, reset per token)
  reg signed [31:0] best_val;
  wire is_rst = run && op == 4'd@RESET@;
  wire is_mv  = run && op == 4'd@MV@;
  wire [@CNTW-1@:0] nk = f_mv_K >> @LOGL@;
  wire lane_load = is_rst && ph != 2'd0;
  wire lane_en   = is_mv && ph == 2'd0 && cnt < nk;
  wire lane_mac  = is_mv && ph == 2'd0 && cnt != 0;
  wire lane_clr  = is_mv && ph == 2'd0 && cnt == 1;
  wire [@CNTW-1@:0] cm1 = cnt - 1'b1;
  assign xq_ra = cm1 << @LOGL@;
  wire clr_ptr = is_rst && ph == 2'd0;
@PTRS@
  wire [@L-1@:0] fetch;
  wire signed [@ACCMV-1@:0] acc;
  ot_ecsq_lane u_lane (.clk(clk), .load(lane_load), .en(lane_en), .mac_en(lane_mac), .acc_clr(lane_clr),
                       .in_words(@INWORDS@), .x(xq_rd), .fetch(fetch), .acc(acc));
@PTRUPD@
  wire [7:0] sbyte;
  ot_rom_scale u_scale (.a(rowctr), .d(sbyte));
  wire [3:0] se = sbyte[6:3];
  wire [3:0] m4 = {se != 4'd0, sbyte[2:0]};
  wire [7:0] she = (se == 4'd0) ? 8'd0 : {4'd0, se} - 8'd1;
  wire [7:0] rs = {1'b0, f_mv_SH} - she - {2'd0, xsh};          // right shift >= 1 (SH - she - shift of the QUANT)
  wire signed [@PRW-1@:0] prod = $signed(acc) * $signed({1'b0, m4}) * $signed({1'b0, f_mv_Mt});
  wire signed [@PRW-1@:0] yr = (prod + (@PRW@'sd1 <<< (rs - 8'd1))) >>> rs;
  wire signed [@PRW-1@:0] lim = (@PRW@'sd1 <<< (f_mv_ob - 6'd1)) - @PRW@'sd1;
  wire signed [@PRW-1@:0] yc = (yr > lim) ? lim : (yr < -lim) ? -lim : yr;
  wire fin = is_mv && ph == 2'd1;
  wire last_row = (row == f_mv_rows - 1'b1);
`ifdef OT_DEBUG
  assign lg_wa = row[@TW-1@:0];
  assign lg_wd = yc[31:0];
`endif
  always @* begin
    adv = 1'b0; t_we = 1'b0; t_wa = 0; t_wd = 0; vc_we = 1'b0; vc_wa = 0; vc_wd = 8'd0;
`ifdef OT_DEBUG
    lg_we = 1'b0;
`endif
    if (is_rst && ph == 2'd2) adv = 1'b1;
    if (fin) begin
      if (f_mv_dsel == 2'd0) begin t_we = 1'b1; t_wa = f_mv_dbase[@TA-1@:0] + row; t_wd = yc[@TB-1@:0]; end
      if (f_mv_dsel == 2'd1) begin vc_we = 1'b1; vc_wa = f_mv_dbase + posk + row; vc_wd = yc[7:0]; end
`ifdef OT_DEBUG
      if (f_mv_dsel == 2'd2) lg_we = 1'b1;
`endif
      if (last_row) adv = 1'b1;
    end
  end
  always @(posedge clk) begin
    if (!run) begin ph <= 2'd0; row <= 0; cnt <= 0; end
    else if (is_rst) begin
      if (ph == 2'd0) begin rowctr <= 0; best_val <= -32'sd2147483647; best_idx <= 0; end
      ph <= (ph == 2'd2) ? 2'd0 : ph + 2'd1;
    end else if (is_mv) begin
      if (ph == 2'd0) begin
        cnt <= cnt + 1'b1;
        if (cnt == nk) begin ph <= 2'd1; cnt <= 0; end
      end else begin
        rowctr <= rowctr + 1'b1;
        if (f_mv_dsel == 2'd2 && yc > best_val) begin best_val <= yc[31:0]; best_idx <= row[@TW-1@:0]; end
        if (last_row) begin row <= 0; ph <= 2'd0; cnt <= 0; end
        else begin row <= row + 1'b1; ph <= 2'd0; cnt <= 0; end
      end
    end
  end
endmodule
"""

# ------------------------------------------------------------------------------------------------ vector unit
VU = """
module ot_vu (input clk, input run, input [3:0] op, input [@UW-1@:0] ir, input [@PW-1@:0] pos,
  input [@EMA-1@:0] tokd, input [@KVA-1@:0] posk, input [@CSA-1@:0] poscs, input [@TW-1@:0] tok,
  output reg adv,
  output reg res_we, output reg [@RW-1@:0] res_wa, output reg [@RB-1@:0] res_wd, output reg [@RW-1@:0] res_ra,
  input signed [@RB-1@:0] res_rd,
  output reg t_we, output reg [@TA-1@:0] t_wa, output reg signed [@TB-1@:0] t_wd,
  output reg [@TA-1@:0] t_ra, output reg [@TA-1@:0] t_rb, input signed [@TB-1@:0] t_rda, input signed [@TB-1@:0] t_rdb,
  output reg xq_we, output reg [@XA-1@:0] xq_wa, output reg [7:0] xq_wd,
  output reg kc_we, output reg [@KVA-1@:0] kc_wa, output reg [7:0] kc_wd,
  output reg [@KVA-1@:0] kc_ra, input signed [7:0] kc_rd,
  output reg [@KVA-1@:0] vc_ra, input signed [7:0] vc_rd, output reg [5:0] xsh);
@FIELDS@
  // ---------------------------------------------------------------- state
  reg [3:0] ph;
  reg [@CIW-1@:0] ci;                 // element / row / pair / position counter
  reg [@CJW-1@:0] cj;                 // second counter (FWHT stage, head element, pair within head)
  reg [@CKW-1@:0] ck;                 // FWHT block
  reg signed [@ACCW-1@:0] acc;
  reg signed [@TB@:0] x0, x1;
  reg [5:0] r_e;
  reg [17:0] r_mt;
  reg [16:0] r_q0, r_u;
  reg [17:0] r_q1;
  reg [@KVA-1@:0] ab;                 // K/V row address of the attention position being processed
  wire [@TA-1@:0] ci_t = ci;          // zero-extended views of the counters (address arithmetic)
  wire [@TA-1@:0] cj_t = cj;
  wire [@KVA-1@:0] ci_kv = ci;
  // ---------------------------------------------------------------- ROMs
  wire [@EMA-1@:0] emb_a = tokd + ci;
  wire signed [7:0] emb_d;
  wire [15:0] embm_d;
  wire [@SGA-1@:0] sign_a = f_fwht_sbase + ci;
  wire sign_d;
  wire [@CSA-1@:0] cs_a = poscs + cj;
  wire [31:0] cs_d;
  wire [7:0] exp2_a;
  wire [15:0] exp2_d;
  wire [6:0] recip_a = r_mt[15:9];
  wire [15:0] recip_d;
  wire [7:0] rsqrt_a = r_mt[17:10] - 8'd64;
  wire [16:0] rsqrt_d;
  wire [9:0] silu_a;
  wire signed [15:0] silu_d;
  ot_rom_emb   u_emb   (.a(emb_a), .d(emb_d));
  ot_rom_embm  u_embm  (.a(tok), .d(embm_d));
  ot_rom_sign  u_sign  (.a(sign_a), .d(sign_d));
  ot_rom_cossin u_cs   (.a(cs_a), .d(cs_d));
  ot_rom_exp2  u_exp2  (.a(exp2_a), .d(exp2_d));
  ot_rom_recip u_recip (.a(recip_a), .d(recip_d));
  ot_rom_rsqrt u_rsqrt (.a(rsqrt_a), .d(rsqrt_d));
  ot_rom_silu  u_silu  (.a(silu_a), .d(silu_d));
  wire signed [15:0] cos_v = cs_d[31:16];
  wire signed [15:0] sin_v = cs_d[15:0];

  // ---------------------------------------------------------------- op decode
  wire o_embed = run && op == 4'd@EMBED@;
  wire o_norm  = run && op == 4'd@NORM@;
  wire o_fwht  = run && op == 4'd@FWHT@;
  wire o_quant = run && op == 4'd@QUANT@;
  wire o_rope  = run && op == 4'd@ROPE@;
  wire o_attn  = run && op == 4'd@ATTN@;
  wire o_silu  = run && op == 4'd@SILU@;
  wire o_add   = run && op == 4'd@ADD@;

  // ---------------------------------------------------------------- small per-op wires
  wire [@CIW-1@:0] ci_dim_m1 = @DIM-1@;
  // FWHT butterfly addressing
  wire [@TA-1@:0] w_k = ci[@ROT_L-2@:0];
  wire [@CJW-1@:0] w_s = cj;
  wire [@TA-1@:0] w_lo = w_k & ((@TA@'d1 << w_s) - @TA@'d1);
  wire [@TA-1@:0] w_hi = (w_k >> w_s) << (w_s + 1'b1);
  wire [@TA-1@:0] w_A = f_fwht_base + {ck, @ROT_L@'d0} + w_hi + w_lo;
  wire [@TA-1@:0] w_B = w_A + (@TA@'d1 << w_s);
  wire [@CIW-1@:0] w_nm1 = {f_fwht_nblk, @ROT_L@'d0} - 1'b1;
  wire w_valid = (ci < f_fwht_nvalid);
  // ROPE
  wire [@KVA-1@:0] p_kv = f_rope_dbase + posk + {ci_kv[@KVA-2@:0], 1'b0};
  wire [@TA-1@:0] p_ta = f_rope_dbase[@TA-1@:0] + {ci_t[@TA-2@:0], 1'b0};
  // ATTN
  wire [@KVA-1@:0] a_kv = ab + cj;
  wire signed [@TB+1@:0] a_d = x1 - t_rda;
  wire [@TB-8@:0] a_ip = a_d[@TB@:8];
  wire [4:0] a_ips = (a_ip > 31) ? 5'd31 : a_ip[4:0];
  assign exp2_a = a_d[7:0];
  wire [@PB+15@:0] a_p255 = {t_rda[15:0], @PB@'d0} - {@PB@'d0, t_rda[15:0]};     // p * (2^PB - 1)
  wire [@CIW-1@:0] a_pos = pos;
  // QUANT (dynamic shift)
  wire signed [@TB@:0] q_t = t_rda;
  wire [@ACCW-1@:0] q_abs = q_t[@TB@] ? -q_t : q_t;
  wire [6:0] q_bl = (acc == 0) ? 7'd0 : {1'b0, lod_e} + 7'd1;              // bit length of the max
  wire [5:0] q_dsh = (q_bl > {2'd0, f_quant_sh} + 7'd7) ? q_bl - 7'd7 : {1'b0, f_quant_sh};
  wire q_last = ((ph == 4'd0 && !f_quant_dyn) || ph == 4'd2) && ci == f_quant_n - 1'b1;
  reg [5:0] qs;                       // shift of the running QUANT (dynamic)
  reg [5:0] esh;                      // pending exponent of the gate vector (SILU shift), added to xsh by QUANT
  // SILU (dynamic shift)
  wire [@ACCW-1@:0] g_abs = mp0[@MAW+MBW-1@] ? -mp0 : mp0;
  wire [6:0] g_bl = (acc == 0) ? 7'd0 : {1'b0, lod_e} + 7'd1;
  wire [5:0] g_dsh = (g_bl > {2'd0, f_silu_shg} + {2'd0, f_silu_gt}) ? g_bl - {2'd0, f_silu_gt} : {1'b0, f_silu_shg};
  // SILU
  wire signed [@TB-1@:0] s_h1 = t_rda;
  assign silu_a = s_h1[9:0] + 10'd512;
  wire signed [@TB+1@:0] s_sa = (s_h1 >= 512) ? (s_h1 <<< 2) : (s_h1 < -512) ? 0 : silu_d;

  // ---------------------------------------------------------------- shared multipliers
  reg signed [@MAW-1@:0] ma0, ma1;
  reg signed [@MBW-1@:0] mb0, mb1;
  reg acc_clr, acc_sub;
  wire signed [@MAW+MBW-1@:0] mp0 = ma0 * mb0;
@MP1@
  wire signed [@ACCW-1@:0] acc_sum = (acc_clr ? $signed({@ACCW@{1'b0}}) : acc) + (acc_sub ? -mp0 : mp0);
  always @* begin
    ma0 = 0; mb0 = 0; ma1 = 0; mb1 = 0; acc_clr = 1'b0; acc_sub = 1'b0;
    if (o_embed) begin ma0 = emb_d; mb0 = {1'b0, embm_d}; end
    if (o_norm) case (ph)
      4'd0: begin ma0 = res_rd; mb0 = res_rd; acc_clr = (ci == 0); end
      4'd2: begin ma0 = {1'b0, rsqrt_d}; mb0 = {1'b0, rsqrt_d}; end
      4'd3: begin ma0 = {1'b0, r_mt}; mb0 = {1'b0, r_u}; end
      4'd4: begin ma0 = {1'b0, r_q0}; mb0 = {1'b0, 19'd196608 - {2'd0, r_u}}; end
      4'd5: begin ma0 = res_rd; mb0 = {1'b0, r_q1}; end
      default: ;
    endcase
    if (o_rope) begin
@ROPE_MUL@
    end
    if (o_attn) case (ph)
      4'd1: begin ma0 = $signed(t_rda[7:0]); mb0 = kc_rd; acc_clr = (cj == 0); end
      4'd2: begin ma0 = acc; mb0 = {1'b0, f_attn_Ma}; end
      4'd5: begin ma0 = {1'b0, r_mt}; mb0 = {1'b0, recip_d}; end
      4'd6: begin ma0 = {1'b0, r_q0}; mb0 = {1'b0, 19'd131072 - {2'd0, r_u}}; end
      4'd7: begin ma0 = {1'b0, a_p255}; mb0 = {1'b0, r_q1[16:0]}; end
      4'd8: begin ma0 = {1'b0, t_rda[@PB-1@:0]}; mb0 = vc_rd; end
      default: ;
    endcase
    if (o_silu) begin ma0 = s_sa; mb0 = t_rdb; end
  end

  // ---------------------------------------------------------------- shared normalise / shift / saturate unit
  reg signed [@PNW-1@:0] pin;
  reg [5:0] psh;
  reg [1:0] plsel, shm;
  wire [@ACCW-1@:0] n_m = ($unsigned(acc) >> @NSH@) + f_norm_eps;
  wire [@ACCW-1@:0] lod_in = o_norm ? n_m : $unsigned(acc);
  reg [5:0] lod_e;
  integer k1;
  always @* begin lod_e = 6'd0; for (k1 = 0; k1 < @ACCW@; k1 = k1 + 1) if (lod_in[k1]) lod_e = k1; end
  wire [5:0] ee = o_norm ? {lod_e[5:1], 1'b0} : lod_e;
  always @* begin
    pin = 0; psh = 6'd0; plsel = @LS_T@; shm = @SH_POST@;
    if (o_embed) begin pin = mp0; psh = f_embed_SH; plsel = @LS_RES@; end
    if (o_norm) case (ph)
      4'd1: shm = @SH_NORM@;
      4'd5: begin pin = mp0; psh = 6'd9 + {1'b0, r_e[5:1]}; end
      default: ;
    endcase
    if (o_fwht) case (ph)
      4'd0: pin = !w_valid ? 0 : sign_d ? -t_rda : t_rda;
      4'd1: pin = t_rda + t_rdb;
      default: pin = x0;
    endcase
    if (o_quant) begin pin = t_rda; psh = (ph == 4'd0) ? {1'b0, f_quant_sh} : qs; plsel = @LS_127@; end
    if (o_rope) begin
@ROPE_PIN@
    end
    if (o_attn) case (ph)
      4'd2: begin pin = mp0; psh = f_attn_Sa; end
      4'd3: shm = @SH_EXP2@;
      4'd4: shm = @SH_NORM@;
      4'd7: begin pin = mp0; psh = 6'd16 + r_e; plsel = @LS_255@; end
      4'd9: begin pin = acc; psh = f_attn_shO; end
      default: ;
    endcase
    if (o_silu) begin pin = mp0; psh = (ph == 4'd0) ? {1'b0, f_silu_shg} : esh; end
    if (o_add) begin pin = res_rd + t_rda; plsel = @LS_RES@; end
  end
  wire signed [@SHW-1@:0] sh_rnd = (psh == 6'd0) ? {@SHW@{1'b0}} : ({{(@SHW-1@){1'b0}}, 1'b1} << (psh - 6'd1));
  wire signed [@SHW-1@:0] sh_s0 = pin + sh_rnd;
  wire signed [@SHW-1@:0] sh_s1 = {{(@SHW-ACCW-16@){1'b0}}, lod_in, 16'd0};
  wire signed [@SHW-1@:0] sh_s2 = {{(@SHW-16@){1'b0}}, exp2_d};
  wire signed [@SHW-1@:0] sh_in = (shm == 2'd0) ? sh_s0 : (shm == 2'd1) ? sh_s1 : sh_s2;
  wire [5:0] sh_amt = (shm == 2'd0) ? psh : (shm == 2'd1) ? ee : {1'b0, a_ips};
  wire signed [@SHW-1@:0] sh_out = sh_in >>> sh_amt;
  reg [@SHW-1@:0] m_lo;
  always @* case (plsel)
    2'd0: m_lo = (@SHW@'d1 << @TB-1@) - @SHW@'d1;
    2'd1: m_lo = (@SHW@'d1 << @RB-1@) - @SHW@'d1;
    2'd2: m_lo = @SHW@'d127;
    default: m_lo = (@SHW@'d1 << @PB@) - @SHW@'d1;
  endcase
  wire [@SHW-1@:0] m_hi = ~m_lo;
  wire so_neg = sh_out[@SHW-1@];
  wire so_pover = !so_neg && (|(sh_out & m_hi));
  wire so_nover = so_neg && ((|(~sh_out & m_hi)) || !(|(sh_out & m_lo)));
  wire signed [@OW-1@:0] po = so_pover ? m_lo[@OW-1@:0] : so_nover ? -m_lo[@OW-1@:0] : sh_out[@OW-1@:0];

  // ---------------------------------------------------------------- next state / outputs
  reg [3:0] nph; reg [@CIW-1@:0] nci; reg [@CJW-1@:0] ncj; reg [@CKW-1@:0] nck;
  reg signed [@ACCW-1@:0] nacc; reg signed [@TB@:0] nx0, nx1;
  reg [5:0] nr_e; reg [17:0] nr_mt; reg [16:0] nr_q0, nr_u; reg [17:0] nr_q1; reg [@KVA-1@:0] nab;
  always @* begin
    adv = 1'b0;
    res_we = 1'b0; res_wa = 0; res_wd = 0; res_ra = 0;
    t_we = 1'b0; t_wa = 0; t_wd = 0; t_ra = 0; t_rb = 0;
    xq_we = 1'b0; xq_wa = 0; xq_wd = 8'd0;
    kc_we = 1'b0; kc_wa = 0; kc_wd = 8'd0; kc_ra = 0; vc_ra = 0;
    nph = ph; nci = ci; ncj = cj; nck = ck; nacc = acc; nx0 = x0; nx1 = x1; nab = ab;
    nr_e = r_e; nr_mt = r_mt; nr_q0 = r_q0; nr_u = r_u; nr_q1 = r_q1;
    if (o_embed) begin
      res_we = 1'b1; res_wa = ci[@RW-1@:0]; res_wd = po[@RB-1@:0];
      nci = ci + 1'b1;
      if (ci == ci_dim_m1) begin adv = 1'b1; nci = 0; end
    end
    if (o_norm) begin
      case (ph)
        4'd0: begin
          res_ra = ci[@RW-1@:0]; nacc = acc_sum; nci = ci + 1'b1;
          if (ci == ci_dim_m1) begin nph = 4'd1; nci = 0; end
        end
        4'd1: begin nr_e = ee; nr_mt = sh_out[17:0]; nph = 4'd2; end
        4'd2: begin nr_q0 = rsqrt_d; nr_u = mp0[32:16]; nph = 4'd3; end
        4'd3: begin nr_u = mp0[32:16]; nph = 4'd4; end
        4'd4: begin nr_q1 = mp0[34:17]; nph = 4'd5; end
        default: begin
          res_ra = ci[@RW-1@:0]; t_we = 1'b1; t_wa = f_norm_dst + ci_t; t_wd = po; nci = ci + 1'b1;
          if (ci == ci_dim_m1) begin adv = 1'b1; nci = 0; nph = 4'd0; end
        end
      endcase
    end
    if (o_fwht) begin
      case (ph)
        4'd0: begin
          t_ra = f_fwht_base + ci_t; t_we = 1'b1; t_wa = f_fwht_base + ci_t; t_wd = po;
          nci = ci + 1'b1;
          if (ci == w_nm1) begin nph = 4'd1; nci = 0; ncj = 0; nck = 0; end
        end
        4'd1: begin
          t_ra = w_A; t_rb = w_B; t_we = 1'b1; t_wa = w_A; t_wd = po; nx0 = t_rda - t_rdb; nph = 4'd2;
        end
        default: begin
          t_we = 1'b1; t_wa = w_B; t_wd = po; nph = 4'd1; nci = ci + 1'b1;
          if (ci == @ROT//2-1@) begin
            nci = 0; ncj = cj + 1'b1;
            if (cj == @ROT_L-1@) begin
              ncj = 0; nck = ck + 1'b1;
              if (ck + 1'b1 == f_fwht_nblk) begin adv = 1'b1; nph = 4'd0; nck = 0; end
            end
          end
        end
      endcase
    end
    if (o_quant) begin
      t_ra = f_quant_src + ci_t;
      if (ph == 4'd0 && f_quant_dyn) begin                   // dynamic: max |T| over the vector into acc
        nacc = (ci == 0 || q_abs > acc) ? q_abs : acc; nci = ci + 1'b1;
        if (ci == f_quant_n - 1'b1) begin nci = 0; nph = 4'd1; end
      end else if (ph == 4'd1) nph = 4'd2;                    // shift = max(sh, bitlen(max) - 7) -> xsh
      else begin                                              // XQ = sat127(round(T >> shift))
        xq_we = 1'b1; xq_wa = ci[@XA-1@:0]; xq_wd = po[7:0]; nci = ci + 1'b1;
        if (ci == f_quant_n - 1'b1) begin adv = 1'b1; nci = 0; nph = 4'd0; end
      end
    end
    if (o_rope) begin
      t_ra = f_rope_src + {ci_t[@TA-2@:0], 1'b0}; t_rb = f_rope_src + {ci_t[@TA-2@:0], 1'b0} + 1'b1;
@ROPE_NS@
    end
    if (o_attn) begin
      case (ph)
        4'd0: begin nci = 0; ncj = 0; nacc = 0; nx1 = {1'b1, {(@TB-1@){1'b0}}, 1'b1}; nab = f_attn_kbase; nph = 4'd1; end
        4'd1: begin                                     // q . k_t, head_dim MACs
          t_ra = f_attn_qaddr + cj; kc_ra = a_kv;
          nacc = acc_sum; ncj = cj + 1'b1;
          if (cj == @HD-1@) begin nph = 4'd2; ncj = 0; end
        end
        4'd2: begin                                     // scale to log2 units, store, running max
          t_we = 1'b1; t_wa = f_attn_saddr + ci_t; t_wd = po;
          if (po > x1) nx1 = po;
          nci = ci + 1'b1; nph = 4'd1; nab = ab + @KVDIM@;
          if (ci == a_pos) begin nci = 0; nph = 4'd3; nacc = 0; end
        end
        4'd3: begin                                     // exp2(z - zmax), sum
          t_ra = f_attn_saddr + ci_t; t_we = 1'b1; t_wa = f_attn_saddr + ci_t;
          t_wd = {{(@TB-16@){1'b0}}, sh_out[15:0]};
          nacc = acc + {{(@ACCW-16@){1'b0}}, sh_out[15:0]}; nci = ci + 1'b1;
          if (ci == a_pos) begin nci = 0; nph = 4'd4; end
        end
        4'd4: begin nr_e = ee; nr_mt = sh_out[17:0]; nph = 4'd5; end
        4'd5: begin nr_q0 = {1'b0, recip_d}; nr_u = mp0[32:16]; nph = 4'd6; end
        4'd6: begin nr_q1 = mp0[33:16]; nph = 4'd7; end
        4'd7: begin                                     // p8 = p * 255 / sum
          t_ra = f_attn_saddr + ci_t; t_we = 1'b1; t_wa = f_attn_saddr + ci_t; t_wd = {{(@TB-PB@){1'b0}}, po[@PB-1@:0]};
          nci = ci + 1'b1;
          if (ci == a_pos) begin nci = 0; nph = 4'd8; ncj = 0; nacc = 0; nab = f_attn_kbase; end
        end
        4'd8: begin                                     // O_j = sum_t p8_t v_tj
          t_ra = f_attn_saddr + ci_t; vc_ra = a_kv; nacc = acc_sum; nci = ci + 1'b1; nab = ab + @KVDIM@;
          if (ci == a_pos) begin nci = 0; nph = 4'd9; end
        end
        default: begin
          t_we = 1'b1; t_wa = f_attn_oaddr + cj_t; t_wd = po; nacc = 0; ncj = cj + 1'b1; nph = 4'd8;
          nab = f_attn_kbase;
          if (cj == @HD-1@) begin adv = 1'b1; nph = 4'd0; ncj = 0; end
        end
      endcase
    end
    if (o_silu) begin
      t_ra = f_silu_h1 + ci_t; t_rb = f_silu_h3 + ci_t;
      if (ph == 4'd0 && f_silu_dyn) begin                    // dynamic: max |silu * h3| into acc
        nacc = (ci == 0 || g_abs > acc) ? g_abs : acc; nci = ci + 1'b1;
        if (ci == f_silu_nvalid - 1'b1) begin nci = 0; nph = 4'd1; end
      end else if (ph == 4'd1) nph = 4'd2;                    // shift = max(shg, bitlen(max) - gt) -> esh
      else begin
        t_we = 1'b1; t_wa = f_silu_dst + ci_t; t_wd = (ci < f_silu_nvalid) ? po : 0;
        nci = ci + 1'b1;
        if (ci == f_silu_ntotal - 1'b1) begin adv = 1'b1; nci = 0; nph = 4'd0; end
      end
    end
    if (o_add) begin
      res_ra = ci[@RW-1@:0]; t_ra = f_add_src + ci_t; res_we = 1'b1; res_wa = ci[@RW-1@:0]; res_wd = po[@RB-1@:0];
      nci = ci + 1'b1;
      if (ci == ci_dim_m1) begin adv = 1'b1; nci = 0; end
    end
  end
  always @(posedge clk) begin
    if (!run) begin ph <= 4'd0; ci <= 0; cj <= 0; ck <= 0; end
    else begin ph <= nph; ci <= nci; cj <= ncj; ck <= nck; end
    if (o_quant && ph == 4'd1) qs <= q_dsh;
    if (o_quant && q_last) begin xsh <= ((ph == 4'd0) ? {1'b0, f_quant_sh} : qs) + esh; esh <= 6'd0; end
    if (o_silu && ph == 4'd0 && !f_silu_dyn) esh <= {1'b0, f_silu_shg};
    if (o_silu && ph == 4'd1) esh <= g_dsh;
    acc <= nacc; x0 <= nx0; x1 <= nx1; r_e <= nr_e; r_mt <= nr_mt; r_q0 <= nr_q0; r_u <= nr_u; r_q1 <= nr_q1; ab <= nab;
  end
endmodule
"""

# RoPE variants ------------------------------------------------------------------------------------------------
ROPE_MUL_2 = """      case (ph)
        4'd0: begin ma0 = t_rda; mb0 = cos_v; ma1 = t_rdb; mb1 = sin_v; end
        default: begin ma0 = x0; mb0 = sin_v; ma1 = x1; mb1 = cos_v; end
      endcase"""
ROPE_PIN_2 = """      psh = 6'd14 + {1'b0, f_rope_sh}; plsel = @LS_127@;
      pin = (ph == 4'd0) ? (mp0 - mp1) : (mp0 + mp1);"""
ROPE_MUL_1 = """      case (ph)
        4'd0: begin ma0 = t_rda; mb0 = cos_v; acc_clr = 1'b1; end
        4'd1: begin ma0 = x1; mb0 = sin_v; acc_sub = 1'b1; end
        4'd2: begin ma0 = x0; mb0 = sin_v; acc_clr = 1'b1; end
        default: begin ma0 = x1; mb0 = cos_v; end
      endcase"""
ROPE_PIN_1 = """      psh = 6'd14 + {1'b0, f_rope_sh}; plsel = @LS_127@;
      pin = acc_sum;"""

ROPE_NS_2 = """      case (ph)
        4'd0: begin
          nx0 = t_rda; nx1 = t_rdb; nph = 4'd1;
          if (f_rope_dsel == 1'b0) begin t_we = 1'b1; t_wa = p_ta; t_wd = po; end
          else begin kc_we = 1'b1; kc_wa = p_kv; kc_wd = po[7:0]; end
        end
        default: begin
          nph = 4'd0; nci = ci + 1'b1; ncj = (cj == @HP-1@) ? 0 : cj + 1'b1;
          if (f_rope_dsel == 1'b0) begin t_we = 1'b1; t_wa = p_ta + 1'b1; t_wd = po; end
          else begin kc_we = 1'b1; kc_wa = p_kv + 1'b1; kc_wd = po[7:0]; end
          if (ci == f_rope_npairs - 1'b1) begin adv = 1'b1; nci = 0; ncj = 0; end
        end
      endcase"""
ROPE_NS_1 = """      case (ph)
        4'd0: begin nacc = acc_sum; nx0 = t_rda; nx1 = t_rdb; nph = 4'd1; end
        4'd1: begin
          nph = 4'd2;
          if (f_rope_dsel == 1'b0) begin t_we = 1'b1; t_wa = p_ta; t_wd = po; end
          else begin kc_we = 1'b1; kc_wa = p_kv; kc_wd = po[7:0]; end
        end
        4'd2: begin nacc = acc_sum; nph = 4'd3; end
        default: begin
          nph = 4'd0; nci = ci + 1'b1; ncj = (cj == @HP-1@) ? 0 : cj + 1'b1;
          if (f_rope_dsel == 1'b0) begin t_we = 1'b1; t_wa = p_ta + 1'b1; t_wd = po; end
          else begin kc_we = 1'b1; kc_wa = p_kv + 1'b1; kc_wd = po[7:0]; end
          if (ci == f_rope_npairs - 1'b1) begin adv = 1'b1; nci = 0; ncj = 0; end
        end
      endcase"""


# ------------------------------------------------------------------------------------------------ top
TOP = """
module ot_core (input clk, input rst, input start, input [@TW-1@:0] token_in, input [@PW-1@:0] pos_in,
  output done, output [@TW-1@:0] token_out
`ifdef OT_DEBUG
  , input dbg_step, input dbg_go, output dbg_wait, output [@PCW-1@:0] dbg_pc,
  input [2:0] dbg_sel, input [23:0] dbg_addr, output reg [31:0] dbg_data
`endif
  );
  wire [@TW-1@:0] tok, best_idx;
  wire [@PW-1@:0] pos;
  wire [@EMA-1@:0] tokd;
  wire [@KVA-1@:0] posk;
  wire [@CSA-1@:0] poscs;
  wire run, adv_mv, adv_vu;
  wire [3:0] op;
  wire [@UW-1@:0] ir;
  wire [@PCW-1@:0] pc;
`ifndef OT_DEBUG
  wire dbg_step = 1'b0, dbg_go = 1'b0, dbg_wait;
`endif
  ot_seq u_seq (.clk(clk), .rst(rst), .start(start), .token_in(token_in), .pos_in(pos_in), .adv(adv_mv | adv_vu),
                .best_idx(best_idx), .dbg_step(dbg_step), .dbg_go(dbg_go), .tok(tok), .pos(pos), .tokd(tokd),
                .posk(posk), .poscs(poscs), .run(run),
                .done(done), .token_out(token_out), .op(op), .ir(ir), .pc(pc), .dbg_wait(dbg_wait));
  // RAM ports
  wire res_we, vu_t_we, mv_t_we, xq_we, kc_we, mv_vc_we;
  wire [@RW-1@:0] res_wa, res_ra; wire [@RB-1@:0] res_wd; wire signed [@RB-1@:0] res_rd;
  wire [@TA-1@:0] vu_t_wa, mv_t_wa, t_ra, t_rb; wire signed [@TB-1@:0] vu_t_wd, mv_t_wd, t_rda, t_rdb;
  wire [@XA-1@:0] xq_wa, xq_ra_mv; wire [7:0] xq_wd; wire [@L*8-1@:0] xq_rd;
  wire [@KVA-1@:0] kc_wa, kc_ra, vc_ra, mv_vc_wa; wire [7:0] kc_wd, kc_rd, mv_vc_wd, vc_rd;
  wire t_we = vu_t_we | mv_t_we;
  wire [@TA-1@:0] t_wa = mv_t_we ? mv_t_wa : vu_t_wa;
  wire signed [@TB-1@:0] t_wd = mv_t_we ? mv_t_wd : vu_t_wd;
  wire [@RW-1@:0] res_da; wire [@RB-1@:0] res_dd; wire [@TA-1@:0] t_da; wire [@TB-1@:0] t_dd;
  wire [@XA-1@:0] xq_da; wire [7:0] xq_dd;
  wire [@KVA-1@:0] kv_da; wire [7:0] kc_dd, vc_dd;
`ifdef OT_DEBUG
  wire lg_we; wire [@TW-1@:0] lg_wa; wire [31:0] lg_wd, lg_dd;
  ot_ram_lg u_lg (.clk(clk), .we(lg_we), .wa(lg_wa), .wd(lg_wd), .ra({@TW@{1'b0}}), .rd(), .da(dbg_addr[@TW-1@:0]), .dd(lg_dd));
  assign res_da = dbg_addr[@RW-1@:0]; assign t_da = dbg_addr[@TA-1@:0]; assign xq_da = dbg_addr[@XA-1@:0]; assign kv_da = dbg_addr[@KVA-1@:0];
  always @* case (dbg_sel)
    3'd0: dbg_data = {{(32-@RB@){res_dd[@RB-1@]}}, res_dd};
    3'd1: dbg_data = {{(32-@TB@){t_dd[@TB-1@]}}, t_dd};
    3'd2: dbg_data = {24'd0, xq_dd};
    3'd3: dbg_data = {24'd0, kc_dd};
    3'd4: dbg_data = {24'd0, vc_dd};
    3'd5: dbg_data = lg_dd;
    default: dbg_data = {{(32-@PCW@){1'b0}}, pc};
  endcase
  assign dbg_pc = pc;
`else
  assign res_da = 0; assign t_da = 0; assign xq_da = 0; assign kv_da = 0;
`endif
  ot_ram_res u_res (.clk(clk), .we(res_we), .wa(res_wa), .wd(res_wd), .ra(res_ra), .rd(res_rd), .da(res_da), .dd(res_dd));
  ot_ram_t   u_t   (.clk(clk), .we(t_we), .wa(t_wa), .wd(t_wd), .raa(t_ra), .rda(t_rda), .rab(t_rb), .rdb(t_rdb),
                    .da(t_da), .dd(t_dd));
  ot_ram_xq  u_xq  (.clk(clk), .we(xq_we), .wa(xq_wa), .wd(xq_wd), .ra(xq_ra_mv), .rd(xq_rd), .da(xq_da), .dd(xq_dd));
  ot_ram_kc  u_kc  (.clk(clk), .we(kc_we), .wa(kc_wa), .wd(kc_wd), .ra(kc_ra), .rd(kc_rd), .da(kv_da), .dd(kc_dd));
  ot_ram_vc  u_vc  (.clk(clk), .we(mv_vc_we), .wa(mv_vc_wa), .wd(mv_vc_wd), .ra(vc_ra), .rd(vc_rd), .da(kv_da), .dd(vc_dd));
  wire [5:0] xsh;
  ot_mv u_mv (.clk(clk), .run(run), .op(op), .ir(ir), .posk(posk), .xsh(xsh), .adv(adv_mv), .xq_ra(xq_ra_mv), .xq_rd(xq_rd),
              .t_we(mv_t_we), .t_wa(mv_t_wa), .t_wd(mv_t_wd), .vc_we(mv_vc_we), .vc_wa(mv_vc_wa), .vc_wd(mv_vc_wd),
              .best_idx(best_idx)
`ifdef OT_DEBUG
              , .lg_we(lg_we), .lg_wa(lg_wa), .lg_wd(lg_wd)
`endif
              );
  ot_vu u_vu (.clk(clk), .run(run), .op(op), .ir(ir), .pos(pos), .tokd(tokd), .posk(posk), .poscs(poscs), .tok(tok),
              .adv(adv_vu),
              .res_we(res_we), .res_wa(res_wa), .res_wd(res_wd), .res_ra(res_ra), .res_rd(res_rd),
              .t_we(vu_t_we), .t_wa(vu_t_wa), .t_wd(vu_t_wd), .t_ra(t_ra), .t_rb(t_rb), .t_rda(t_rda), .t_rdb(t_rdb),
              .xq_we(xq_we), .xq_wa(xq_wa), .xq_wd(xq_wd), .kc_we(kc_we), .kc_wa(kc_wa), .kc_wd(kc_wd),
              .kc_ra(kc_ra), .kc_rd(kc_rd), .vc_ra(vc_ra), .vc_rd(vc_rd), .xsh(xsh));
endmodule
"""

# ROM name -> hierarchical instance path inside ot_core (used by the simulation harness for run-time loading)
ROM_PATH = {"ucode": "u_seq.u_ucode", "scale": "u_mv.u_scale", "emb": "u_vu.u_emb", "embm": "u_vu.u_embm",
            "sign": "u_vu.u_sign", "cossin": "u_vu.u_cs", "exp2": "u_vu.u_exp2", "recip": "u_vu.u_recip",
            "rsqrt": "u_vu.u_rsqrt", "silu": "u_vu.u_silu"}


def vu_widths(lay: Layout, nsh_acc_extra=0):
    """Datapath widths of the vector unit derived from the layout."""
    hd, ctx = lay.hd, lay.ctx
    # NORM sum of squares (unsigned, but the accumulator is signed): 2(res_bits-1) + clog2(dim) + 2 bits
    acc_norm = 2 * (lay.res_bits - 1) + clog2(lay.dim) + 2
    acc_qk = 14 + clog2(hd) + 2                      # q.k (int8 x int8)
    acc_sum = 15 + clog2(ctx + 1) + 2                # softmax sum of 16-bit exp2 values
    pb = getattr(lay, "pbits", 8)
    acc_pv = pb + 7 + clog2(ctx + 1) + 2             # sum p * v
    acc_gate = lay.t_bits + 18                        # |silu * h3| (dynamic SILU shift)
    accw = max(acc_norm, acc_qk, acc_sum, acc_pv, acc_gate, 26)
    maw = max(26, lay.t_bits + 2, lay.res_bits + 1, 17 + pb)
    mbw = max(20, lay.t_bits)
    pw = maw + mbw
    pnw = max(pw + 1, accw + 1, lay.t_bits + 2)
    shw = max(pnw + 1, accw + 17)
    return dict(ACCW=accw, MAW=maw, MBW=mbw, PNW=pnw, SHW=shw)


def generate(prog: Program, out_dir, L=4, F=16, nmul=1):
    """Write the RTL + ROM images into out_dir. Returns a dict of design metadata (sizes, bit counts)."""
    assert nmul in (1, 2)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg, ctx, lay = prog.cfg, prog.params["ctx"], prog.lay
    assert L & (L - 1) == 0 and L <= lay.rot, "lane count must be a power of two no larger than the rotation block"
    assert lay.hd % 2 == 0 and lay.rot >= 4
    code = prog.qm.code
    kv_depth = lay.kv_depth
    roms = prog.rom_images(L, F)
    rom_v, meta_roms = [], {}
    for name, r in roms.items():
        words, width = r["words"], r["width"]
        hexf = f"rom_{name}.hex"
        digits = (width + 3) // 4
        with open(out / hexf, "w") as fh:                 # chunked: ROMs can have tens of millions of words
            for i in range(0, len(words), 1 << 20):
                fh.write("".join(format(int(w), f"0{digits}x") + "\n" for w in words[i:i + (1 << 20)]))
        write_bin(out / f"rom_{name}.bin", words, width)
        rom_v.append(gen_rom(name, width, len(words), hexf))
        meta_roms[name] = dict(width=width, depth=len(words), bits=width * len(words))
    accw_mv = max(28, clog2(31 * 127 * lay.kmax) + 2)
    ram_v = [gen_ram("res", lay.res_bits, lay.dim), gen_ram("t", lay.t_bits, lay.t_depth, nread=2),
             gen_ram("xq", 8, lay.kmax, rd4=L), gen_ram("kc", 8, kv_depth), gen_ram("vc", 8, kv_depth)]
    ram_v.append("`ifdef OT_DEBUG\n" + gen_ram("lg", 32, lay.vocab) + "`endif\n")
    meta_rams = dict(res=lay.res_bits * lay.dim, t=lay.t_bits * lay.t_depth, xq=8 * lay.kmax, kc=8 * kv_depth,
                     vc=8 * kv_depth)
    (out / "ot_rom.v").write_text("// ROM modules: initialised from the compiler's hex images (blackbox in synthesis)\n"
                                  + "\n".join(rom_v))
    (out / "ot_ram.v").write_text("// storage arrays (blackbox in synthesis)\n" + "\n".join(ram_v))
    # ----- constants
    wa_bits = [clog2(len(roms[f"w{i}"]["words"])) for i in range(L)]
    n_rows = len(roms["scale"]["words"])
    pcw = clog2(len(prog.instrs) + 1)
    vw = vu_widths(lay)
    ems = lay.vocab * lay.dim
    max_cnt = max(lay.kmax, lay.ctx + 1, lay.dim, lay.q_dim // 2 + 1, lay.hid, lay.rot * (lay.kmax // lay.rot))
    ciw = max(bits_for(max_cnt) + 1, lay.PW + 1, clog2(lay.dim) + 1, clog2(lay.kmax) + 1)
    wrows = dict(lay.fields["MV"])["rows"]
    C = dict(UW=lay.UW, PCW=pcw, TW=lay.TW, PW=lay.PW, TA=lay.TA, TB=lay.t_bits, RB=lay.res_bits,
             RW=clog2(lay.dim), XA=clog2(lay.kmax), KVA=lay.KVA, EMA=clog2(ems), CSA=clog2(ctx * lay.hd // 2),
             SGA=clog2(lay.n_signs), L=L, LOGL=int(math.log2(L)), RWB=clog2(n_rows), WROWS=wrows,
             CNTW=bits_for(lay.kmax // L + 2), ACCMV=accw_mv, PRW=max(56, accw_mv + 22),
             CIW=ciw, CJW=bits_for(max(lay.hd, lay.rot.bit_length(), 4)), CKW=bits_for(lay.kmax // lay.rot),
             DIM=lay.dim, HD=lay.hd, HP=lay.hd // 2, KVDIM=lay.kv_dim, ROT=lay.rot, ROT_L=lay.rot.bit_length() - 1,
             NSH=lay.nsh, NMUL=nmul, OW=max(lay.t_bits, lay.res_bits), PB=getattr(lay, "pbits", 8),
             LS_T=LS_T, LS_RES=LS_RES, LS_127=LS_127, LS_255=LS_255,
             SH_POST=SH_POST, SH_NORM=SH_NORM, SH_EXP2=SH_EXP2, **vw, **{o: OPCODE[o] for o in OPCODE})
    mul = {"MUL_TOKD": cmul("tok_x", lay.dim, C["EMA"]), "MUL_POSK": cmul("pos_k", lay.kv_dim, C["KVA"]),
           "MUL_POSCS": cmul("pos_c", lay.hd // 2, C["CSA"])}
    ex = lambda t: expand(sub(t, **mul), C)
    ptrs = "\n".join(f"  reg [{wa_bits[i] - 1}:0] wp{i};\n  wire [{F - 1}:0] wd{i};\n"
                     f"  ot_rom_w{i} u_w{i} (.a(wp{i}), .d(wd{i}));" for i in range(L))
    ptrupd = "  always @(posedge clk) begin\n" + "\n".join(
        f"    if (clr_ptr) wp{i} <= 0; else if (fetch[{i}]) wp{i} <= wp{i} + 1'b1;" for i in range(L)) + "\n  end"
    inwords = "{" + ", ".join(f"wd{i}" for i in range(L - 1, -1, -1)) + "}"
    mv_txt = ex(MV.replace("@FIELDS@", field_wires(lay, "MV", "f_mv")).replace("@PTRS@", ptrs)
                .replace("@PTRUPD@", ptrupd).replace("@INWORDS@", inwords))
    vu_fields = "\n".join(field_wires(lay, op, f"f_{op.lower()}")
                          for op in ("EMBED", "NORM", "FWHT", "QUANT", "ROPE", "ATTN", "SILU", "ADD"))
    mp1 = ("  wire signed [@MAW+MBW-1@:0] mp1 = ma1 * mb1;" if nmul == 2
           else "  wire signed [@MAW+MBW-1@:0] mp1 = 0;")
    vu = (VU.replace("@FIELDS@", vu_fields).replace("@MP1@", mp1)
          .replace("@ROPE_MUL@", ROPE_MUL_2 if nmul == 2 else ROPE_MUL_1)
          .replace("@ROPE_PIN@", ROPE_PIN_2 if nmul == 2 else ROPE_PIN_1)
          .replace("@ROPE_NS@", ROPE_NS_2 if nmul == 2 else ROPE_NS_1))
    vu_txt = ex(vu)
    lane = lanes.gen_ecsq_lane(L, code, F, acc_w=accw_mv)
    (out / "ot_core.v").write_text("// generated by opentalas.transformer.rtl\n" + lane.verilog + "\n" + ex(SEQ) + mv_txt
                                   + vu_txt + ex(TOP))
    roms_path = dict(ROM_PATH)
    for i in range(L):
        roms_path[f"w{i}"] = f"u_mv.u_w{i}"
    meta = dict(L=L, F=F, ctx=ctx, UW=lay.UW, n_instr=len(prog.instrs), roms=meta_roms, rams=meta_rams,
                n_rows=n_rows, payload_bits=[roms[f"w{i}"].get("payload_bits") for i in range(L)],
                kv_depth=kv_depth, KVA=lay.KVA, pcw=pcw, files=["ot_core.v", "ot_rom.v", "ot_ram.v"], nmul=nmul,
                n_layers=lay.nl, vocab=lay.vocab, dim=lay.dim, kmax=lay.kmax, t_depth=lay.t_depth, kv_dim=lay.kv_dim,
                res_bits=lay.res_bits, t_bits=lay.t_bits, rom_path=roms_path, widths=C)
    return meta
