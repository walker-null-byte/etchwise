"""Verilog-2005 generator for ``ot_core``: a small sequential transformer decode processor.

Modules (files written to the build dir)
  ot_core.v : ot_core (top: RAM instances, interconnect, debug mux), ot_seq (sequencer + microcode ROM),
              ot_mv (matvec engine: L ECSQ lanes from arch/lanes.py + stream pointers + row requant),
              ot_vu (vector unit: EMBED NORM FWHT QUANT ROPE ATTN SILU ADD), ot_ecsq_lane / ot_huffdec (lanes.py)
  ot_rom.v  : constant tables, one module per ROM, initialised with $readmemh (blackbox for synthesis: attribute ot_rom)
  ot_ram.v  : storage arrays (RES, T, XQ, KC, VC [, LG debug]) (blackbox for synthesis: attribute ot_ram)
  *.hex     : ROM images emitted by the compiler (microcode, weight bitstreams, scales, LUTs, ...)
Compile with ``-DOT_DEBUG`` to get the debug read port / single-step mode used by the testbench.
"""
from __future__ import annotations

import math
from pathlib import Path

from ..arch import lanes
from . import luts
from .golden import T_BITS, RES_BITS
from .program import (OPCODE, FIELDS, OP_BITS, UW, T_DEPTH, XQ_DEPTH, Program)

TW = T_BITS
TA = 10
TLIM = (1 << (TW - 1)) - 1


def clog2(n):
    return max(1, math.ceil(math.log2(n)))


def sub(text, **kw):
    for k, v in kw.items():
        text = text.replace(f"@{k}@", str(v))
    return text


def field_wires(op, prefix="f"):
    lines, pos = [], OP_BITS
    for name, w in FIELDS[op]:
        lines.append(f"  wire [{w - 1}:0] {prefix}_{name} = ir[{pos + w - 1}:{pos}];")
        pos += w
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------ ROM / RAM
def gen_rom(name, width, depth, hexfile):
    """Constant table. The array is padded to 2^aw words (zeros) so that any address an idle unit presents is legal."""
    aw = clog2(depth)
    return (f"(* ot_rom *) module ot_rom_{name} (input [{aw - 1}:0] a, output [{width - 1}:0] d);\n"
            f"  reg [{width - 1}:0] mem [0:{(1 << aw) - 1}];   // {depth} used words\n"
            f"  initial $readmemh(\"{hexfile}\", mem);\n"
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
module ot_seq (input clk, input rst, input start, input [8:0] token_in, input [8:0] pos_in, input adv,
  input [8:0] best_idx, input dbg_step, input dbg_go,
  output reg [8:0] tok, output reg [8:0] pos, output run, output reg done, output reg [8:0] token_out,
  output [3:0] op, output [@UW-1@:0] ir, output reg [@PCW-1@:0] pc, output dbg_wait);
  ot_rom_ucode u_ucode (.a(pc), .d(ir));
  assign op = ir[3:0];
  reg [1:0] st;                      // 0 idle (or done), 1 run, 2 wait for debug go
  assign run = (st == 2'd1);
  assign dbg_wait = (st == 2'd2);
  always @(posedge clk) begin
    if (rst) begin st <= 2'd0; done <= 1'b0; pc <= 0; token_out <= 9'd0; tok <= 9'd0; pos <= 9'd0; end
    else case (st)
      2'd0: if (start) begin tok <= token_in; pos <= pos_in; pc <= 0; st <= 2'd1; done <= 1'b0; end
      2'd1: if (op == 4'd@HALT@) begin done <= 1'b1; token_out <= best_idx; st <= 2'd0; end
            else if (adv) begin pc <= pc + 1'b1; if (dbg_step) st <= 2'd2; end
      default: if (dbg_go) st <= 2'd1;
    endcase
  end
endmodule
"""

# ------------------------------------------------------------------------------------------------ matvec engine
MV = """
module ot_mv (input clk, input run, input [3:0] op, input [@UW-1@:0] ir, input [8:0] pos,
  output reg adv,
  output [7:0] xq_ra, input [@L*8-1@:0] xq_rd,
  output reg t_we, output reg [9:0] t_wa, output reg signed [19:0] t_wd,
  output reg vc_we, output reg [@KVA-1@:0] vc_wa, output reg [7:0] vc_wd,
  output reg [8:0] best_idx
`ifdef OT_DEBUG
  , output reg lg_we, output [8:0] lg_wa, output [31:0] lg_wd
`endif
  );
@FIELDS@
  reg [1:0] ph;                       // RESET: 0 clear, 1-2 load;  MV: 0 run row, 1 finish row
  reg [9:0] row;                      // output row within the op
  reg [7:0] cnt;                      // cycle within the row
  reg [@RWB-1@:0] rowctr;             // global row counter -> scale ROM address (fixed order, reset per token)
  reg signed [31:0] best_val;
  wire is_rst = run && op == 4'd@RESET@;
  wire is_mv  = run && op == 4'd@MV@;
  wire [7:0] nk = f_mv_K >> @LOGL@;
  wire lane_load = is_rst && ph != 2'd0;
  wire lane_en   = is_mv && ph == 2'd0 && cnt < nk;
  wire lane_mac  = is_mv && ph == 2'd0 && cnt != 8'd0;
  wire lane_clr  = is_mv && ph == 2'd0 && cnt == 8'd1;
  wire [7:0] cm1 = cnt - 8'd1;
  assign xq_ra = cm1 << @LOGL@;
  wire clr_ptr = is_rst && ph == 2'd0;
@PTRS@
  wire [@L-1@:0] fetch;
  wire signed [27:0] acc;
  ot_ecsq_lane u_lane (.clk(clk), .load(lane_load), .en(lane_en), .mac_en(lane_mac), .acc_clr(lane_clr),
                       .in_words(@INWORDS@), .x(xq_rd), .fetch(fetch), .acc(acc));
@PTRUPD@
  wire [7:0] sbyte;
  ot_rom_scale u_scale (.a(rowctr), .d(sbyte));
  wire [3:0] se = sbyte[6:3];
  wire [3:0] m4 = {se != 4'd0, sbyte[2:0]};
  wire [6:0] she = (se == 4'd0) ? 7'd0 : {3'd0, se} - 7'd1;
  wire [6:0] rs = {1'b0, f_mv_SH} - she;                         // right shift >= 1
  wire signed [55:0] prod = $signed(acc) * $signed({1'b0, m4}) * $signed({1'b0, f_mv_Mt});
  wire signed [55:0] yr = (prod + (56'sd1 <<< (rs - 7'd1))) >>> rs;
  wire signed [55:0] lim = (56'sd1 <<< (f_mv_ob - 6'd1)) - 56'sd1;
  wire signed [55:0] yc = (yr > lim) ? lim : (yr < -lim) ? -lim : yr;
  wire fin = is_mv && ph == 2'd1;
  wire last_row = (row == f_mv_rows - 10'd1);
  wire [@KVA-1@:0] vpos = {pos, 5'b0};
`ifdef OT_DEBUG
  assign lg_wa = row[8:0];
  assign lg_wd = yc[31:0];
`endif
  always @* begin
    adv = 1'b0; t_we = 1'b0; t_wa = 10'd0; t_wd = 20'sd0; vc_we = 1'b0; vc_wa = 0; vc_wd = 8'd0;
`ifdef OT_DEBUG
    lg_we = 1'b0;
`endif
    if (is_rst && ph == 2'd2) adv = 1'b1;
    if (fin) begin
      if (f_mv_dsel == 2'd0) begin t_we = 1'b1; t_wa = f_mv_dbase[9:0] + row; t_wd = yc[19:0]; end
      if (f_mv_dsel == 2'd1) begin vc_we = 1'b1; vc_wa = f_mv_dbase + vpos + row; vc_wd = yc[7:0]; end
`ifdef OT_DEBUG
      if (f_mv_dsel == 2'd2) lg_we = 1'b1;
`endif
      if (last_row) adv = 1'b1;
    end
  end
  always @(posedge clk) begin
    if (!run) begin ph <= 2'd0; row <= 10'd0; cnt <= 8'd0; end
    else if (is_rst) begin
      if (ph == 2'd0) begin rowctr <= 0; best_val <= -32'sd2147483647; best_idx <= 9'd0; end
      ph <= (ph == 2'd2) ? 2'd0 : ph + 2'd1;
    end else if (is_mv) begin
      if (ph == 2'd0) begin
        cnt <= cnt + 8'd1;
        if (cnt == nk) begin ph <= 2'd1; cnt <= 8'd0; end
      end else begin
        rowctr <= rowctr + 1'b1;
        if (f_mv_dsel == 2'd2 && yc > best_val) begin best_val <= yc[31:0]; best_idx <= row[8:0]; end
        if (last_row) begin row <= 10'd0; ph <= 2'd0; cnt <= 8'd0; end
        else begin row <= row + 10'd1; ph <= 2'd0; cnt <= 8'd0; end
      end
    end
  end
endmodule
"""

# ------------------------------------------------------------------------------------------------ vector unit
VU = """
module ot_vu (input clk, input run, input [3:0] op, input [@UW-1@:0] ir, input [8:0] tok, input [8:0] pos,
  output reg adv,
  output reg res_we, output reg [5:0] res_wa, output reg [15:0] res_wd, output reg [5:0] res_ra,
  input signed [15:0] res_rd,
  output reg t_we, output reg [9:0] t_wa, output reg signed [19:0] t_wd,
  output reg [9:0] t_ra, output reg [9:0] t_rb, input signed [19:0] t_rda, input signed [19:0] t_rdb,
  output reg xq_we, output reg [7:0] xq_wa, output reg [7:0] xq_wd,
  output reg kc_we, output reg [@KVA-1@:0] kc_wa, output reg [7:0] kc_wd,
  output reg [@KVA-1@:0] kc_ra, input signed [7:0] kc_rd,
  output reg [@KVA-1@:0] vc_ra, input signed [7:0] vc_rd);
@FIELDS@
  // ---------------------------------------------------------------- state
  reg [3:0] ph;
  reg [15:0] ci;                      // generic loop counter (element / row / pair / position)
  reg [7:0] cj;                       // second counter (stage / head element)
  reg [1:0] ck;                       // FWHT block
  reg signed [39:0] acc;
  reg signed [20:0] x0, x1;
  reg [5:0] r_e;
  reg [17:0] r_mt;
  reg [16:0] r_q0, r_u;
  reg [17:0] r_q1;
  // ---------------------------------------------------------------- ROMs
  wire [14:0] emb_a = {tok, ci[5:0]};
  wire signed [7:0] emb_d;
  wire [15:0] embm_d;
  wire [12:0] sign_a = f_fwht_sbase + ci[12:0];
  wire sign_d;
  wire [@CSA-1@:0] cs_a = {pos[@PB-1@:0], ci[1:0]};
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

  // ---------------------------------------------------------------- shared datapath wires
  // EMBED
  wire signed [31:0] e_prod = emb_d * $signed({1'b0, embm_d});
  wire signed [31:0] e_y = (e_prod + (32'sd1 <<< (f_embed_SH - 5'd1))) >>> f_embed_SH;
  wire signed [15:0] e_s = (e_y > 32'sd32767) ? 16'sd32767 : (e_y < -32'sd32767) ? -16'sd32767 : e_y[15:0];
  // NORM
  wire signed [31:0] n_sq = res_rd * res_rd;
  wire [39:0] n_m = (acc[39:0] >> 6) + {24'd0, f_norm_eps};
  reg [5:0] n_e;
  integer k1, k2;
  always @* begin n_e = 6'd0; for (k1 = 0; k1 < 40; k1 = k1 + 1) if (n_m[k1]) n_e = k1; end
  wire [5:0] n_e2 = {n_e[5:1], 1'b0};
  wire [63:0] n_msh = (n_e2 >= 6'd16) ? ({24'd0, n_m} >> (n_e2 - 6'd16)) : ({24'd0, n_m} << (6'd16 - n_e2));
  wire [33:0] n_r0sq_f = rsqrt_d * rsqrt_d;
  wire [34:0] n_u_f = r_mt * r_u;
  wire [35:0] n_r1_f = r_q0 * (19'd196608 - {2'd0, r_u});
  wire [5:0] n_s = 6'd9 + {1'b0, r_e[5:1]};
  wire signed [18:0] n_r1s = {1'b0, r_q1};
  wire signed [39:0] n_prod = res_rd * n_r1s;
  wire signed [39:0] n_y = (n_prod + (40'sd1 <<< (n_s - 6'd1))) >>> n_s;
  wire signed [19:0] n_ys = (n_y > 40'sd@TLIM@) ? 20'sd@TLIM@ : (n_y < -40'sd@TLIM@) ? -20'sd@TLIM@ : n_y[19:0];
  // FWHT
  wire [4:0] w_k = ci[4:0];
  wire [2:0] w_s = cj[2:0];
  wire [9:0] w_lo = w_k & ((10'd1 << w_s) - 10'd1);
  wire [9:0] w_hi = (w_k >> w_s) << (w_s + 3'd1);
  wire [9:0] w_A = f_fwht_base + {ck, 6'd0} + w_hi + w_lo;
  wire [9:0] w_B = w_A + (10'd1 << w_s);
  wire signed [20:0] w_sum = t_rda + t_rdb;
  wire signed [20:0] w_dif = t_rda - t_rdb;
  wire signed [19:0] w_sums = (w_sum > 21'sd@TLIM@) ? 20'sd@TLIM@ : (w_sum < -21'sd@TLIM@) ? -20'sd@TLIM@ : w_sum[19:0];
  wire signed [19:0] w_difs = (w_dif > 21'sd@TLIM@) ? 20'sd@TLIM@ : (w_dif < -21'sd@TLIM@) ? -20'sd@TLIM@ : w_dif[19:0];
  wire signed [19:0] w_x0s = (x0 > 21'sd@TLIM@) ? 20'sd@TLIM@ : (x0 < -21'sd@TLIM@) ? -20'sd@TLIM@ : x0[19:0];
  wire signed [19:0] w_sg = sign_d ? -t_rda : t_rda;
  wire [8:0] w_nm1 = {f_fwht_nblk, 6'd0} - 9'd1;
  // QUANT
  wire signed [20:0] q_rnd = (21'sd1 <<< f_quant_sh) >>> 1;
  wire signed [20:0] q_r = t_rda + q_rnd;
  wire signed [20:0] q_y = q_r >>> f_quant_sh;
  wire signed [7:0] q_s = (q_y > 21'sd127) ? 8'sd127 : (q_y < -21'sd127) ? -8'sd127 : q_y[7:0];
  // ROPE
  wire [5:0] p_r = 6'd14 + {1'b0, f_rope_sh};
  wire signed [39:0] p_rnd = 40'sd1 <<< (p_r - 6'd1);
  wire signed [39:0] p_y0 = (t_rda * cos_v - t_rdb * sin_v + p_rnd) >>> p_r;
  wire signed [39:0] p_y1 = (x0 * sin_v + x1 * cos_v + p_rnd) >>> p_r;
  wire signed [7:0] p_s0 = (p_y0 > 40'sd127) ? 8'sd127 : (p_y0 < -40'sd127) ? -8'sd127 : p_y0[7:0];
  wire signed [7:0] p_s1 = (p_y1 > 40'sd127) ? 8'sd127 : (p_y1 < -40'sd127) ? -8'sd127 : p_y1[7:0];
  wire [@KVA-1@:0] p_kv = f_rope_dbase + {pos, 5'b0} + {ci[@KVA-2@:0], 1'b0};
  // ATTN
  wire [@KVA-1@:0] a_kv = f_attn_kbase + {ci[8:0], 5'b0} + cj[3:0];
  wire signed [7:0] a_q = t_rda[7:0];
  wire signed [27:0] a_prod = a_q * kc_rd;
  wire signed [39:0] a_z = (acc * $signed({1'b0, f_attn_Ma}) + (40'sd1 <<< (f_attn_Sa - 6'd1))) >>> f_attn_Sa;
  wire signed [20:0] a_zs = (a_z > 40'sd@TLIM@) ? 21'sd@TLIM@ : (a_z < -40'sd@TLIM@) ? -21'sd@TLIM@ : a_z[20:0];
  wire signed [21:0] a_d = x1 - t_rda;
  wire [12:0] a_ip = a_d[20:8];
  wire [4:0] a_ips = (a_ip > 13'd31) ? 5'd31 : a_ip[4:0];
  assign exp2_a = a_d[7:0];
  wire [15:0] a_p = exp2_d >> a_ips;
  reg [4:0] a_e;
  always @* begin a_e = 5'd0; for (k2 = 0; k2 < 26; k2 = k2 + 1) if (acc[k2]) a_e = k2; end
  wire [63:0] a_msh = (a_e >= 5'd16) ? ({24'd0, acc[39:0]} >> (a_e - 5'd16)) : ({24'd0, acc[39:0]} << (5'd16 - a_e));
  wire [32:0] a_u_f = r_mt * recip_d;
  wire [35:0] a_q1_f = r_q0 * (19'd131072 - {2'b0, r_u});
  wire [40:0] a_num = t_rda[15:0] * 8'd255 * r_q1[16:0];
  wire [40:0] a_p8f = (a_num + (41'd1 << (15 + r_e))) >> (16 + r_e);
  wire [7:0] a_p8 = (a_p8f > 41'd255) ? 8'd255 : a_p8f[7:0];
  wire signed [16:0] a_pv = $signed({1'b0, t_rda[7:0]}) * vc_rd;
  wire signed [39:0] a_o = (acc + ((40'sd1 <<< f_attn_shO) >>> 1)) >>> f_attn_shO;
  wire signed [19:0] a_os = (a_o > 40'sd@TLIM@) ? 20'sd@TLIM@ : (a_o < -40'sd@TLIM@) ? -20'sd@TLIM@ : a_o[19:0];
  // SILU
  wire signed [19:0] s_h1 = t_rda;
  assign silu_a = s_h1[9:0] + 10'd512;
  wire signed [19:0] s_sa = (s_h1 >= 20'sd512) ? (s_h1 <<< 2) : (s_h1 < -20'sd512) ? 20'sd0 : silu_d;
  wire signed [47:0] s_prod = s_sa * t_rdb;
  wire signed [47:0] s_y = (s_prod + (48'sd1 <<< (f_silu_shg - 5'd1))) >>> f_silu_shg;
  wire signed [19:0] s_ys = (s_y > 48'sd@TLIM@) ? 20'sd@TLIM@ : (s_y < -48'sd@TLIM@) ? -20'sd@TLIM@ : s_y[19:0];
  // ADD
  wire signed [20:0] d_sum = res_rd + t_rda;
  wire signed [15:0] d_s = (d_sum > 21'sd32767) ? 16'sd32767 : (d_sum < -21'sd32767) ? -16'sd32767 : d_sum[15:0];

  // ---------------------------------------------------------------- next state / outputs
  reg [3:0] nph; reg [15:0] nci; reg [7:0] ncj; reg [1:0] nck;
  reg signed [39:0] nacc; reg signed [20:0] nx0, nx1;
  reg [5:0] nr_e; reg [17:0] nr_mt; reg [16:0] nr_q0, nr_u; reg [17:0] nr_q1;
  wire [8:0] a_t = ci[8:0];
  always @* begin
    adv = 1'b0;
    res_we = 1'b0; res_wa = 6'd0; res_wd = 16'd0; res_ra = 6'd0;
    t_we = 1'b0; t_wa = 10'd0; t_wd = 20'sd0; t_ra = 10'd0; t_rb = 10'd0;
    xq_we = 1'b0; xq_wa = 8'd0; xq_wd = 8'd0;
    kc_we = 1'b0; kc_wa = 0; kc_wd = 8'd0; kc_ra = 0; vc_ra = 0;
    nph = ph; nci = ci; ncj = cj; nck = ck; nacc = acc; nx0 = x0; nx1 = x1;
    nr_e = r_e; nr_mt = r_mt; nr_q0 = r_q0; nr_u = r_u; nr_q1 = r_q1;
    if (o_embed) begin
      res_we = 1'b1; res_wa = ci[5:0]; res_wd = e_s;
      nci = ci + 16'd1;
      if (ci[5:0] == 6'd63) begin adv = 1'b1; nci = 16'd0; end
    end
    if (o_norm) begin
      case (ph)
        4'd0: begin
          res_ra = ci[5:0]; nacc = (ci == 16'd0 ? 40'sd0 : acc) + n_sq; nci = ci + 16'd1;
          if (ci[5:0] == 6'd63) begin nph = 4'd1; nci = 16'd0; end
        end
        4'd1: begin nr_e = n_e2; nr_mt = n_msh[17:0]; nph = 4'd2; end
        4'd2: begin nr_q0 = rsqrt_d; nr_u = n_r0sq_f[32:16]; nph = 4'd3; end
        4'd3: begin nr_u = n_u_f[32:16]; nph = 4'd4; end
        4'd4: begin nr_q1 = n_r1_f[34:17]; nph = 4'd5; end
        default: begin
          res_ra = ci[5:0]; t_we = 1'b1; t_wa = f_norm_dst + ci[5:0]; t_wd = n_ys; nci = ci + 16'd1;
          if (ci[5:0] == 6'd63) begin adv = 1'b1; nci = 16'd0; nph = 4'd0; end
        end
      endcase
    end
    if (o_fwht) begin
      case (ph)
        4'd0: begin
          t_ra = f_fwht_base + ci[9:0]; t_we = 1'b1; t_wa = f_fwht_base + ci[9:0]; t_wd = w_sg;
          nci = ci + 16'd1;
          if (ci[8:0] == w_nm1) begin nph = 4'd1; nci = 16'd0; ncj = 8'd0; nck = 2'd0; end
        end
        4'd1: begin
          t_ra = w_A; t_rb = w_B; t_we = 1'b1; t_wa = w_A; t_wd = w_sums; nx0 = w_dif; nph = 4'd2;
        end
        default: begin
          t_we = 1'b1; t_wa = w_B; t_wd = w_x0s; nph = 4'd1; nci = ci + 16'd1;
          if (ci[4:0] == 5'd31) begin
            nci = 16'd0; ncj = cj + 8'd1;
            if (cj[2:0] == 3'd5) begin
              ncj = 8'd0; nck = ck + 2'd1;
              if (ck + 2'd1 == f_fwht_nblk) begin adv = 1'b1; nph = 4'd0; nck = 2'd0; end
            end
          end
        end
      endcase
    end
    if (o_quant) begin
      t_ra = f_quant_src + ci[9:0]; xq_we = 1'b1; xq_wa = ci[7:0]; xq_wd = q_s; nci = ci + 16'd1;
      if (ci[7:0] == f_quant_n - 8'd1) begin adv = 1'b1; nci = 16'd0; end
    end
    if (o_rope) begin
      t_ra = f_rope_src + {ci[8:0], 1'b0}; t_rb = f_rope_src + {ci[8:0], 1'b0} + 10'd1;
      if (ph == 4'd0) begin
        nx0 = t_rda; nx1 = t_rdb; nph = 4'd1;
        if (f_rope_dsel == 1'b0) begin t_we = 1'b1; t_wa = f_rope_dbase[9:0] + {ci[8:0], 1'b0}; t_wd = p_s0; end
        else begin kc_we = 1'b1; kc_wa = p_kv; kc_wd = p_s0; end
      end else begin
        nph = 4'd0; nci = ci + 16'd1;
        if (f_rope_dsel == 1'b0) begin t_we = 1'b1; t_wa = f_rope_dbase[9:0] + {ci[8:0], 1'b0} + 10'd1; t_wd = p_s1; end
        else begin kc_we = 1'b1; kc_wa = p_kv + 1'b1; kc_wd = p_s1; end
        if (ci[5:0] == f_rope_npairs - 6'd1) begin adv = 1'b1; nci = 16'd0; end
      end
    end
    if (o_attn) begin
      case (ph)
        4'd0: begin nci = 16'd0; ncj = 8'd0; nacc = 40'sd0; nx1 = -21'sd1048575; nph = 4'd1; end
        4'd1: begin                                     // q . k_t, 8 MACs
          t_ra = f_attn_qaddr + cj[3:0]; kc_ra = a_kv;
          nacc = (cj == 8'd0 ? 40'sd0 : acc) + a_prod; ncj = cj + 8'd1;
          if (cj == 8'd7) begin nph = 4'd2; ncj = 8'd0; end
        end
        4'd2: begin                                     // scale to log2 units, store, running max
          t_we = 1'b1; t_wa = f_attn_saddr + ci[9:0]; t_wd = a_zs[19:0];
          if (a_zs > x1) nx1 = a_zs;
          nci = ci + 16'd1; nph = 4'd1;
          if (ci[8:0] == pos) begin nci = 16'd0; nph = 4'd3; nacc = 40'sd0; end
        end
        4'd3: begin                                     // exp2(z - zmax), sum
          t_ra = f_attn_saddr + ci[9:0]; t_we = 1'b1; t_wa = f_attn_saddr + ci[9:0]; t_wd = {4'd0, a_p};
          nacc = acc + {24'd0, a_p}; nci = ci + 16'd1;
          if (ci[8:0] == pos) begin nci = 16'd0; nph = 4'd4; end
        end
        4'd4: begin nr_e = {1'b0, a_e}; nr_mt = a_msh[17:0]; nph = 4'd5; end
        4'd5: begin nr_q0 = {1'b0, recip_d}; nr_u = a_u_f[32:16]; nph = 4'd6; end
        4'd6: begin nr_q1 = a_q1_f[33:16]; nph = 4'd7; end
        4'd7: begin                                     // p8 = p * 255 / sum
          t_ra = f_attn_saddr + ci[9:0]; t_we = 1'b1; t_wa = f_attn_saddr + ci[9:0]; t_wd = {12'd0, a_p8};
          nci = ci + 16'd1;
          if (ci[8:0] == pos) begin nci = 16'd0; nph = 4'd8; ncj = 8'd0; nacc = 40'sd0; end
        end
        4'd8: begin                                     // O_j = sum_t p8_t v_tj
          t_ra = f_attn_saddr + ci[9:0]; vc_ra = a_kv; nacc = acc + a_pv; nci = ci + 16'd1;
          if (ci[8:0] == pos) begin nci = 16'd0; nph = 4'd9; end
        end
        default: begin
          t_we = 1'b1; t_wa = f_attn_oaddr + cj[3:0]; t_wd = a_os; nacc = 40'sd0; ncj = cj + 8'd1; nph = 4'd8;
          if (cj == 8'd7) begin adv = 1'b1; nph = 4'd0; ncj = 8'd0; end
        end
      endcase
    end
    if (o_silu) begin
      t_ra = f_silu_h1 + ci[9:0]; t_rb = f_silu_h3 + ci[9:0];
      t_we = 1'b1; t_wa = f_silu_dst + ci[9:0]; t_wd = (ci[7:0] < f_silu_nvalid) ? s_ys : 20'sd0;
      nci = ci + 16'd1;
      if (ci[7:0] == f_silu_ntotal - 8'd1) begin adv = 1'b1; nci = 16'd0; end
    end
    if (o_add) begin
      res_ra = ci[5:0]; t_ra = f_add_src + ci[9:0]; res_we = 1'b1; res_wa = ci[5:0]; res_wd = d_s; nci = ci + 16'd1;
      if (ci[5:0] == 6'd63) begin adv = 1'b1; nci = 16'd0; end
    end
  end
  always @(posedge clk) begin
    if (!run) begin ph <= 4'd0; ci <= 16'd0; cj <= 8'd0; ck <= 2'd0; end
    else begin ph <= nph; ci <= nci; cj <= ncj; ck <= nck; end
    acc <= nacc; x0 <= nx0; x1 <= nx1; r_e <= nr_e; r_mt <= nr_mt; r_q0 <= nr_q0; r_u <= nr_u; r_q1 <= nr_q1;
  end
endmodule
"""


# ------------------------------------------------------------------------------------------------ top
TOP = """
module ot_core (input clk, input rst, input start, input [8:0] token_in, input [8:0] pos_in,
  output done, output [8:0] token_out
`ifdef OT_DEBUG
  , input dbg_step, input dbg_go, output dbg_wait, output [@PCW-1@:0] dbg_pc,
  input [2:0] dbg_sel, input [19:0] dbg_addr, output reg [31:0] dbg_data
`endif
  );
  wire [8:0] tok, pos, best_idx;
  wire run, adv_mv, adv_vu;
  wire [3:0] op;
  wire [@UW-1@:0] ir;
  wire [@PCW-1@:0] pc;
`ifndef OT_DEBUG
  wire dbg_step = 1'b0, dbg_go = 1'b0, dbg_wait;
`endif
  ot_seq u_seq (.clk(clk), .rst(rst), .start(start), .token_in(token_in), .pos_in(pos_in), .adv(adv_mv | adv_vu),
                .best_idx(best_idx), .dbg_step(dbg_step), .dbg_go(dbg_go), .tok(tok), .pos(pos), .run(run),
                .done(done), .token_out(token_out), .op(op), .ir(ir), .pc(pc), .dbg_wait(dbg_wait));
  // RAM ports
  wire res_we, vu_t_we, mv_t_we, xq_we, kc_we, mv_vc_we;
  wire [5:0] res_wa, res_ra; wire [15:0] res_wd; wire signed [15:0] res_rd;
  wire [9:0] vu_t_wa, mv_t_wa, t_ra, t_rb; wire signed [19:0] vu_t_wd, mv_t_wd, t_rda, t_rdb;
  wire [7:0] xq_wa, xq_wd, xq_ra_mv; wire [@L*8-1@:0] xq_rd;
  wire [@KVA-1@:0] kc_wa, kc_ra, vc_ra, mv_vc_wa; wire [7:0] kc_wd, kc_rd, mv_vc_wd, vc_rd;
  wire t_we = vu_t_we | mv_t_we;
  wire [9:0] t_wa = mv_t_we ? mv_t_wa : vu_t_wa;
  wire signed [19:0] t_wd = mv_t_we ? mv_t_wd : vu_t_wd;
  wire [5:0] res_da; wire [15:0] res_dd; wire [9:0] t_da; wire [19:0] t_dd; wire [7:0] xq_da; wire [7:0] xq_dd;
  wire [@KVA-1@:0] kv_da; wire [7:0] kc_dd, vc_dd;
`ifdef OT_DEBUG
  wire lg_we; wire [8:0] lg_wa; wire [31:0] lg_wd, lg_dd;
  ot_ram_lg u_lg (.clk(clk), .we(lg_we), .wa(lg_wa), .wd(lg_wd), .ra(9'd0), .rd(), .da(dbg_addr[8:0]), .dd(lg_dd));
  assign res_da = dbg_addr[5:0]; assign t_da = dbg_addr[9:0]; assign xq_da = dbg_addr[7:0]; assign kv_da = dbg_addr[@KVA-1@:0];
  always @* case (dbg_sel)
    3'd0: dbg_data = {16'd0, res_dd};
    3'd1: dbg_data = {{12{t_dd[19]}}, t_dd};
    3'd2: dbg_data = {24'd0, xq_dd};
    3'd3: dbg_data = {24'd0, kc_dd};
    3'd4: dbg_data = {24'd0, vc_dd};
    3'd5: dbg_data = lg_dd;
    default: dbg_data = {{(32-@PCW@){1'b0}}, pc};
  endcase
  assign dbg_pc = pc;
`else
  assign res_da = 6'd0; assign t_da = 10'd0; assign xq_da = 8'd0; assign kv_da = 0;
`endif
  ot_ram_res u_res (.clk(clk), .we(res_we), .wa(res_wa), .wd(res_wd), .ra(res_ra), .rd(res_rd), .da(res_da), .dd(res_dd));
  ot_ram_t   u_t   (.clk(clk), .we(t_we), .wa(t_wa), .wd(t_wd), .raa(t_ra), .rda(t_rda), .rab(t_rb), .rdb(t_rdb),
                    .da(t_da), .dd(t_dd));
  ot_ram_xq  u_xq  (.clk(clk), .we(xq_we), .wa(xq_wa), .wd(xq_wd), .ra(xq_ra_mv), .rd(xq_rd), .da(xq_da), .dd(xq_dd));
  ot_ram_kc  u_kc  (.clk(clk), .we(kc_we), .wa(kc_wa), .wd(kc_wd), .ra(kc_ra), .rd(kc_rd), .da(kv_da), .dd(kc_dd));
  ot_ram_vc  u_vc  (.clk(clk), .we(mv_vc_we), .wa(mv_vc_wa), .wd(mv_vc_wd), .ra(vc_ra), .rd(vc_rd), .da(kv_da), .dd(vc_dd));
  ot_mv u_mv (.clk(clk), .run(run), .op(op), .ir(ir), .pos(pos), .adv(adv_mv), .xq_ra(xq_ra_mv), .xq_rd(xq_rd),
              .t_we(mv_t_we), .t_wa(mv_t_wa), .t_wd(mv_t_wd), .vc_we(mv_vc_we), .vc_wa(mv_vc_wa), .vc_wd(mv_vc_wd),
              .best_idx(best_idx)
`ifdef OT_DEBUG
              , .lg_we(lg_we), .lg_wa(lg_wa), .lg_wd(lg_wd)
`endif
              );
  ot_vu u_vu (.clk(clk), .run(run), .op(op), .ir(ir), .tok(tok), .pos(pos), .adv(adv_vu),
              .res_we(res_we), .res_wa(res_wa), .res_wd(res_wd), .res_ra(res_ra), .res_rd(res_rd),
              .t_we(vu_t_we), .t_wa(vu_t_wa), .t_wd(vu_t_wd), .t_ra(t_ra), .t_rb(t_rb), .t_rda(t_rda), .t_rdb(t_rdb),
              .xq_we(xq_we), .xq_wa(xq_wa), .xq_wd(xq_wd), .kc_we(kc_we), .kc_wa(kc_wa), .kc_wd(kc_wd),
              .kc_ra(kc_ra), .kc_rd(kc_rd), .vc_ra(vc_ra), .vc_rd(vc_rd));
endmodule
"""


def generate(prog: Program, out_dir, L=4, F=16):
    """Write the RTL + ROM images into out_dir. Returns a dict of design metadata (sizes, bit counts)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg, ctx = prog.cfg, prog.params["ctx"]
    assert L & (L - 1) == 0 and cfg.head_dim == 8 and cfg.dim == 64
    code = prog.qm.code
    kv_depth = cfg.n_layers * ctx * 32
    KVA = clog2(kv_depth)
    PB = clog2(ctx)
    pcw = clog2(len(prog.instrs) + 1)
    roms = prog.rom_images(L, F)
    hexes = {}
    rom_v = []
    meta_roms = {}
    for name, r in roms.items():
        words = r["words"]
        width = r["width"]
        hexf = f"rom_{name}.hex"
        digits = (width + 3) // 4
        (out / hexf).write_text("\n".join(format(w, f"0{digits}x") for w in words) + "\n")
        rom_v.append(gen_rom(name, width, len(words), hexf))
        meta_roms[name] = dict(width=width, depth=len(words), bits=width * len(words))
    # per-lane weight ROM wrappers share the generic names w0..w{L-1}
    ram_v = [gen_ram("res", 16, 64), gen_ram("t", TW, T_DEPTH, nread=2), gen_ram("xq", 8, XQ_DEPTH, rd4=L),
             gen_ram("kc", 8, kv_depth), gen_ram("vc", 8, kv_depth)]
    ram_v.append("`ifdef OT_DEBUG\n" + gen_ram("lg", 32, cfg.vocab_size) + "`endif\n")
    meta_rams = dict(res=16 * 64, t=TW * T_DEPTH, xq=8 * XQ_DEPTH, kc=8 * kv_depth, vc=8 * kv_depth)
    (out / "ot_rom.v").write_text("// ROM modules: initialised from the compiler's hex images (blackbox in synthesis)\n"
                                  + "\n".join(rom_v))
    (out / "ot_ram.v").write_text("// storage arrays (blackbox in synthesis)\n" + "\n".join(ram_v))
    # ----- matvec engine text
    wa_bits = [clog2(len(roms[f"w{i}"]["words"])) for i in range(L)]
    n_rows = len(roms["scale"]["words"])
    ptrs = "\n".join(f"  reg [{wa_bits[i] - 1}:0] wp{i};\n  wire [{F - 1}:0] wd{i};\n"
                     f"  ot_rom_w{i} u_w{i} (.a(wp{i}), .d(wd{i}));" for i in range(L))
    ptrupd = "  always @(posedge clk) begin\n" + "\n".join(
        f"    if (clr_ptr) wp{i} <= 0; else if (fetch[{i}]) wp{i} <= wp{i} + 1'b1;" for i in range(L)) + "\n  end"
    inwords = "{" + ", ".join(f"wd{i}" for i in range(L - 1, -1, -1)) + "}"
    consts = dict(UW=UW, PCW=pcw, KVA=KVA, PB=PB, L=L, LOGL=int(math.log2(L)), RWB=clog2(n_rows),
                  CSA=clog2(ctx * 4), TLIM=TLIM, **{o: OPCODE[o] for o in OPCODE})
    # '@L*8-1@' style expressions
    def ex(t):
        t = t.replace("@L*8-1@", str(L * 8 - 1)).replace("@L-1@", str(L - 1))
        t = t.replace("@KVA-1@", str(KVA - 1)).replace("@KVA-2@", str(KVA - 2)).replace("@UW-1@", str(UW - 1))
        t = t.replace("@PCW-1@", str(pcw - 1)).replace("@PB-1@", str(PB - 1)).replace("@CSA-1@", str(consts["CSA"] - 1))
        t = t.replace("@RWB-1@", str(consts["RWB"] - 1))
        return sub(t, **consts)
    mv_txt = ex(MV.replace("@FIELDS@", field_wires("MV", "f_mv")).replace("@PTRS@", ptrs)
                .replace("@PTRUPD@", ptrupd).replace("@INWORDS@", inwords))
    vu_fields = "\n".join(field_wires(op, f"f_{op.lower()}") for op in ("EMBED", "NORM", "FWHT", "QUANT", "ROPE", "ATTN", "SILU", "ADD"))
    vu_txt = ex(VU.replace("@FIELDS@", vu_fields))
    lane = lanes.gen_ecsq_lane(L, code, F, acc_w=28)
    top = ex(TOP)
    seq = ex(SEQ)
    (out / "ot_core.v").write_text("// generated by opentalas.transformer.rtl\n" + lane.verilog + "\n" + seq + mv_txt + vu_txt + top)
    meta = dict(L=L, F=F, ctx=ctx, UW=UW, n_instr=len(prog.instrs), roms=meta_roms, rams=meta_rams,
                n_rows=n_rows, payload_bits=[roms[f"w{i}"].get("payload_bits") for i in range(L)],
                kv_depth=kv_depth, KVA=KVA, pcw=pcw, files=["ot_core.v", "ot_rom.v", "ot_ram.v"])
    return meta
