"""SKY130 via-programmed mask-ROM cell/array generator (KLayout Python, run with `klayout -b -r`).

Cell = one NMOS (W=0.42, L=0.15). Two rows share a drain contact (= bitline). Each source is private and is
the programmed node: it is via-connected to one of S-1 select lines or left open. Pairs are isolated by a
diffusion break. S=2 is a binary NOR ROM with a per-column GND line (= the single "select line").

Two routing styles for the select lines (all vertical, along the column):
  m1   : BL + S-1 select lines on met1 (one layer). li1 source strap runs under all of them; the program
         via is an mcon (li1->met1) at the chosen line.
  lim2 : two layers. Select lines on li1 (beside the diffusion) and on met2; BL on met2. A met1 strap per
         source row runs across the column; the program via is an mcon (down to a li1 line) or a via1 (up
         to a met2 line).

Outputs (in out_dir): rom_<variant>.gds with cells PAIR_<variant> (tile, 2 rows, unprogrammed),
ARRAY_<variant> (8x8, programmed with a fixed pseudo-random pattern, plus a substrate-tap row), and
COL_<variant> (1 column x 16 rows, for parasitic extraction). A JSON with geometry is written alongside.

usage: klayout -b -r gen_layout.py -rd out_dir=../out
"""
import json
import os
import random

import pya

DBU = 0.001
L = {  # sky130 GDS layers
    "diff": (65, 20), "tap": (65, 44), "poly": (66, 20), "licon": (66, 44), "li": (67, 20),
    "mcon": (67, 44), "m1": (68, 20), "via": (68, 44), "m2": (69, 20), "nsdm": (93, 44),
    "psdm": (94, 20), "bound": (235, 4),
    "via2": (69, 44), "m3": (70, 20), "via3": (70, 44), "m4": (71, 20),
    "li_lbl": (67, 5), "m1_lbl": (68, 5), "m2_lbl": (69, 5), "m4_lbl": (71, 5), "poly_lbl": (66, 5),
}

# ---- row (y) geometry, nm; identical for every variant ----
H = 1380                      # pair tile height (2 rows)
DIFF_Y = (135, 1245)          # diffusion; 0.27 um diff break between tiles (135 + 135)
GATES = [(400, 550), (830, 980)]                  # poly wordlines, L = 0.15
LICON_Y = {"sA": (175, 345), "d": (605, 775), "sB": (1035, 1205)}
ROW_YC = {k: (a + b) // 2 for k, (a, b) in LICON_Y.items()}   # 260, 690, 1120
XC = 350                      # diffusion / licon centre (x) inside the tile
W_TR = 420                    # transistor width

VARIANTS = {
    # name: S, style, tracks. m1: x of [BL, SL1..SL_{S-1}] on met1.
    # lim2: m2 = x of [BL, SL...] on met2, li = x of SL on li1; select lines numbered m2 first then li.
    "bin_m1":  dict(S=2, style="m1", W=700,  m1=[185, 510]),
    "s3_m1":   dict(S=3, style="m1", W=1020, m1=[185, 510, 835]),
    "s4_m1":   dict(S=4, style="m1", W=1345, m1=[185, 510, 835, 1160]),
    "s8_m1":   dict(S=8, style="m1", W=2645, m1=[185 + 325 * k for k in range(8)]),
    "s3_lim2": dict(S=3, style="lim2", W=860,  m2=[200, 550], li=[775]),
    "s4_lim2": dict(S=4, style="lim2", W=1040, m2=[200, 550, 890], li=[775]),
    "s8_lim2": dict(S=8, style="lim2", W=1720, m2=[200, 550, 890, 1230, 1570], li=[775, 1115, 1455]),
    # lim24: three line layers (li1, met2, met4) with two strap layers (met1, met3). A riser (via1+via2 on a
    # met2 pad, one met2 track) lifts each source from its met1 strap to a met3 strap; met4 lines are reached
    # by a via3 from the met3 strap. met3 straps sit at y = source row +-85 nm to keep 0.30 um met3 spacing.
    "s8_lim24": dict(S=8, style="lim24", W=1560, m2=[200, 550, 890], li=[775, 1115, 1455], m4=[400, 1030],
                     riser=1300),
}
M3Y = {"sA": 345, "sB": 1035}


def box(cell, layer, x1, y1, x2, y2):
    cell.shapes(layer).insert(pya.Box(int(x1), int(y1), int(x2), int(y2)))


def sq(cell, layer, xc, yc, a):
    box(cell, layer, xc - a // 2, yc - a // 2, xc + a - a // 2, yc + a - a // 2)


class Gen:
    def __init__(self, name, cfg):
        self.ly = pya.Layout()
        self.ly.dbu = DBU
        self.li_ = {k: self.ly.layer(*v) for k, v in L.items()}
        self.name, self.cfg = name, cfg
        self.S, self.W, self.style = cfg["S"], cfg["W"], cfg["style"]
        if self.style == "m1":
            self.bl_x = cfg["m1"][0]
            self.sel = [("m1", x) for x in cfg["m1"][1:]]
        else:
            self.bl_x = cfg["m2"][0]
            self.sel = ([("m2", x) for x in cfg["m2"][1:]] + [("li", x) for x in cfg["li"]]
                        + [("m4", x) for x in cfg.get("m4", [])])
        assert len(self.sel) == self.S - 1, (name, len(self.sel))
        self.pair = self.make_pair()
        self.vias = {(k, rk): self.make_via(k, rk) for k in range(self.S - 1) for rk in ("sA", "sB")}

    # ------------------------------------------------------------------ tile
    def make_pair(self):
        c = self.ly.create_cell(f"PAIR_{self.name}")
        l, W = self.li_, self.W
        box(c, l["diff"], XC - W_TR // 2, DIFF_Y[0], XC + W_TR // 2, DIFF_Y[1])
        for g in GATES:
            box(c, l["poly"], 0, g[0], W, g[1])
        for k, (a, b) in LICON_Y.items():
            box(c, l["licon"], XC - 85, a, XC + 85, b)
        box(c, l["nsdm"], 0, 0, W, H)
        box(c, l["bound"], 0, 0, W, H)
        if self.style == "m1":
            xs = [x for _, x in self.sel]
            lo, hi = min(XC - 170, min(xs) - 85), max(XC + 170, max(xs) + 85)
            for k in ("sA", "sB"):            # li source strap under every met1 line
                a, b = LICON_Y[k]
                box(c, l["li"], lo, a, hi, b)
            a, b = LICON_Y["d"]               # drain li pad + mcon to the met1 bitline
            box(c, l["li"], min(XC - 170, self.bl_x - 85), a, max(XC + 170, self.bl_x + 85), b)
            sq(c, l["mcon"], self.bl_x, ROW_YC["d"], 170)
            box(c, l["m1"], self.bl_x - 115, ROW_YC["d"] - 145, self.bl_x + 115, ROW_YC["d"] + 145)
            for x in self.cfg["m1"]:
                box(c, l["m1"], x - 70, 0, x + 70, H)
        else:
            for k in ("sA", "sB", "d"):       # li pads on all three contacts, mcon up to met1
                a, b = LICON_Y[k]
                box(c, l["li"], XC - 170, a, XC + 170, b)
                sq(c, l["mcon"], XC, ROW_YC[k], 170)
            s1 = [(t, x) for t, x in self.sel if t != "m4"] + ([("m2", self.cfg["riser"])] if "riser" in self.cfg else [])
            lo = min(XC - 85 - 60, min(x - (75 + 85 if t == "m2" else 85 + 60) for t, x in s1))
            hi = max(XC + 85 + 60, max(x + (75 + 85 if t == "m2" else 85 + 60) for t, x in s1))
            for k in ("sA", "sB"):            # met1 strap per source row
                y = ROW_YC[k]
                box(c, l["m1"], lo, y - 130, hi, y + 130)
            y = ROW_YC["d"]                   # drain: met1 pad -> via1 -> met2 bitline
            box(c, l["m1"], min(XC - 145, self.bl_x - 160), y - 130, max(XC + 145, self.bl_x + 160), y + 130)
            sq(c, l["via"], self.bl_x, y, 150)
            box(c, l["m2"], self.bl_x - 130, y - 160, self.bl_x + 130, y + 160)
            for x in self.cfg["m2"]:
                box(c, l["m2"], x - 70, 0, x + 70, H)
            for x in self.cfg["li"]:
                box(c, l["li"], x - 85, 0, x + 85, H)
            if self.style == "lim24":
                xr, m4 = self.cfg["riser"], self.cfg["m4"]
                for k in ("sA", "sB"):
                    y, y3 = ROW_YC[k], M3Y[k]
                    sq(c, l["via"], xr, y, 150)
                    sq(c, l["via2"], xr, y3, 200)
                    box(c, l["m2"], xr - 140, min(y - 160, y3 - 185), xr + 140, max(y + 160, y3 + 185))
                    box(c, l["m3"], min(m4) - 100 - 90, y3 - 170, xr + 100 + 65, y3 + 170)
                for x in m4:
                    box(c, l["m4"], x - 150, 0, x + 150, H)
        return c

    def make_via(self, k, rk):
        """Programming via for select line k (0-based), drawn at y=0 (placed at source row rk)."""
        c = self.ly.create_cell(f"PRG_{self.name}_{k + 1}_{rk}")
        l = self.li_
        t, x = self.sel[k]
        if t == "m1":
            sq(c, l["mcon"], x, 0, 170)
            box(c, l["m1"], x - 115, -145, x + 115, 145)
        elif t == "m2":
            sq(c, l["via"], x, 0, 150)
            box(c, l["m2"], x - 130, -160, x + 130, 160)
        elif t == "m4":  # via3 from the met3 strap up to the met4 line
            dy = M3Y[rk] - ROW_YC[rk]
            sq(c, l["via3"], x, dy, 200)
            box(c, l["m4"], x - 165, dy - 165, x + 165, dy + 165)
        else:  # li line: mcon from the met1 strap down to the li line
            sq(c, l["mcon"], x, 0, 170)
        return c

    # ------------------------------------------------------------------ arrays
    def make_array(self, cols, rows, data, name, tap=True, labels=True):
        top = self.ly.create_cell(name)
        l, W = self.li_, self.W
        y0 = 0
        if tap:      # substrate tap row below the array: p+ tap strip + licons + li strap (VSS)
            ht = 680
            y0 = ht
            ty = (y0 - 135 - 290, y0 - 135)   # tap 0.29 tall; 0.27 to the first n-diff (at y0 + 135)
            box(top, l["tap"], 60, ty[0], cols * W - 60, ty[1])
            box(top, l["psdm"], 0, 0, cols * W, y0)          # abuts the array nsdm
            n = max(1, (cols * W - 400) // 340)
            for i in range(n):
                xx = 200 + i * 340 if n > 1 else (cols * W) // 2 - 85
                box(top, l["licon"], xx, ty[0] + 60, xx + 170, ty[0] + 230)
            box(top, l["li"], 120, ty[0] + 60, cols * W - 120, ty[0] + 230)
            if labels:
                top.shapes(l["li_lbl"]).insert(pya.Text("VSS", 200, ty[0] + 140))
        for c in range(cols):
            for p in range(rows // 2):
                ox, oy = c * W, y0 + p * H
                top.insert(pya.CellInstArray(self.pair.cell_index(), pya.Trans(ox, oy)))
                for half, rk in ((0, "sA"), (1, "sB")):
                    v = data[2 * p + half][c]
                    if v:
                        top.insert(pya.CellInstArray(self.vias[(v - 1, rk)].cell_index(),
                                                     pya.Trans(ox, oy + ROW_YC[rk])))
        if labels:
            ytop = y0 + (rows // 2) * H
            for c in range(cols):
                ox = c * W
                blt = "m1_lbl" if self.style == "m1" else "m2_lbl"
                top.shapes(l[blt]).insert(pya.Text(f"BL{c}", ox + self.bl_x, ytop - 20))
                for k, (t, x) in enumerate(self.sel):
                    top.shapes(l[t + "_lbl"]).insert(pya.Text(f"SL{k + 1}_{c}", ox + x, ytop - 20))
            for r in range(rows):
                g = GATES[r % 2]
                top.shapes(l["poly_lbl"]).insert(pya.Text(f"WL{r}", 20, y0 + (r // 2) * H + (g[0] + g[1]) // 2))
        return top


def main():
    out_dir = globals().get("out_dir", None) or os.path.join(os.path.dirname(__file__), "..", "out")
    os.makedirs(out_dir, exist_ok=True)
    meta = {}
    for name, cfg in VARIANTS.items():
        g = Gen(name, cfg)
        rnd = random.Random(1)
        data8 = [[rnd.randrange(cfg["S"]) for _ in range(8)] for _ in range(8)]
        arr = g.make_array(8, 8, data8, f"ARRAY_{name}", tap=True)
        # extraction column: 16 rows, every source programmed to SL1 (worst-case BL/SL loading)
        data16 = [[1] for _ in range(16)]
        col = g.make_array(1, 16, data16, f"COL_{name}", tap=True)
        bb = arr.bbox()
        meta[name] = dict(S=cfg["S"], style=cfg["style"], W_um=cfg["W"] * DBU, H_row_um=H / 2 * DBU,
                          cell_um2=cfg["W"] * H / 2 * DBU * DBU,
                          array8_w_um=bb.width() * DBU, array8_h_um=bb.height() * DBU,
                          array8_um2=bb.width() * bb.height() * DBU * DBU, data8=data8)
        g.ly.write(os.path.join(out_dir, f"rom_{name}.gds"))
    with open(os.path.join(out_dir, "layout_meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    for k, m in meta.items():
        print(f"{k:9s} S={m['S']} W={m['W_um']:.3f} cell={m['cell_um2']:.4f} um2  8x8={m['array8_um2']:.2f} um2")


main()
