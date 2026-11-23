"""Mask-ROM cell area model (per node, per corner) for hardwired weights.

Scaling unit: a grid unit GU = contacted poly pitch x minimum metal pitch (nodes.grid_unit_um2). Memory
cells track GU across nodes: the 6T SRAM bitcells in nodes.py are 10.8-14.7 GU at every node from 130nm
to N4, so a ROM cell calibrated in GU at one node is carried to the others in GU (assumption: FinFET
rules, fin quantisation and via rules are ignored; see REPORT.md).

Unified cell model ("via-select" / one-hot cell). One transistor per cell; its gate is the wordline; its
programmed terminal is connected by via/metal to one of (S-1) select lines running along the column, or
left unconnected (one state is "no connection", as in Ankhdjet's zero weight). The cell stores log2(S) bits:

    A_cell(S) = h_cpp * (ceil((S - 1) / L) + t_over)  [GU]

  h_cpp   cell height along the column in poly pitches (transistor footprint),
  L       metal layers the select lines are spread over (track bound),
  t_over  extra tracks per cell (bitline / source strap / via landing / spacing).

S = 2 is the ordinary binary 1T NOR ROM cell (1 line = the bitline). S = 2^b is the "b bits per transistor"
one-hot cell (our best guess at Taalas' 4-bit-per-transistor trick). It can be read in two ways:
  * as storage: drive the 2^b - 1 lines with bit-plane patterns, b phases per read, the bitline returns one
    bit of the stored index per phase (same sense-amp throughput per bit as a binary ROM). The stored b-bit
    chunks can be pieces of ANY bitstream, including an entropy-coded one;
  * as compute (Taalas-style, fixed-length codes): the lines carry the 2^b precomputed products
    codebook[k] * x of one shared activation, so the selected transistor "does its multiply". That is the
    2-D/1-D VQ LUT lane with the 2^b:1 mux moved into the ROM array (see lanes.py, vq variant).

Calibration (cell level):
  * Ankhdjet (arXiv 2608.26206, SKY130, 1T NMOS, ternary = BL+/BL-/no-connect, so S=3):
    1.70 um (5 x 0.34 um metal tracks) x 1.30 um (2.83 x 0.46 um poly pitch) = 2.21 um^2 = 14.1 GU.
    Macro 64x32 weights incl. precharge + tap rows: 54.6 x 97.9 um = 5345 um^2 = 1.18 x cell array;
    + digital samplers (68 um^2 per weight column, outside the macro) -> 1.66 x cell array, no row decoder.
    -> pessimistic corner: h=2.83, L=1, t_over=3 (reproduces 14.1 GU at S=3), periphery 1.66.
  * BitROM (arXiv 2509.08542, TSMC 65nm, 2 ternary weights per transistor, 2048x1024 array, periphery
    "4.8% of total area"). Density printed as 4,967 kB/mm^2 (abstract) and 4,967 Kb/mm^2 (Table III).
    kb reading: 0.201 um^2/bit at the macro = 4.5 GU/bit = 14.1 GU per transistor (3.17 bits). kB reading:
    0.56 GU/bit, below the ~2 GU physical floor of one transistor (1 CPP x 2 tracks) carrying 3.17 bits
    (0.63 GU/bit), so we treat kB as a typo and use kb. Note Ankhdjet reports the two-weights-per-transistor
    cell does not pay off at 130nm. BitROM's 14nm projection (Falcon3-1B in 16.7 cm^2) is inconsistent with
    its own 65nm density and is not used.
  * Other macro-level points in BitROM's Table III (CIM macros incl. compute periphery): ASSCC'24 28nm
    4 b/cell 19,660 Kb/mm^2 = 4.8 GU/bit; JSSC'23 65nm 2 b/cell 3,984 Kb/mm^2 = 5.6 GU/bit.
  * Ankhdjet's own ASAP7 estimate (0.07 um^2/weight = 36 GU) is 2.5x its SKY130 GU count: a warning that
    the GU rule may be optimistic at FinFET nodes. NOT applied (SRAM cells do scale with GU).
  * Physical floor: a contact-shared NOR ROM transistor is ~1 CPP along the bitline and ~2 tracks wide.
    -> optimistic corner h=1, t_over=1, L = node n_metal (4 at <=28nm), periphery 1.10 (large macros,
       BitROM-like 4.8% + taps).
  * Central corner h=2, t_over=2, L=2, periphery 1.25: an engineering midpoint (no foundry ROM bitcell
    numbers were found in public sources). Binary central = 6 GU/bit = 0.51x a 6T SRAM bitcell.
"""
from __future__ import annotations
import math
from ..nodes import NODES, grid_unit_um2

CORNERS = {
    #           h_cpp  t_over  layers (None = node n_metal)  periphery factor  line-driver GU
    "opt":     dict(h_cpp=1.0,  t_over=1, layers=None, periph=1.10, driver_gu=30.0),
    "central": dict(h_cpp=2.0,  t_over=2, layers=2,    periph=1.25, driver_gu=60.0),
    "pess":    dict(h_cpp=2.83, t_over=3, layers=1,    periph=1.66, driver_gu=120.0),
}
ROWS_PER_COLUMN = 512   # bitline length assumed for amortising one-hot line drivers


def _corner(corner):
    c = corner.lower()
    c = {"optimistic": "opt", "pessimistic": "pess", "cen": "central"}.get(c, c)
    if c not in CORNERS:
        raise KeyError(f"unknown corner {corner!r}; use opt|central|pess")
    return c, CORNERS[c]


def cell_gu(states: int, corner="central", node="N6") -> float:
    """Cell area in GU for a 1T cell with `states` programmable states (2 = binary)."""
    _, c = _corner(corner)
    L = c["layers"] or NODES[node]["n_metal"]
    return c["h_cpp"] * (math.ceil((states - 1) / L) + c["t_over"])


def bits_per_cell(cell="binary", cell_bits=3) -> float:
    return 1.0 if cell == "binary" else float(cell_bits)


def states_for(cell="binary", cell_bits=3) -> int:
    return 2 if cell == "binary" else 2 ** int(cell_bits)


def gu_per_bit(cell="binary", cell_bits=3, corner="central", node="N6", with_periphery=True) -> float:
    S = states_for(cell, cell_bits)
    _, c = _corner(corner)
    a = cell_gu(S, corner, node)
    if with_periphery:
        a = a * c["periph"] + (S - 1) * c["driver_gu"] / ROWS_PER_COLUMN * (S > 2)
    return a / math.log2(S)


def um2_per_bit(cell="binary", cell_bits=3, corner="central", node="N6", with_periphery=True) -> float:
    return gu_per_bit(cell, cell_bits, corner, node, with_periphery) * grid_unit_um2(node)


def rom_mm2(bits: float, cell="binary", cell_bits=3, corner="central", node="N6") -> float:
    return bits * um2_per_bit(cell, cell_bits, corner, node) * 1e-6


def calibration_check() -> dict:
    """Numbers the model reproduces / is compared with (see module docstring)."""
    sky = 0.46 * 0.34
    return dict(
        ankhdjet_cell_gu=2.21 / sky,
        ankhdjet_model_gu=cell_gu(3, "pess", "130nm"),
        ankhdjet_macro_factor=5345 / (2048 * 2.21),
        ankhdjet_with_samplers=(5345 + 32 * 68) / (2048 * 2.21),
        bitrom_kb_gu_per_bit=(1 / 4967e3) * 1e6 / grid_unit_um2("65nm"),
        bitrom_kB_gu_per_bit=(1 / (8 * 4967e3)) * 1e6 / grid_unit_um2("65nm"),
        asscc24_gu_per_bit=(1 / 19660e3) * 1e6 / grid_unit_um2("28nm"),
        jssc23_gu_per_bit=(1 / 3984e3) * 1e6 / grid_unit_um2("65nm"),
        sram_gu={n: NODES[n]["bitcell"] / grid_unit_um2(n) for n in NODES},
    )


def onehot_table(corner="central", node="N6", bmax=6):
    """GU/bit (incl. periphery) of a one-hot cell with b bits vs binary."""
    rows = [("binary", 1, gu_per_bit("binary", 1, corner, node))]
    for b in range(2, bmax + 1):
        rows.append(("onehot", b, gu_per_bit("onehot", b, corner, node)))
    return rows
