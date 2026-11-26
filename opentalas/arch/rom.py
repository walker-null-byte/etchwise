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

MEASURED SKY130 calibration (research/circuit/, 2026-11-24). DRC-clean (KLayout sky130A_mr.drc FEOL+BEOL and
Magic sky130A drc(full), periphery rules, no SRAM core rules) via-programmed cells drawn by
research/circuit/layout/gen_layout.py: NMOS W=0.42/L=0.15; two rows share the drain (bitline) contact; the
private source is the programmed node; pairs isolated by a diffusion break -> 0.69 um per row = 1.5 CPP.
  style "m1"   (1 line layer): BL + S-1 lines on met1, li1 source strap, program via = mcon.
  style "lim2" (2 line layers): lines on li1 (beside the diffusion) and met2, BL on met2, a met1 strap per
               source row, program via = mcon (to li1) or via1 (to met2).
Cell areas in SKY130_MEASURED (um^2). Fit: h_cpp = 1.5, t_over = 1 reproduces every cell within 3% with
L = 1 (m1) and L = 2 (lim2; the S=3 lim2 cell is 21% above the fit because li1 lines cannot sit over the
diffusion). Binary = 3.09 GU, i.e. between opt (2) and central (6): the central corner overstates the binary
cell ~2x and therefore overstates the one-hot advantage. Measured one-hot/binary per-bit density ratio
(cell only): 1 layer b=2 1.04x, b=3 0.79x; 2 layers b=2 1.35x, b=3 1.22x. The binary cell is set by the
diffusion pitch (0.42 + 0.27 um = 2 tracks), which leaves room for exactly BL + GND; every extra select line
costs a full track. With one programmable strap layer at most 2 line layers can be used (one below and one
above the strap); a third (met4) needs a second strap layer (met3) and a riser track: measured S=8 "lim24"
cell is only 9% smaller than "lim2" (1.35x binary per bit), and its li1 lines can no longer be met3-strapped.
Corners "sky130_1l" / "sky130_2l" carry these cell fits to other nodes in GU like the other corners.
Periphery 1.25 and driver 24 GU (one W=1 um inverter per line per column) are ESTIMATES, not layouts.
SPICE (research/circuit/spice, ngspice + SKY130 tt/ss/ff x -40/27/125 C, Magic-extracted C): the bit-plane
readout reads random data correctly (every row x phase) for all cells; worst-case off-leakage is negligible
(BL droop <= 10 mV at R=2048, ff/125 C), so column length is limited by read time only. met1-line cells are
11-17% slower than binary (select-line driver in series) and work to R=4096. li1 lines (12.8 ohm/sq) make
the 2-layer cells 5-6x slower at R=512 (5-9 ns) and fail a 20 ns window at R>=1024, so "sky130_2l" assumes
li1 lines strapped by a higher metal every ~64 rows (strap rows not drawn; ESTIMATE a few % area).
Energy per bit equals binary when reads are ordered phase-major (lines toggle once per column pass); reading
the b phases of one row back to back costs 2.6-10x more because the select lines toggle on every read.

CORNER STATUS (independent review, research/review/REVIEW.md C3). `central` is the DEFAULT and the primary corner.
`opt`, `sky130_1l` and `sky130_2l` are OPTIMISTIC SENSITIVITIES, not predictions. Under `sky130_1l` / `sky130_2l` the
Taalas HC1 configuration (Llama-3.1-8B, 3.6 b, 17k tok/s, 4K fp16 KV in SRAM, N6) predicts about 497 mm2 against the
real ~815 mm2 (central: 769 mm2 in the old flat-periphery model), so these corners are INCONSISTENT with the Taalas
anchor and the 175 mm2 / $170 numbers derived from them must not be quoted as a pitch number. Reasons: the b=2
one-hot cell behind them needs undrawn met3 straps (unstrapped it misreads at R=512 with a 4 ns cycle), li1 has no N6
equivalent, the SKY130 grid unit uses standard-cell track pitches (minimum met1 pitch 0.28 um gives 3.75 GU for the
binary cell instead of 3.09, +21%), Ankhdjet's own ASAP7 estimate is 2.5x worse than GU scaling predicts, and a real
ROM macro likely has 1.3-1.6x periphery (SRAM arrays: 1.6x), not 1.25x. `taalas_corner_check()` in stream_rom.py
prints the HC1-configuration prediction for every corner.

THROUGHPUT-DEPENDENT READOUT (added after the review, M1). The corner `periph` factor is the macro periphery measured /
assumed at LOW throughput (decoders, precharge, taps, sense amps, ~150 tok/s). Aggregate read bandwidth is
B = ROM bits x tok/s (every stored bit is read once per token). `readout_mm2()` below adds the part that grows with B and
the stream_rom model subtracts its value at the 150 tok/s reference, so the 150 tok/s designs keep the old area and the
17k tok/s design pays the difference. All constants are ASSUMED (see READOUT).
"""
from __future__ import annotations
import math
from ..nodes import NODES, grid_unit_um2

CORNERS = {
    # central = primary/default. opt, sky130_1l, sky130_2l = OPTIMISTIC SENSITIVITIES (see CORNER STATUS above):
    # they predict HC1 at ~497 mm2 (sky130_*) / far below (opt) vs the real ~815 mm2.
    #           h_cpp  t_over  layers (None = node n_metal)  periphery factor  line-driver GU
    "opt":     dict(h_cpp=1.0,  t_over=1, layers=None, periph=1.10, driver_gu=30.0),
    "central": dict(h_cpp=2.0,  t_over=2, layers=2,    periph=1.25, driver_gu=60.0),
    "pess":    dict(h_cpp=2.83, t_over=3, layers=1,    periph=1.66, driver_gu=120.0),
    # measured SKY130 cell geometry (see docstring); periphery/driver are estimates
    "sky130_1l": dict(h_cpp=1.5, t_over=1, layers=1,   periph=1.25, driver_gu=24.0),
    "sky130_2l": dict(h_cpp=1.5, t_over=1, layers=2,   periph=1.25, driver_gu=24.0),
}

CORNER_ROLE = {
    "central": "primary (default); consistent with the Taalas HC1 anchor under assumed 4K fp16 KV",
    "opt": "optimistic sensitivity: physical floor, predicts HC1 far below 815 mm2",
    "pess": "pessimistic sensitivity: Ankhdjet as-built academic cell",
    "sky130_1l": "optimistic sensitivity: SKY130 DRC-clean cell, 1 select-line layer; predicts HC1 at ~497 mm2 vs real 815",
    "sky130_2l": "optimistic sensitivity: SKY130 cell, 2 line layers incl. an undrawn strap; predicts HC1 at ~497 mm2 vs real 815",
}

# DRC-clean SKY130 cells (research/circuit/out/layout_meta.json): (states, style) -> (width, height) um
SKY130_MEASURED = {
    (2, "m1"): (0.700, 0.69), (3, "m1"): (1.020, 0.69), (4, "m1"): (1.345, 0.69), (8, "m1"): (2.645, 0.69),
    (3, "lim2"): (0.860, 0.69), (4, "lim2"): (1.040, 0.69), (8, "lim2"): (1.720, 0.69),
    (8, "lim24"): (1.560, 0.69),   # 3 line layers (li1, met2, met4) via two strap layers (met1, met3)
}
ANKHDJET_CELL_UM2 = 1.70 * 1.30
ROWS_PER_COLUMN = 512   # bitline length assumed for amortising one-hot line drivers


# ---- throughput-dependent readout / distribution periphery (ASSUMED constants; see module docstring) -----------------
READOUT = dict(
    f_read_hz=250e6,        # ROM array read rate per active sense amp: 4 ns cycle (SPICE R=512 PASS at T=4 ns, research/circuit)
    sa_gu=200.0,            # GU per ACTIVE sense amp bit: latch SA + column mux + local driver beyond the static macro share
    flop_gu=25.0,           # GU per distribution wire: one pipeline flop/repeater (~30 transistors)
    f_bus_hz=1e9,           # distribution bus rate per wire = lane clock
    wire_len_frac=0.10,     # mean wire length = frac x sqrt(ROM array mm2): lanes are distributed next to the macros
    wire_pitch_mp=4.0,      # wire pitch = this x minimum metal pitch (intermediate layers are fatter)
    wire_layers=6,          # routing layers over/around the array that the bus can share
)


def readout_mm2(bits_per_s: float, array_mm2: float, node="N6", f_bus_hz: float | None = None) -> float:
    """Area (mm2) of the readout/distribution periphery that scales with aggregate weight read bandwidth `bits_per_s`.

      active sense-amp bits   n_sa   = B / f_read             -> sa_gu x GU each
      distribution wires      n_wire = B / f_bus              -> one flop (flop_gu x GU) + a wire of length
                                                                 wire_len_frac x sqrt(array_mm2) at pitch
                                                                 wire_pitch_mp x min metal pitch, shared by wire_layers
    Conservative in charging the wires as die area even though upper metals may cross over the array. At 17k tok/s on
    the 8B (about 480 Tbit/s) this is tens of mm2; at 150 tok/s it is ~1 mm2. Not a layout; an order-of-magnitude term.
    """
    c = READOUT
    n = NODES[node]
    gu = grid_unit_um2(node)
    f_bus = f_bus_hz or c["f_bus_hz"]
    n_sa = bits_per_s / c["f_read_hz"]
    n_wire = bits_per_s / f_bus
    wire_len_um = c["wire_len_frac"] * math.sqrt(array_mm2) * 1e3
    wire_um2 = n_wire * wire_len_um * (c["wire_pitch_mp"] * n["mp_nm"] * 1e-3) / c["wire_layers"]
    return (n_sa * c["sa_gu"] * gu + n_wire * c["flop_gu"] * gu + wire_um2) * 1e-6


def _corner(corner):
    c = corner.lower()
    c = {"optimistic": "opt", "pessimistic": "pess", "cen": "central"}.get(c, c)
    if c not in CORNERS:
        raise KeyError(f"unknown corner {corner!r}; use {'|'.join(CORNERS)}")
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


def measured_sky130(states: int, style="m1") -> dict:
    """Measured SKY130 cell (DRC-clean layout): area, GU, GU per bit, and the sky130_1l/2l fit in GU."""
    w, h = SKY130_MEASURED[(states, style)]
    a = w * h
    gu = a / grid_unit_um2("130nm")
    fit = cell_gu(states, "sky130_1l" if style == "m1" else "sky130_2l", "130nm")
    return dict(um2=a, gu=gu, gu_per_bit=gu / math.log2(states), um2_per_bit=a / math.log2(states), fit_gu=fit)


def calibration_check() -> dict:
    """Numbers the model reproduces / is compared with (see module docstring)."""
    sky = 0.46 * 0.34
    meas = {f"s{S}_{st}": measured_sky130(S, st) for S, st in SKY130_MEASURED}
    return dict(
        sky130_measured=meas,
        sky130_binary_gu=meas["s2_m1"]["gu"],
        sky130_ternary_vs_ankhdjet=meas["s3_m1"]["um2"] / ANKHDJET_CELL_UM2,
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
