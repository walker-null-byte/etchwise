# SKY130 circuit check of the one-hot "via-select" ROM cell

Date: 2026-11-24. Code: `research/circuit/` (commands in its README; every table here is generated into
`out/tables.md` by `analyze.py`). PDK: SKY130A via volare c6d73a35 (sky130_fd_pr only, 215 MB). Tools: KLayout 0.30.14
(layout generator, sky130A_mr.drc), Magic 8.3.706 (full sky130A DRC, C extraction, connectivity check), ngspice-47
with the SKY130 BSIM4 models.

**Provenance.** MEASURED: DRC-clean layouts, Magic-extracted capacitance, ngspice transients on the SKY130 models.
ESTIMATE: hand calculation, stated where used. No Monte Carlo mismatch. No tape-out.

## 1. Summary

* **The bit-plane readout works.** In phase p, select line v is driven low iff bit p of v is 1; the precharged
  bitline then returns bit p of the active row's stored index. It read random contents back correctly. At R=64 every
  row and every phase was read, at 4 corners; at R=512 (ss/125 C, both read orders) only **12 sampled rows** were read, not
  every row. Worst-case off-leakage (every
  other cell on a low line) is negligible: at most 0.12 nA per cell at ff/125 C, and at most 10 mV of bitline droop
  over 20 ns even at R=2048. Column length is limited by read time, not by leakage.
* **The one-hot density gain is at most 1.35x in SKY130 (b=2, two line layers including an undrawn met3 strap) and ~1.04x with
  one line layer; it is unverified at FinFET.** The earlier central-corner claim (1.4-1.8x per bit at b=2-3) is not supported.
  A via-programmed *binary*
  cell is 0.700 x 0.690 = 0.483 um2 = 3.09 GU, half of rom.py's central corner (6 GU). Its width is set by the
  diffusion pitch (0.42 + 0.27 um, about 2 metal tracks), which already holds BL + GND. Every extra one-hot select
  line costs one full track.

  | select-line layers | b=2 | b=3 | ternary |
  |---|---|---|---|
  | 1 (met1) | 1.04x | 0.79x (loses) | 1.09x |
  | 2 (li1 + met2, met1 strap) | 1.35x | 1.22x | 1.29x |
  | 2, li1 strapped with met3 every 64 rows (strap rows ~3% area, ESTIMATE) | ~1.31x | ~1.18x | |
  | 3 (li1 + met2 + met4) | | 1.35x | |

  With 3 layers, li1 can no longer be strapped.
* **Ankhdjet's ternary cell (2.21 um2) is 3.1-3.7x larger than a minimum-rule SKY130 ternary cell**
  (0.704 / 0.593 um2), so the pess corner is an as-built academic cell, not a physical bound. This compares a
  **storage-only minimum-rule cell (ours) with an as-built analog compute-in-memory cell (theirs)**, so it is not a
  like-for-like density gap.
* **Grid-unit (GU) definition caveat.** The SKY130 grid unit uses standard-cell track pitches (0.46 x 0.34 um = 0.156 um2).
  With the minimum met1 pitch (0.28 um) the binary cell is 3.75 GU instead of 3.09 GU (+21%), so every GU figure derived
  from SKY130 is ~21% optimistic against that definition.
* **Energy.** Read phase-major (one bit plane over all rows, then the next): a one-hot bit costs the same as a binary
  bit (282-302 vs 283 fJ at R=512, full swing). Reading the b phases of one row back to back costs 2.6-10x more,
  because the select lines toggle on every read.
* **rom.py:** new measured corners `sky130_1l` / `sky130_2l` (h_cpp=1.5, t_over=1, L=1/2) and a `SKY130_MEASURED`
  table. The existing corners are unchanged. Per bit with periphery, `sky130_2l` gives binary 3.75 GU, b=2 2.88,
  b=3 3.23, b=4 4.39 (1.30x / 1.16x / 0.85x vs binary). Central gives 1.45x / 1.42x. The new corners are selectable
  with `opentalas estimate --arch stream-rom --corner sky130_1l|sky130_2l`, **as optimistic sensitivities only**: under
  them the Taalas HC1 configuration is predicted at ~497 mm2 against the real ~815 mm2 (`central` is the primary corner).

## 2. Cell topology (all variants)

* One NMOS per cell, W=0.42 um, L=0.15 um; the gate is the poly wordline.
* Two rows share the drain contact, which is the bitline. Each source is private and is the programmed node: it is
  via-connected to one of S-1 select lines or left open (value 0). Binary (S=2) is the same cell with one "line",
  the per-column GND.
* Pairs are isolated by a 0.27 um diffusion break, so a pair is 1.38 um tall: 0.69 um = 1.5 CPP per row, at the
  minimum allowed by poly.7 (0.25), licon.11 (0.055) and difftap.3 (0.27). A dummy-gate isolation variant would be
  1.29 um per pair (-6.5% for every variant) but leaks between lines. It was not drawn.
* Routing styles:
  - **m1:** BL plus S-1 lines on met1 (0.325 um pitch inside a column, 0.37 um across columns). A li1 source strap
    runs under all of them; the programming via is an mcon.
  - **lim2:** li1 lines beside the diffusion and met2 lines (BL on met2), with a met1 strap per source row; the
    programming via is an mcon (down to li1) or a via1 (up to met2). One strap layer can reach at most one line layer
    below it and one above it: a line on a further layer needs a via stack through a line layer, which blocks that
    track.
  - **lim24:** adds a met3 strap per source row, reached through a riser (via1 + via2 on one met2 track), and met4
    lines reached by via3.

## 3. Layout (MEASURED)

Verification:
* KLayout sky130A_mr.drc (FEOL + BEOL + offgrid): 0 violations on all 16 cells.
* Magic drc(full): 0 violations on all 16 cells.
* The KLayout deck does not check licon-to-gate, diffusion enclosure of licon, poly endcap/extension or latch-up.
  Deliberate errors confirmed this; Magic flags them, so Magic is the FEOL authority. A mutation test (gate moved
  0.04 um) confirmed that Magic catches licon.11 and poly.7 inside the tile.
* Connectivity: Magic extracted every programmed 8x8 array and a script checked that 64/64 transistors have their source
  on the select line their stored value calls for (open for value 0). A deliberately wrong via was caught. This is
  extraction plus a script, **not LVS** (no schematic-vs-layout comparison). The Magic DRC logs are not saved in `out/`.

| variant | S | line layers | cell W x H (um) | um2/cell | um2/bit | GU/cell | GU/bit | vs binary | 8x8 incl. tap row (um2) | 8x8 um2/bit |
|---|---|---|---|---|---|---|---|---|---|---|
| bin_m1 | 2 | met1 | 0.700 x 0.690 | 0.483 | 0.483 | 3.09 | 3.09 | 1.00x | 5.60 x 6.20 = 34.7 | 0.542 |
| s3_m1 | 3 | met1 | 1.020 x 0.690 | 0.704 | 0.444 | 4.50 | 2.84 | 1.09x | 8.16 x 6.20 = 50.6 | 0.499 |
| s4_m1 | 4 | met1 | 1.345 x 0.690 | 0.928 | 0.464 | 5.93 | 2.97 | 1.04x | 10.76 x 6.20 = 66.7 | 0.521 |
| s8_m1 | 8 | met1 | 2.645 x 0.690 | 1.825 | 0.608 | 11.67 | 3.89 | 0.79x | 21.16 x 6.20 = 131.2 | 0.683 |
| s3_lim2 | 3 | li1+met2 | 0.860 x 0.690 | 0.593 | 0.374 | 3.79 | 2.39 | 1.29x | 6.94 x 6.20 = 43.0 | 0.424 |
| s4_lim2 | 4 | li1+met2 | 1.040 x 0.690 | 0.718 | 0.359 | 4.59 | 2.29 | 1.35x | 8.33 x 6.20 = 51.6 | 0.403 |
| s8_lim2 | 8 | li1+met2 | 1.720 x 0.690 | 1.187 | 0.396 | 7.59 | 2.53 | 1.22x | 13.77 x 6.20 = 85.4 | 0.445 |
| s8_lim24 | 8 | li1+met2+met4 | 1.560 x 0.690 | 1.076 | 0.359 | 6.88 | 2.29 | 1.35x | 12.52 x 6.20 = 77.6 | 0.404 |

The 8x8 overhead (1.12x) is the single 0.68 um tap row. In a large array Magic's LU.2 rule (n-diff within 15 um of a
p-tap) needs a tap row every ~43 rows: about 2-3%.

Model comparison at 130nm (GU/bit, cell only):

| S | opt | central | pess | fit sky130_1l | fit sky130_2l | measured (m1 / lim2 / lim24) |
|---|---|---|---|---|---|---|
| 2 | 2.00 | 6.00 | 11.32 | 3.00 | 3.00 | 3.09 |
| 3 | 1.26 | 3.79 | 8.93 | 2.84 | 1.89 | 2.84 / 2.39 |
| 4 | 1.50 | 4.00 | 8.49 | 3.00 | 2.25 | 2.97 / 2.29 |
| 8 | 1.67 | 4.00 | 9.43 | 4.00 | 2.50 | 3.89 / 2.53 / 2.29 |

The fitted corners reproduce the measured cells within 3%, except S=3 two-layer (+27%... model 1.89 vs 2.39 is
optimistic) and S=8 three-layer (-8%).

Extracted wire capacitance per row (Magic, fF):

| variant | BL | worst select line (incl. straps) |
|---|---|---|
| m1 variants | 0.156 | 0.17-0.37 |
| lim2 variants | 0.21 | 0.26-0.43 |
| lim24 | 0.225 | 0.57 |

Wordline wire per column: 0.07 fF (binary) to 0.42 fF (s8_m1). Junction caps come from the BSIM model using the
extracted AD = 0.0588 um2 (shared drain) and AS = 0.1113 um2.

**Periphery (ESTIMATE, not laid out).** Unit = sky130_fd_sc_hd inv_1/inv_2 footprint, 3.75 um2.
* Precharge + sense inverter: ~7.5 um2 per column.
* One W=1/1 um driver per select line per column: (S-1) x 3.75 um2. At R=512 this is 3-6% of the column. Because
  the phase pattern is identical in every column, the lines can instead be tied to S-1 global drivers (~0 per
  column); the macro factor is then 1.04-1.06 including taps.
* Row decoder / wordline drivers: about 15 um2 per row. That is ~50% for a 64-column binary macro and ~12% for a
  256-column one, about the same for every variant per bit.

## 4. SPICE (MEASURED)

**Testbench.** One column of R rows with R full transistors. Bitline and select lines are RC ladders: wire C from
extraction; wire R from sheet resistance (li1 12.8, met1/met2 0.125, met3/met4 0.047 ohm/sq). Periphery: a W=1 um
precharge PMOS, a sense inverter, and W=1/1 um select-line drivers at row 0; binary's GND line is hard-tied.
The active row is the far end. Three columns per netlist:
* read-1: the active cell's line is low;
* read-0-open: the active cell is unconnected, and every other cell is on a low line (maximum leakage);
* read-0-high: the active cell's line is high, others on low lines.

The cell reported is the most resistive one (an li1 line where one exists).

**Read delay** (wordline 50% to sense-output 50%, ns). Every hold case at every corner stayed correct: sense output
at most 1 mV, bitline at least 1.798 V.

| variant | R | tt -40 | tt 27 | tt 125 | ss -40 | ss 27 | ss 125 | ff -40 | ff 27 | ff 125 |
|---|---|---|---|---|---|---|---|---|---|---|
| bin_m1 | 128 | 0.33 | 0.34 | 0.35 | 0.47 | 0.48 | 0.49 | 0.25 | 0.26 | 0.28 |
| bin_m1 | 256 | 0.59 | 0.60 | 0.63 | 0.83 | 0.84 | 0.86 | 0.45 | 0.47 | 0.50 |
| bin_m1 | 512 | 1.12 | 1.15 | 1.20 | 1.54 | 1.57 | 1.63 | 0.88 | 0.92 | 0.97 |
| s3_m1 | 128 | 0.37 | 0.39 | 0.41 | 0.53 | 0.55 | 0.57 | 0.28 | 0.30 | 0.32 |
| s3_m1 | 512 | 1.25 | 1.31 | 1.40 | 1.75 | 1.81 | 1.91 | 0.97 | 1.03 | 1.11 |
| s4_m1 | 128 | 0.37 | 0.39 | 0.41 | 0.53 | 0.55 | 0.57 | 0.28 | 0.30 | 0.32 |
| s4_m1 | 256 | 0.66 | 0.69 | 0.73 | 0.94 | 0.97 | 1.02 | 0.50 | 0.54 | 0.58 |
| s4_m1 | 512 | 1.25 | 1.31 | 1.40 | 1.75 | 1.81 | 1.91 | 0.97 | 1.03 | 1.11 |
| s8_m1 | 128 | 0.37 | 0.39 | 0.40 | 0.53 | 0.55 | 0.57 | 0.28 | 0.29 | 0.32 |
| s8_m1 | 512 | 1.25 | 1.31 | 1.39 | 1.75 | 1.80 | 1.90 | 0.97 | 1.03 | 1.11 |
| s3_lim2 | 512 | 1.41 | 1.49 | 1.59 | 1.97 | 2.04 | 2.16 | 1.10 | 1.18 | 1.27 |
| s4_lim2 | 128 | 0.85 | 0.83 | 0.81 | 1.17 | 1.11 | 1.06 | 0.67 | 0.67 | 0.66 |
| s4_lim2 | 256 | 2.26 | 2.18 | 2.06 | 3.00 | 2.79 | 2.61 | 1.86 | 1.81 | 1.72 |
| s4_lim2 | 512 | 6.91 | 6.55 | 6.03 | 8.73 | 8.06 | 7.36 | 5.89 | 5.61 | 5.16 |
| s8_lim2 | 512 | 6.73 | 6.38 | 5.85 | 8.56 | 7.90 | 7.20 | 5.69 | 5.42 | 4.98 |
| s8_lim24 | 512 | 6.44 | 6.08 | 5.55 | 8.32 | 7.65 | 6.94 | 5.38 | 5.10 | 4.66 |
| s4_lim2 + met3 strap / 64 rows | 512 | 1.35 | 1.43 | 1.53 | 1.89 | 1.96 | 2.10 | 1.05 | 1.12 | 1.22 |
| s8_lim2 + met3 strap / 64 rows | 512 | 1.35 | 1.43 | 1.53 | 1.89 | 1.96 | 2.09 | 1.05 | 1.12 | 1.22 |
| s8_lim24 + met3 strap / 64 rows | 512 | 1.39 | 1.46 | 1.56 | 1.94 | 2.01 | 2.14 | 1.08 | 1.15 | 1.25 |

* s3_lim2's phase-0 read uses its met2 line; its li1 line (phase 1) takes 7.55 ns at ss/125 C.
* The remaining phases of every multi-bit cell (R=512, ss/ff 125 C) behave the same as phase 0: met1 1.90-1.91 ns,
  li1 lines 7.0-7.6 ns.
* met1 one-hot columns are 11-17% slower than binary (the select-line driver is in series). li1 lines are 5-6x
  slower at R=512; a met3 strap every 64 rows brings them to 1.3x binary.

**Long columns** (seg=32 ladders, 20 ns evaluate window; delay ns / minimum hold bitline V):

| variant | R=1024 ss125 | R=1024 ff125 | R=2048 ss125 | R=2048 ff125 | R=4096 ss125 |
|---|---|---|---|---|---|
| bin_m1 | 3.28/1.80 | 2.01/1.80 | 7.03/1.80 | 4.47/1.79 | 16.40/1.80 |
| s4_m1 | 3.81/1.80 | 2.28/1.80 | 8.00/1.80 | 4.94/1.79 | 18.15/1.80 |
| s8_m1 | 3.79/1.80 | 2.26/1.80 | 7.95/1.80 | 4.90/1.79 | 17.99/1.80 |
| s3_lim2 | 4.33/1.80 | 2.60/1.80 | 9.12/1.80 | 5.67/1.79 | - |
| s4_lim2 (unstrapped) | FAIL/1.80 | 17.19/1.80 | FAIL/1.80 | FAIL/1.80 | FAIL/1.80 |
| s8_lim2 (unstrapped) | FAIL/1.80 | 16.36/1.80 | FAIL/1.80 | FAIL/1.79 | - |
| s8_lim24 (unstrapped) | FAIL/1.80 | 14.83/1.80 | FAIL/1.80 | FAIL/1.80 | - |

FAIL means the read-1 did not reach the sense threshold within 20 ns. Hold never fails: leakage does not limit R.
Maximum R at the worst corner within a 20 ns window: binary and m1 one-hot ≥ 4096 (delay only; no 4096-row
functional run); unstrapped li1+met2 512 (1024 at ff only); strapped li1+met2 behaves like m1 with about 1.3x the
delay.

**Functional bit-plane readout** (random data, select lines switching between cycles; every row x phase at R=64, **12
sampled rows** at R=512):
* PASS for all 8 variants at R=64, T=3 ns, at ss/125, ff/-40, ff/125 and tt/27 C (64-192 reads each).
* PASS for bin/s3/s4/s8_m1 at R=512 ss/125, T=4 ns, in both row-major and phase-major order (12 sampled rows).
* Unstrapped li1 variants at R=512:
  - T=4 ns: FAIL. Only slow 1s are misread (4-14 per run); no 0 was ever misread.
  - T=12 ns: s4_lim2 and s8_lim2 PASS. s3_lim2 and s8_lim24 miss one far-end li1 read each, which needs ~7.5 ns
    against a ~7 ns wordline window.
* Strapped li1 variants at R=512 ss/125: FAIL at T=4 ns (delay ~2.1 ns against a ~2.1 ns window), PASS at T=5 ns.

The checker's negative control (T=0.45 ns) fails as it should.

**Energy per bit at tt/27 C** (fJ; E_BL = full-swing bitline recharge x 0.5 for 50% ones):

| variant | R | C_BL fF | E/bit phase-major | E/bit row-major | phase-major, 200 mV swing | E per select-line toggle |
|---|---|---|---|---|---|---|
| bin_m1 | 128 | 52.7 | 92.9 | 92.9 | 11.2 | - |
| bin_m1 | 512 | 168.0 | 282.7 | 282.7 | 31.8 | - |
| s3_m1 | 512 | 168.1 | 281.6 | 845.6 | 33.0 | 565 |
| s4_m1 | 512 | 168.1 | 282.4 | 1131.6 | 33.7 | 567 |
| s8_m1 | 128 | 52.8 | 97.3 | 737.2 | 17.2 | 184 |
| s8_m1 | 512 | 168.1 | 286.3 | 2721.3 | 37.6 | 697 |
| s4_lim2 | 512 | 162.3* | 295.0 | 1271.3 | 32.6 | 652 |
| s8_lim2 | 512 | 162.2* | 298.4 | 2907.2 | 36.2 | 747 |
| s8_lim24 | 512 | 163.0* | 301.5 | 3612.0 | 37.6 | 948 |

\* The unstrapped li1 bitline had not fully discharged by the end of the window, so C_BL is underestimated (about
176 fF expected). Its slow fall also raises sense-inverter crowbar energy to ~29 fJ.

## 5. rom.py changes

* New corners `sky130_1l` (h_cpp 1.5, t_over 1, L 1) and `sky130_2l` (L 2), each with periphery 1.25 and driver 24 GU
  per line per 512-row column (both ESTIMATES).
* New `SKY130_MEASURED` table (including the lim24 cell), `ANKHDJET_CELL_UM2`, and a `measured_sky130(states)`
  helper. `calibration_check()` now returns `sky130_measured`, `sky130_binary_gu` and `sky130_ternary_vs_ankhdjet`.
* `stream_rom.DATAPATH_FACTOR` gets entries for the new corners (= central). The CLI `--corner` option now accepts
  `sky130_1l` and `sky130_2l`.
* New test `tests/test_arch_model.py::test_sky130_measured_cells`.
* opt/central/pess are left untouched, so existing tables are unchanged. The measurement says:
  - central overstates the binary cell ~2x and therefore the one-hot advantage;
  - pess (Ankhdjet as built) is ~3.7x a minimum binary cell;
  - opt's binary (2 GU) is below what via programming allows (3.09 GU). 2 GU needs one contacted pitch per row,
    which only diffusion- or implant-programmed ROM reaches.

Llama-3.1-8B at N6, 2.78 bpw ECSQ (3/6-mix quality, block linears) with the **8-bit embedding / LM head of the quality study**
(3.46 bpw all-in), 150 tok/s, int8 KV in LPDDR at 4K context, max die 858 mm2, 100k units, unit cost with mask NRE
(`opentalas estimate --arch stream-rom`, regenerated 2026-11-26 after the review; the earlier table below it used a
2.78-bit embedding and gave central 433 mm2 / $261, one-hot b=2 303 mm2 / $210 and sky130_2l 223 / 175 / 194 mm2):

| corner | binary | one-hot b=2 | one-hot b=3 |
|---|---|---|---|
| central (primary) | 536 mm2, $310 | 374 mm2, $237 | 381 mm2, $239 |
| sky130_2l (optimistic sensitivity; b=2 needs an undrawn strap) | 275 mm2, $201 | 214 mm2, $182 | 239 mm2, $189 |

The `sky130_*` rows are lower bounds, not predictions (Section 1: the corner is inconsistent with the Taalas anchor); do not
quote 175 mm2 / $170. Adding the assumed engineering NRE, the central binary chip costs $610 per unit at 100k.

## 6. Transfer to FinFET (N6) — reasoning, not simulated

* The 1.5-CPP row probably transfers: two gates plus one single-diffusion break (1 CPP on the fixed poly grid) per
  pair.
* Binary width is set by fins: 1-2 fins plus a fin cut is ~3 fin pitches = 90 nm, about 2.25 metal tracks. As in
  SKY130, the binary cell is front-end-limited, with BL + GND fitting for free.
* One-hot line layers are capped at about 2 per strap layer (one below the strap, one above).
  - Self-aligned vias remove the landing-pad overhead, which helps one-hot.
  - Strict via-to-via spacing and double-patterning colouring at ~40 nm pitch hurt it.
  - The li1-like local-interconnect layer (M0/MD) is also resistive.
* Expect at most ~1.3x per bit for b=2-3 at N6, with b≥4 losing. Ankhdjet's own ASAP7 estimate (2.5x their SKY130 GU
  count) remains a warning that GU transfer may be optimistic for every cell; central (about 2x the measured binary
  cell) is the conservative choice until a FinFET data point exists.

## 7. Limitations and doubts

* No Monte Carlo or mismatch, only global corners. Sensing is a full-swing inverter: margins are about 0.9 V, so a
  latch sense amp would work, but energy at reduced swing is only estimated (200 mV column).
* Not laid out:
  - the periphery (decoders, wordline drivers, select-line drivers, sense amps);
  - the li1-strap rows (~3% ESTIMATE). For s8_lim2 three met3 straps need ~1.8 um in a 1.72 um column; met3 + met4
    would be needed. lim24 cannot strap li1 at all without met5.
* Wire R is from sheet resistance; vias are ignored except a 20 ohm strap stack. Poly wordline RC is not modelled
  (an ideal edge per column). Select-line C uses the worst per-row value for every line (slightly pessimistic).
* Periphery design rules only. SRAM core rules (areaid.ce) would shrink every variant. No foundry sign-off deck.
* The main sweep used `.tran 5p`; later sets used a 40 ps max step (checked: under 1% difference).
* Only the storage readout was tested. Taalas-style "compute in cell" (lines carrying analog products) was not.
