### Layout (DRC-clean: KLayout sky130A_mr.drc 0 violations, Magic drc(full) 0 violations)

| variant | S | bits/cell | line layers | cell W x H (um) | um2/cell | um2/bit | GU/cell | GU/bit | density vs binary | 8x8 array incl. tap row (um2) | 8x8 um2/bit |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bin_m1 | 2 | 1.00 | met1 | 0.700 x 0.690 | 0.483 | 0.483 | 3.09 | 3.09 | 1.00x | 5.60 x 6.20 = 34.7 | 0.542 |
| s3_m1 | 3 | 1.58 | met1 | 1.020 x 0.690 | 0.704 | 0.444 | 4.50 | 2.84 | 1.09x | 8.16 x 6.20 = 50.6 | 0.499 |
| s4_m1 | 4 | 2.00 | met1 | 1.345 x 0.690 | 0.928 | 0.464 | 5.93 | 2.97 | 1.04x | 10.76 x 6.20 = 66.7 | 0.521 |
| s8_m1 | 8 | 3.00 | met1 | 2.645 x 0.690 | 1.825 | 0.608 | 11.67 | 3.89 | 0.79x | 21.16 x 6.20 = 131.2 | 0.683 |
| s3_lim2 | 3 | 1.58 | li1+met2 | 0.860 x 0.690 | 0.593 | 0.374 | 3.79 | 2.39 | 1.29x | 6.94 x 6.20 = 43.0 | 0.424 |
| s4_lim2 | 4 | 2.00 | li1+met2 | 1.040 x 0.690 | 0.718 | 0.359 | 4.59 | 2.29 | 1.35x | 8.33 x 6.20 = 51.6 | 0.403 |
| s8_lim2 | 8 | 3.00 | li1+met2 | 1.720 x 0.690 | 1.187 | 0.396 | 7.59 | 2.53 | 1.22x | 13.77 x 6.20 = 85.4 | 0.445 |
| s8_lim24 | 8 | 3.00 | li1+met2+met4 | 1.560 x 0.690 | 1.076 | 0.359 | 6.88 | 2.29 | 1.35x | 12.52 x 6.20 = 77.6 | 0.404 |

Model (rom.py, 130nm, cell only, no periphery), GU/bit:

| S | opt | central | pess | fit sky130_1l | fit sky130_2l | measured (m1 / lim2) |
|---|---|---|---|---|---|---|
| 2 | 2.00 | 6.00 | 11.32 | 3.00 | 3.00 | 3.09 |
| 3 | 1.26 | 3.79 | 8.93 | 2.84 | 1.89 | 2.84 / 2.39 |
| 4 | 1.50 | 4.00 | 8.49 | 3.00 | 2.25 | 2.97 / 2.29 |
| 8 | 1.67 | 4.00 | 9.43 | 4.00 | 2.50 | 3.89 / 2.53 / 2.29 |

Extracted wire capacitance per row (Magic, fF; device junctions come from the BSIM model):

| variant | BL | worst SL (incl. li/met1 straps) | WL wire per column |
|---|---|---|---|
| bin_m1 | 0.1551 | 0.1657 | 0.0723 |
| s3_m1 | 0.1555 | 0.2366 | 0.1294 |
| s4_m1 | 0.1557 | 0.2641 | 0.1873 |
| s8_m1 | 0.1558 | 0.3741 | 0.419 |
| s3_lim2 | 0.2087 | 0.2586 | 0.1073 |
| s4_lim2 | 0.2094 | 0.3309 | 0.1377 |
| s8_lim2 | 0.2103 | 0.4256 | 0.2614 |
| s8_lim24 | 0.2254 | 0.5741 | 0.2371 |

Periphery ESTIMATE per column (not laid out). Unit = sky130_fd_sc_hd inv_1/inv_2 footprint 1.38 x 2.72 =
3.75 um2. Precharge PMOS + sense inverter ~ 2 units; one W=1/1 um driver per select line per column
(S-1 units), or ~0 if the lines of all columns are tied to S-1 global drivers (the phase pattern is the
same for every column); substrate tap row (0.68 um) every <= 43 rows (Magic LU.2: n-diff within 15 um of a tap).

| variant | R | column cell area um2 | precharge+sense um2 | per-column SL drivers um2 | periphery/column | factor (per-col drivers, tap/32 rows) | factor (global drivers) |
|---|---|---|---|---|---|---|---|
| bin_m1 | 256 | 124 | 7.5 | 0.0 | 6.1% | 1.091 | 1.091 |
| bin_m1 | 512 | 247 | 7.5 | 0.0 | 3.0% | 1.061 | 1.061 |
| s3_m1 | 256 | 180 | 7.5 | 7.5 | 8.3% | 1.114 | 1.072 |
| s3_m1 | 512 | 360 | 7.5 | 7.5 | 4.2% | 1.072 | 1.052 |
| s4_m1 | 256 | 238 | 7.5 | 11.2 | 7.9% | 1.110 | 1.062 |
| s4_m1 | 512 | 475 | 7.5 | 11.2 | 3.9% | 1.070 | 1.047 |
| s8_m1 | 256 | 467 | 7.5 | 26.2 | 7.2% | 1.103 | 1.047 |
| s8_m1 | 512 | 934 | 7.5 | 26.2 | 3.6% | 1.067 | 1.039 |
| s3_lim2 | 256 | 152 | 7.5 | 7.5 | 9.9% | 1.130 | 1.080 |
| s3_lim2 | 512 | 304 | 7.5 | 7.5 | 4.9% | 1.080 | 1.055 |
| s4_lim2 | 256 | 184 | 7.5 | 11.2 | 10.2% | 1.133 | 1.072 |
| s4_lim2 | 512 | 367 | 7.5 | 11.2 | 5.1% | 1.082 | 1.051 |
| s8_lim2 | 256 | 304 | 7.5 | 26.2 | 11.1% | 1.142 | 1.055 |
| s8_lim2 | 512 | 608 | 7.5 | 26.2 | 5.6% | 1.086 | 1.043 |
| s8_lim24 | 256 | 276 | 7.5 | 26.2 | 12.2% | 1.153 | 1.058 |
| s8_lim24 | 512 | 551 | 7.5 | 26.2 | 6.1% | 1.092 | 1.044 |

Row decoder / WL drivers (shared by all columns of a macro) are not included; at 0.69 um row pitch they
add ~15 um2 per row, i.e. 12-50% for a 64-column binary macro and less for wider macros/columns.

### SPICE: read delay (WL 50% -> sense-inverter output 50%, ns), far-end row, worst-case data

| variant | R | tt -40C | tt 27C | tt 125C | ss -40C | ss 27C | ss 125C | ff -40C | ff 27C | ff 125C |
|---|---|---|---|---|---|---|---|---|---|---|
| bin_m1 | 128 | 0.33 | 0.34 | 0.35 | 0.47 | 0.48 | 0.49 | 0.25 | 0.26 | 0.28 |
| bin_m1 | 256 | 0.59 | 0.60 | 0.63 | 0.83 | 0.84 | 0.86 | 0.45 | 0.47 | 0.50 |
| bin_m1 | 512 | 1.12 | 1.15 | 1.20 | 1.54 | 1.57 | 1.63 | 0.88 | 0.92 | 0.97 |
| s3_m1 | 128 | 0.37 | 0.39 | 0.41 | 0.53 | 0.55 | 0.57 | 0.28 | 0.30 | 0.32 |
| s3_m1 | 256 | 0.66 | 0.69 | 0.73 | 0.94 | 0.97 | 1.02 | 0.50 | 0.54 | 0.58 |
| s3_m1 | 512 | 1.25 | 1.31 | 1.40 | 1.75 | 1.81 | 1.91 | 0.97 | 1.03 | 1.11 |
| s4_m1 | 128 | 0.37 | 0.39 | 0.41 | 0.53 | 0.55 | 0.57 | 0.28 | 0.30 | 0.32 |
| s4_m1 | 256 | 0.66 | 0.69 | 0.73 | 0.94 | 0.97 | 1.02 | 0.50 | 0.54 | 0.58 |
| s4_m1 | 512 | 1.25 | 1.31 | 1.40 | 1.75 | 1.81 | 1.91 | 0.97 | 1.03 | 1.11 |
| s8_m1 | 128 | 0.37 | 0.39 | 0.40 | 0.53 | 0.55 | 0.57 | 0.28 | 0.29 | 0.32 |
| s8_m1 | 256 | 0.66 | 0.69 | 0.73 | 0.94 | 0.97 | 1.01 | 0.50 | 0.53 | 0.58 |
| s8_m1 | 512 | 1.25 | 1.31 | 1.39 | 1.75 | 1.80 | 1.90 | 0.97 | 1.03 | 1.11 |
| s3_lim2 | 128 | 0.42 | 0.43 | 0.45 | 0.59 | 0.61 | 0.64 | 0.31 | 0.33 | 0.36 |
| s3_lim2 | 256 | 0.74 | 0.78 | 0.83 | 1.05 | 1.09 | 1.14 | 0.57 | 0.61 | 0.65 |
| s3_lim2 | 512 | 1.41 | 1.49 | 1.59 | 1.97 | 2.04 | 2.16 | 1.10 | 1.18 | 1.27 |
| s4_lim2 | 128 | 0.85 | 0.83 | 0.81 | 1.17 | 1.11 | 1.06 | 0.67 | 0.67 | 0.66 |
| s4_lim2 | 256 | 2.26 | 2.18 | 2.06 | 3.00 | 2.79 | 2.61 | 1.86 | 1.81 | 1.72 |
| s4_lim2 | 512 | 6.91 | 6.55 | 6.03 | 8.73 | 8.06 | 7.36 | 5.89 | 5.61 | 5.16 |
| s8_lim2 | 128 | 0.84 | 0.82 | 0.79 | 1.16 | 1.10 | 1.05 | 0.66 | 0.66 | 0.65 |
| s8_lim2 | 256 | 2.21 | 2.13 | 2.01 | 2.95 | 2.75 | 2.57 | 1.81 | 1.76 | 1.67 |
| s8_lim2 | 512 | 6.73 | 6.38 | 5.85 | 8.56 | 7.90 | 7.20 | 5.69 | 5.42 | 4.98 |
| s8_lim24 | 128 | 0.83 | 0.81 | 0.79 | 1.16 | 1.10 | 1.05 | 0.65 | 0.65 | 0.63 |
| s8_lim24 | 256 | 2.16 | 2.07 | 1.95 | 2.92 | 2.71 | 2.53 | 1.75 | 1.70 | 1.61 |
| s8_lim24 | 512 | 6.44 | 6.08 | 5.55 | 8.32 | 7.65 | 6.94 | 5.38 | 5.10 | 4.66 |

### SPICE: hold margin (read-0 columns, every other cell on a LOW line) and correctness

| variant | R | min BL in hold cases over 20 ns (V, corner) | worst droop (V) | max sense-out in hold (V) | all 9 corners correct |
|---|---|---|---|---|---|
| bin_m1 | 128 | 1.810 (ff 125C) | -0.010 | 0.001 | yes |
| bin_m1 | 256 | 1.803 (ff 125C) | -0.003 | 0.001 | yes |
| bin_m1 | 512 | 1.798 (ff 125C) | 0.002 | 0.001 | yes |
| s3_m1 | 128 | 1.810 (ff 125C) | -0.010 | 0.001 | yes |
| s3_m1 | 256 | 1.803 (ff 125C) | -0.003 | 0.001 | yes |
| s3_m1 | 512 | 1.798 (ff 125C) | 0.002 | 0.001 | yes |
| s4_m1 | 128 | 1.810 (ff 125C) | -0.010 | 0.001 | yes |
| s4_m1 | 256 | 1.803 (ff 125C) | -0.003 | 0.001 | yes |
| s4_m1 | 512 | 1.798 (ff 125C) | 0.002 | 0.001 | yes |
| s8_m1 | 128 | 1.810 (ff 125C) | -0.010 | 0.001 | yes |
| s8_m1 | 256 | 1.803 (ff 125C) | -0.003 | 0.001 | yes |
| s8_m1 | 512 | 1.798 (ff 125C) | 0.002 | 0.001 | yes |
| s3_lim2 | 128 | 1.809 (ff 125C) | -0.009 | 0.001 | yes |
| s3_lim2 | 256 | 1.803 (ff 125C) | -0.003 | 0.001 | yes |
| s3_lim2 | 512 | 1.798 (ff 125C) | 0.002 | 0.001 | yes |
| s4_lim2 | 128 | 1.809 (ff 125C) | -0.009 | 0.001 | yes |
| s4_lim2 | 256 | 1.803 (ff 125C) | -0.003 | 0.001 | yes |
| s4_lim2 | 512 | 1.798 (ff 125C) | 0.002 | 0.001 | yes |
| s8_lim2 | 128 | 1.809 (ff 125C) | -0.009 | 0.001 | yes |
| s8_lim2 | 256 | 1.802 (ff 125C) | -0.002 | 0.001 | yes |
| s8_lim2 | 512 | 1.798 (ff 125C) | 0.002 | 0.001 | yes |
| s8_lim24 | 128 | 1.809 (ff 125C) | -0.009 | 0.001 | yes |
| s8_lim24 | 256 | 1.802 (ff 125C) | -0.002 | 0.001 | yes |
| s8_lim24 | 512 | 1.799 (ff 125C) | 0.001 | 0.001 | yes |

### SPICE: energy per bit read at tt 27C (fJ)

E_BL = full-swing recharge of a discharged BL x 0.5 (half the bits are 1). E_WL = active cell gate + WL wire
per column. E_SL = energy to toggle one select line (rising), measured from its driver supply.
Phase-major order (all rows of phase p, then p+1): lines toggle once per R reads. Row-major order
(b phases of one row back to back): about half the S-1 lines toggle on every read.

| variant | R | C_BL (fF) | 0.5 E_BL | E_WL | E_sense | E_SL per line toggle | E/bit phase-major | E/bit row-major | E/bit phase-major, 200 mV swing |
|---|---|---|---|---|---|---|---|---|---|
| bin_m1 | 128 | 52.7 | 85.4 | 1.69 | 5.84 | 0.0 | 92.9 | 92.9 | 11.2 |
| bin_m1 | 256 | 101.7 | 164.8 | 1.62 | 6.81 | 0.0 | 173.2 | 173.2 | 19.9 |
| bin_m1 | 512 | 168.0 | 272.1 | 1.52 | 9.09 | 0.0 | 282.7 | 282.7 | 31.8 |
| s3_m1 | 128 | 52.8 | 85.5 | 1.74 | 4.02 | 149.1 | 92.4 | 240.3 | 12.4 |
| s3_m1 | 256 | 101.8 | 164.9 | 1.66 | 4.81 | 280.5 | 172.5 | 451.9 | 21.1 |
| s3_m1 | 512 | 168.1 | 272.3 | 1.60 | 6.63 | 565.1 | 281.6 | 845.6 | 33.0 |
| s4_m1 | 128 | 52.8 | 85.5 | 1.93 | 4.02 | 146.6 | 93.2 | 311.4 | 13.1 |
| s4_m1 | 256 | 101.9 | 165.0 | 1.85 | 4.81 | 287.4 | 173.3 | 602.8 | 21.9 |
| s4_m1 | 512 | 168.1 | 272.3 | 1.79 | 6.63 | 567.2 | 282.4 | 1131.6 | 33.7 |
| s8_m1 | 128 | 52.8 | 85.5 | 2.68 | 4.02 | 184.3 | 97.3 | 737.2 | 17.2 |
| s8_m1 | 256 | 101.9 | 165.0 | 2.60 | 4.81 | 353.4 | 177.2 | 1409.3 | 25.8 |
| s8_m1 | 512 | 168.1 | 272.3 | 2.54 | 6.63 | 697.1 | 286.3 | 2721.3 | 37.6 |
| s3_lim2 | 128 | 59.8 | 96.9 | 1.66 | 4.12 | 158.3 | 103.9 | 260.9 | 13.7 |
| s3_lim2 | 256 | 114.4 | 185.3 | 1.57 | 5.04 | 298.7 | 193.1 | 490.7 | 23.3 |
| s3_lim2 | 512 | 176.5 | 285.9 | 1.52 | 7.14 | 601.6 | 295.8 | 896.2 | 34.5 |
| s4_lim2 | 128 | 59.9 | 97.0 | 1.59 | 5.41 | 175.0 | 106.1 | 366.5 | 14.4 |
| s4_lim2 | 256 | 114.5 | 185.5 | 1.51 | 10.44 | 343.4 | 199.5 | 712.6 | 24.1 |
| s4_lim2 | 512 | 162.3 | 262.9 | 1.48 | 28.68 | 652.2 | 295.0 | 1271.3 | 32.6 |
| s8_lim2 | 128 | 60.0 | 97.2 | 1.99 | 5.41 | 206.1 | 110.3 | 825.9 | 18.4 |
| s8_lim2 | 256 | 114.7 | 185.8 | 1.91 | 10.45 | 396.4 | 203.6 | 1585.6 | 28.0 |
| s8_lim2 | 512 | 162.2 | 262.8 | 1.89 | 28.68 | 746.8 | 298.4 | 2907.2 | 36.2 |
| s8_lim24 | 128 | 61.8 | 100.2 | 1.90 | 5.49 | 269.3 | 114.9 | 1050.1 | 20.4 |
| s8_lim24 | 256 | 118.0 | 191.1 | 1.82 | 10.63 | 520.6 | 210.7 | 2025.6 | 30.2 |
| s8_lim24 | 512 | 163.0 | 264.1 | 1.80 | 29.09 | 947.7 | 301.5 | 3612.0 | 37.6 |

### SPICE: long columns (seg=32 ladders), read delay ns / min hold BL V

| variant | R=1024 ss 125C | R=1024 ff 125C | R=2048 ss 125C | R=2048 ff 125C | R=4096 ss 125C | R=4096 ff 125C |
|---|---|---|---|---|---|---|
| bin_m1 | 3.28/1.80 | 2.01/1.80 | 7.03/1.80 | 4.47/1.79 | 16.40/1.80 | - |
| s3_m1 | 3.80/1.80 | 2.27/1.80 | 7.99/1.80 | 4.94/1.79 | - | - |
| s4_m1 | 3.81/1.80 | 2.28/1.80 | 8.00/1.80 | 4.94/1.79 | 18.15/1.80 | - |
| s8_m1 | 3.79/1.80 | 2.26/1.80 | 7.95/1.80 | 4.90/1.79 | 17.99/1.80 | - |
| s3_lim2 | 4.33/1.80 | 2.60/1.80 | 9.12/1.80 | 5.67/1.79 | - | - |
| s4_lim2 | FAIL/1.80 | 17.19/1.80 | FAIL/1.80 | FAIL/1.80 | FAIL/1.80 | - |
| s8_lim2 | FAIL/1.80 | 16.36/1.80 | FAIL/1.80 | FAIL/1.79 | - | - |
| s8_lim24 | FAIL/1.80 | 14.83/1.80 | FAIL/1.80 | FAIL/1.80 | - | - |

### SPICE: li1 lines strapped by met3 every 64 rows (R=512), read delay ns, all hold cases correct?

| variant | tt -40C | tt 27C | tt 125C | ss -40C | ss 27C | ss 125C | ff -40C | ff 27C | ff 125C | min hold BL V |
|---|---|---|---|---|---|---|---|---|---|---|
| s4_lim2s | 1.35 | 1.43 | 1.53 | 1.89 | 1.96 | 2.10 | 1.05 | 1.12 | 1.22 | 1.798 |
| s8_lim24s | 1.39 | 1.46 | 1.56 | 1.94 | 2.01 | 2.14 | 1.08 | 1.15 | 1.25 | 1.799 |
| s8_lim2s | 1.35 | 1.43 | 1.53 | 1.89 | 1.96 | 2.09 | 1.05 | 1.12 | 1.22 | 1.798 |

### SPICE: other phases (R=512)

| variant | phase | corner | delay ns | min hold BL V |
|---|---|---|---|---|
| s3_lim2 | 1 | ff 125C | 5.38 | 1.799 |
| s3_lim2 | 1 | ss 125C | 7.55 | 1.804 |
| s3_m1 | 1 | ff 125C | 1.11 | 1.798 |
| s3_m1 | 1 | ss 125C | 1.91 | 1.804 |
| s4_lim2 | 1 | ff 125C | 5.16 | 1.798 |
| s4_lim2 | 1 | ss 125C | 7.35 | 1.804 |
| s4_m1 | 1 | ff 125C | 1.11 | 1.798 |
| s4_m1 | 1 | ss 125C | 1.91 | 1.804 |
| s8_lim24 | 1 | ff 125C | 4.70 | 1.799 |
| s8_lim24 | 2 | ff 125C | 4.66 | 1.799 |
| s8_lim24 | 1 | ss 125C | 6.98 | 1.804 |
| s8_lim24 | 2 | ss 125C | 6.94 | 1.804 |
| s8_lim2 | 1 | ff 125C | 4.98 | 1.798 |
| s8_lim2 | 2 | ff 125C | 4.98 | 1.798 |
| s8_lim2 | 1 | ss 125C | 7.20 | 1.804 |
| s8_lim2 | 2 | ss 125C | 7.20 | 1.804 |
| s8_m1 | 1 | ff 125C | 1.11 | 1.798 |
| s8_m1 | 2 | ff 125C | 1.11 | 1.798 |
| s8_m1 | 1 | ss 125C | 1.90 | 1.804 |
| s8_m1 | 2 | ss 125C | 1.90 | 1.804 |

### SPICE: functional bit-plane readout with random data

```
PASS bin_m1 R=64 tt 27.0C order=row T=3.0ns reads=64 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[37, 27]
PASS bin_m1 R=64 ff -40.0C order=row T=3.0ns reads=64 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[37, 27]
PASS bin_m1 R=64 ff 125.0C order=row T=3.0ns reads=64 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[37, 27]
PASS bin_m1 R=64 ss 125.0C order=row T=3.0ns reads=64 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[37, 27]
PASS bin_m1 R=512 ss 125.0C order=row T=4.0ns reads=12 mismatches=0 min(OUT|1)=1.793 max(OUT|0)=0.016 value_hist=[273, 239]
PASS s3_m1 R=64 ss 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[28, 12, 24]
PASS bin_m1 R=512 ss 125.0C order=phase T=4.0ns reads=12 mismatches=0 min(OUT|1)=1.793 max(OUT|0)=0.016 value_hist=[273, 239]
PASS s3_m1 R=64 ff -40.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[28, 12, 24]
PASS s3_m1 R=64 ff 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[28, 12, 24]
PASS s4_m1 R=64 ss 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[22, 15, 12, 15]
PASS s3_m1 R=64 tt 27.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[28, 12, 24]
PASS s3_m1 R=512 ss 125.0C order=row T=4.0ns reads=24 mismatches=0 min(OUT|1)=1.623 max(OUT|0)=0.002 value_hist=[182, 164, 166]
PASS s4_m1 R=64 ff -40.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[22, 15, 12, 15]
PASS s4_m1 R=64 ff 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[22, 15, 12, 15]
PASS s4_m1 R=64 tt 27.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[22, 15, 12, 15]
PASS s3_m1 R=512 ss 125.0C order=phase T=4.0ns reads=24 mismatches=0 min(OUT|1)=1.720 max(OUT|0)=0.002 value_hist=[182, 164, 166]
PASS s8_m1 R=64 ss 125.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s8_m1 R=64 ff -40.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s4_m1 R=512 ss 125.0C order=row T=4.0ns reads=24 mismatches=0 min(OUT|1)=1.670 max(OUT|0)=0.002 value_hist=[140, 133, 119, 120]
PASS s8_m1 R=64 tt 27.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s4_m1 R=512 ss 125.0C order=phase T=4.0ns reads=24 mismatches=0 min(OUT|1)=1.669 max(OUT|0)=0.003 value_hist=[140, 133, 119, 120]
PASS s8_m1 R=64 ff 125.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s3_lim2 R=64 ss 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[28, 12, 24]
PASS s3_lim2 R=64 ff 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[28, 12, 24]
PASS s3_lim2 R=64 ff -40.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[28, 12, 24]
PASS s3_lim2 R=64 tt 27.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[28, 12, 24]
PASS s8_m1 R=512 ss 125.0C order=row T=4.0ns reads=36 mismatches=0 min(OUT|1)=1.664 max(OUT|0)=0.003 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
PASS s8_m1 R=512 ss 125.0C order=phase T=4.0ns reads=36 mismatches=0 min(OUT|1)=1.683 max(OUT|0)=0.003 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
PASS s4_lim2 R=64 ss 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[22, 15, 12, 15]
PASS s4_lim2 R=64 ff -40.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[22, 15, 12, 15]
PASS s4_lim2 R=64 ff 125.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[22, 15, 12, 15]
FAIL s3_lim2 R=512 ss 125.0C order=phase T=4.0ns reads=24 mismatches=4 min(OUT|1)=0.001 max(OUT|0)=0.003 value_hist=[182, 164, 166]
  mismatch row,phase,expected,out: (214, 1, 1, 0.015)
  mismatch row,phase,expected,out: (253, 1, 1, 0.013)
  mismatch row,phase,expected,out: (379, 1, 1, 0.008)
  mismatch row,phase,expected,out: (511, 1, 1, 0.001)
FAIL s3_lim2 R=512 ss 125.0C order=row T=4.0ns reads=24 mismatches=4 min(OUT|1)=-0.000 max(OUT|0)=0.001 value_hist=[182, 164, 166]
  mismatch row,phase,expected,out: (214, 1, 1, 0.0)
  mismatch row,phase,expected,out: (253, 1, 1, 0.0)
  mismatch row,phase,expected,out: (379, 1, 1, -0.0)
  mismatch row,phase,expected,out: (511, 1, 1, -0.0)
PASS s4_lim2 R=64 tt 27.0C order=row T=3.0ns reads=128 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[22, 15, 12, 15]
PASS s8_lim2 R=64 ss 125.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s8_lim2 R=64 ff -40.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
FAIL s4_lim2 R=512 ss 125.0C order=phase T=4.0ns reads=24 mismatches=4 min(OUT|1)=0.005 max(OUT|0)=0.004 value_hist=[140, 133, 119, 120]
  mismatch row,phase,expected,out: (129, 0, 1, 0.029)
  mismatch row,phase,expected,out: (384, 0, 1, 0.083)
  mismatch row,phase,expected,out: (129, 1, 1, 0.059)
  mismatch row,phase,expected,out: (384, 1, 1, 0.005)
FAIL s4_lim2 R=512 ss 125.0C order=row T=4.0ns reads=24 mismatches=5 min(OUT|1)=0.006 max(OUT|0)=0.001 value_hist=[140, 133, 119, 120]
  mismatch row,phase,expected,out: (129, 0, 1, 0.031)
  mismatch row,phase,expected,out: (129, 1, 1, 0.068)
  mismatch row,phase,expected,out: (379, 0, 1, 0.772)
  mismatch row,phase,expected,out: (384, 0, 1, 0.009)
  mismatch row,phase,expected,out: (384, 1, 1, 0.006)
PASS s8_lim2 R=64 ff 125.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s8_lim2 R=64 tt 27.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s8_lim24 R=64 ss 125.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
PASS s8_lim24 R=64 ff -40.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
FAIL s8_lim2 R=512 ss 125.0C order=phase T=4.0ns reads=36 mismatches=12 min(OUT|1)=0.006 max(OUT|0)=0.001 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
  mismatch row,phase,expected,out: (0, 0, 1, 0.455)
  mismatch row,phase,expected,out: (140, 0, 1, 0.033)
  mismatch row,phase,expected,out: (197, 0, 1, 0.044)
  mismatch row,phase,expected,out: (384, 0, 1, 0.087)
  mismatch row,phase,expected,out: (129, 1, 1, 0.029)
  mismatch row,phase,expected,out: (384, 1, 1, 0.101)
  mismatch row,phase,expected,out: (0, 2, 1, 0.118)
  mismatch row,phase,expected,out: (44, 2, 1, 0.596)
  mismatch row,phase,expected,out: (129, 2, 1, 0.046)
  mismatch row,phase,expected,out: (140, 2, 1, 0.124)
PASS s8_lim24 R=64 ff 125.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.001 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
FAIL s8_lim2 R=512 ss 125.0C order=row T=4.0ns reads=36 mismatches=14 min(OUT|1)=0.000 max(OUT|0)=0.002 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
  mismatch row,phase,expected,out: (0, 0, 1, 0.455)
  mismatch row,phase,expected,out: (0, 2, 1, 0.227)
  mismatch row,phase,expected,out: (44, 2, 1, 0.048)
  mismatch row,phase,expected,out: (129, 1, 1, 0.002)
  mismatch row,phase,expected,out: (129, 2, 1, 0.027)
  mismatch row,phase,expected,out: (140, 0, 1, 0.062)
  mismatch row,phase,expected,out: (140, 2, 1, 0.002)
  mismatch row,phase,expected,out: (197, 0, 1, 0.015)
  mismatch row,phase,expected,out: (197, 2, 1, 0.0)
  mismatch row,phase,expected,out: (232, 1, 1, 0.813)
PASS s8_lim24 R=64 tt 27.0C order=row T=3.0ns reads=192 mismatches=0 min(OUT|1)=1.800 max(OUT|0)=0.000 value_hist=[9, 13, 7, 8, 5, 7, 9, 6]
FAIL s8_lim24 R=512 ss 125.0C order=phase T=4.0ns reads=36 mismatches=12 min(OUT|1)=0.012 max(OUT|0)=0.001 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
  mismatch row,phase,expected,out: (0, 0, 1, 0.33)
  mismatch row,phase,expected,out: (140, 0, 1, 0.034)
  mismatch row,phase,expected,out: (197, 0, 1, 0.05)
  mismatch row,phase,expected,out: (379, 0, 1, 0.012)
  mismatch row,phase,expected,out: (129, 1, 1, 0.894)
  mismatch row,phase,expected,out: (232, 1, 1, 0.781)
  mismatch row,phase,expected,out: (379, 1, 1, 0.019)
  mismatch row,phase,expected,out: (0, 2, 1, 0.097)
  mismatch row,phase,expected,out: (44, 2, 1, 0.298)
  mismatch row,phase,expected,out: (140, 2, 1, 0.734)
FAIL s8_lim24 R=512 ss 125.0C order=row T=4.0ns reads=36 mismatches=12 min(OUT|1)=-0.000 max(OUT|0)=0.006 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
  mismatch row,phase,expected,out: (0, 0, 1, 0.33)
  mismatch row,phase,expected,out: (0, 2, 1, 0.173)
  mismatch row,phase,expected,out: (44, 0, 1, 0.684)
  mismatch row,phase,expected,out: (44, 2, 1, 0.039)
  mismatch row,phase,expected,out: (129, 1, 1, 0.666)
  mismatch row,phase,expected,out: (140, 2, 1, 0.002)
  mismatch row,phase,expected,out: (197, 0, 1, 0.011)
  mismatch row,phase,expected,out: (197, 2, 1, 0.0)
  mismatch row,phase,expected,out: (214, 0, 1, 0.668)
  mismatch row,phase,expected,out: (232, 1, 1, 0.35)
PASS s4_lim2 R=512 ss 125.0C order=row T=12.0ns reads=24 mismatches=0 min(OUT|1)=1.693 max(OUT|0)=0.000 value_hist=[140, 133, 119, 120]
FAIL s3_lim2 R=512 ss 125.0C order=row T=12.0ns reads=24 mismatches=1 min(OUT|1)=0.103 max(OUT|0)=0.000 value_hist=[182, 164, 166]
  mismatch row,phase,expected,out: (511, 1, 1, 0.103)
FAIL s8_lim24 R=512 ss 125.0C order=row T=12.0ns reads=36 mismatches=1 min(OUT|1)=0.148 max(OUT|0)=0.000 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
  mismatch row,phase,expected,out: (379, 0, 1, 0.148)
PASS s8_lim2 R=512 ss 125.0C order=row T=12.0ns reads=36 mismatches=0 min(OUT|1)=1.710 max(OUT|0)=0.000 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
FAIL s4_lim2s R=512 ss 125.0C order=row T=4.0ns reads=24 mismatches=3 min(OUT|1)=0.542 max(OUT|0)=0.001 value_hist=[140, 133, 119, 120]
  mismatch row,phase,expected,out: (129, 0, 1, 0.542)
  mismatch row,phase,expected,out: (379, 0, 1, 0.772)
  mismatch row,phase,expected,out: (384, 0, 1, 0.755)
FAIL s8_lim2s R=512 ss 125.0C order=row T=4.0ns reads=36 mismatches=6 min(OUT|1)=0.394 max(OUT|0)=0.003 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
  mismatch row,phase,expected,out: (0, 0, 1, 0.544)
  mismatch row,phase,expected,out: (0, 2, 1, 0.758)
  mismatch row,phase,expected,out: (129, 1, 1, 0.394)
  mismatch row,phase,expected,out: (197, 2, 1, 0.845)
  mismatch row,phase,expected,out: (232, 1, 1, 0.818)
  mismatch row,phase,expected,out: (379, 0, 1, 0.726)
FAIL s8_lim24s R=512 ss 125.0C order=row T=4.0ns reads=36 mismatches=8 min(OUT|1)=0.354 max(OUT|0)=0.007 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
  mismatch row,phase,expected,out: (0, 0, 1, 0.412)
  mismatch row,phase,expected,out: (0, 2, 1, 0.473)
  mismatch row,phase,expected,out: (44, 2, 1, 0.611)
  mismatch row,phase,expected,out: (129, 1, 1, 0.667)
  mismatch row,phase,expected,out: (140, 2, 1, 0.693)
  mismatch row,phase,expected,out: (197, 2, 1, 0.559)
  mismatch row,phase,expected,out: (232, 1, 1, 0.354)
  mismatch row,phase,expected,out: (379, 0, 1, 0.505)
PASS s4_lim2s R=512 ss 125.0C order=row T=5.0ns reads=24 mismatches=0 min(OUT|1)=1.775 max(OUT|0)=0.001 value_hist=[140, 133, 119, 120]
PASS s8_lim24s R=512 ss 125.0C order=row T=5.0ns reads=36 mismatches=0 min(OUT|1)=1.766 max(OUT|0)=0.003 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
PASS s8_lim2s R=512 ss 125.0C order=row T=5.0ns reads=36 mismatches=0 min(OUT|1)=1.772 max(OUT|0)=0.001 value_hist=[66, 74, 68, 65, 62, 57, 55, 65]
```
