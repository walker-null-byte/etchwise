# research/circuit: SKY130 via-programmed ROM cells (one-hot "via-select" vs binary NOR)

Circuit-level check of the one-hot ROM cell assumed in `opentalas/arch/rom.py`: layout (KLayout generator,
DRC with the KLayout sky130A_mr deck and Magic's full sky130A deck), Magic parasitic extraction, and ngspice
transient simulation of whole columns with the SKY130 device models (tt/ss/ff x -40/27/125 C).

## Files

| path | what |
|---|---|
| `layout/gen_layout.py` | KLayout Python generator: pair tile, programming-via cells, 8x8 arrays (+ tap row), 16-row extraction columns, for 7 variants |
| `layout/run_drc_klayout.sh`, `layout/run_drc_magic.sh`, `layout/magic_drc.tcl` | DRC with both decks |
| `layout/check_conn.py` | LVS-style check: Magic-extracts each programmed 8x8 array and verifies every source lands on the select line its stored value calls for |
| `layout/run_ext.sh`, `layout/magic_ext.tcl`, `layout/ext_summary.py` | Magic C extraction -> per-row wire C |
| `spice/gen_col.py` | column testbench (read-1 / read-0-open / read-0-high-line columns, worst-case data, RC ladders) |
| `spice/run_sweep.py` | parallel corner/R sweeps, results cached in `out/sim/results.json` |
| `spice/gen_func.py`, `spice/run_func.sh` | random-data, multi-cycle bit-plane readout check (every row x phase) |
| `analyze.py` | builds the tables in REPORT.md from `out/` |
| `out/` | generated: GDS (~15 kB each), DRC reports, extracted netlists, SPICE results (all small) |

Variants: `bin_m1` (binary NOR, S=2), `s3_*` (ternary, Ankhdjet-like), `s4_*` (2 bits/cell), `s8_*` (3 bits/cell).
`_m1` = all lines on met1 (one layer); `_lim2` = lines on li1 and met2 with a met1 strap (two layers);
`s8_lim24` = lines on li1, met2 and met4 with met1 + met3 straps (three layers). SPICE-only variants
`*_lim2s`, `s8_lim24s` add a met3 strap to every li1 line each 64 rows (strap rows not drawn).

## Reproduce

```bash
# PDK (~215 MB): only sky130_fd_pr + tech files
uv pip install --python .venv/bin/python volare
.venv/bin/volare enable --pdk sky130 -l sky130_fd_pr c6d73a35f524070e85faff4a6a9eef49553ebc2b   # -> ~/.volare

cd research/circuit
klayout -b -r layout/gen_layout.py -rd out_dir=out       # GDS + out/layout_meta.json
sh layout/run_drc_klayout.sh out                          # expect 0 violations everywhere
sh layout/run_drc_magic.sh out                            # expect count=0 everywhere (needs magic)
sh layout/run_ext.sh out                                  # Magic extraction -> out/ext/ext_summary.json
python3 layout/check_conn.py out                          # programmed connectivity of all 8x8 arrays
cd spice
python3 run_sweep.py --set main  --jobs 6                 # 8 variants x R=128/256/512 x 9 corners (~1.5 h on 6 cores)
python3 run_sweep.py --set maxr  --jobs 6                 # R=1024..4096 at ss/-40, ss/125, ff/125
python3 run_sweep.py --set phases --jobs 6                # remaining phases of S=3/4/8 at R=512
python3 run_sweep.py --set strap --jobs 6                 # met3-strapped li1 lines, R=512, 9 corners
sh run_func.sh                                            # random-data readout checks -> out/sim/func.txt
for v in s3_lim2 s4_lim2 s8_lim2 s8_lim24; do python3 gen_func.py $v --R 512 --corner ss --temp 125 --rows 12 --T 12 --seg 16; done
for v in s4_lim2s s8_lim2s s8_lim24s; do python3 gen_func.py $v --R 512 --corner ss --temp 125 --rows 12 --T 5 --seg 16; done
cd .. && ../../.venv/bin/python analyze.py > out/tables.md
```

ngspice needs `spice/.spiceinit` (sets `ngbehavior=hsa` for the SKY130 libraries); the scripts run ngspice
from `spice/`. `PDK_ROOT` defaults to `~/.volare`.
