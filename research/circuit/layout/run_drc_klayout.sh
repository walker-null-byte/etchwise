#!/bin/sh
# KLayout DRC (sky130A_mr.drc, FEOL+BEOL+offgrid) on every ARRAY_* cell. usage: sh layout/run_drc_klayout.sh [out_dir]
OUT=$(realpath ${1:-out})
DECK=${PDK_ROOT:-$HOME/.volare}/sky130A/libs.tech/klayout/drc/sky130A_mr.drc
for g in "$OUT"/rom_*.gds; do
  v=$(basename "$g" .gds | sed 's/^rom_//')
  for top in ARRAY_$v COL_$v; do
    klayout -b -r "$DECK" -rd input="$g" -rd top_cell=$top -rd report="$OUT/drc_kl_$top.lyrdb" \
      -rd feol=true -rd beol=true -rd offgrid=true -rd seal=false -rd thr=2 >/dev/null 2>&1
    n=$(grep -c "<item>" "$OUT/drc_kl_$top.lyrdb")
    echo "$top klayout_violations=$n"
  done
done
