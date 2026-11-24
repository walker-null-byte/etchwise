#!/bin/sh
# Magic parasitic extraction of every COL_* (16-row column) -> out/ext/col_<v>.spice; then summarise per-row C.
OUT=$(realpath ${1:-out}); HERE=$(dirname $(realpath $0)); export PDK_ROOT=${PDK_ROOT:-$HOME/.volare}
mkdir -p "$OUT/ext"
for g in "$OUT"/rom_*.gds; do
  v=$(basename "$g" .gds | sed 's/^rom_//')
  (cd "$OUT/ext" && GDS="$g" TOP=COL_$v OUTSP=col_$v.spice timeout 300 magic -dnull -noconsole \
     -rcfile $PDK_ROOT/sky130A/libs.tech/magic/sky130A.magicrc "$HERE/magic_ext.tcl" > log_$v.txt 2>&1)
done
python3 "$HERE/ext_summary.py" "$OUT/ext"
