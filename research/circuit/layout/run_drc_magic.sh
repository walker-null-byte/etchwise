#!/bin/sh
# Magic DRC (sky130A.tech, drc(full)) on every ARRAY_*/COL_* cell. usage: sh layout/run_drc_magic.sh [out_dir]
OUT=$(realpath ${1:-out}); HERE=$(dirname $(realpath $0))
export PDK_ROOT=${PDK_ROOT:-$HOME/.volare}
for g in "$OUT"/rom_*.gds; do
  v=$(basename "$g" .gds | sed 's/^rom_//')
  for top in ARRAY_$v COL_$v; do
    (cd "$OUT" && GDS="$g" TOP=$top timeout 600 magic -dnull -noconsole \
      -rcfile $PDK_ROOT/sky130A/libs.tech/magic/sky130A.magicrc "$HERE/magic_drc.tcl" 2>&1 | grep -E "MAGIC_DRC|RULE")
  done
done
