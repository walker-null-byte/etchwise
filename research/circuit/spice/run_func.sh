#!/bin/sh
# Random-data bit-plane readout checks (every row x every phase). Appends to ../out/sim/func.txt
cd "$(dirname "$0")"
F=../out/sim/func.txt
J=${JOBS:-6}
{
for v in bin_m1 s3_m1 s4_m1 s8_m1 s3_lim2 s4_lim2 s8_lim2 s8_lim24; do
  for ct in "ss 125" "ff -40" "ff 125" "tt 27"; do set -- $ct
    echo "python3 gen_func.py $v --R 64 --corner $1 --temp $2 --rows all --order row --T 3"
  done
  echo "python3 gen_func.py $v --R 512 --corner ss --temp 125 --rows 12 --order row --T 4 --seg 16"
  echo "python3 gen_func.py $v --R 512 --corner ss --temp 125 --rows 12 --order phase --T 4 --seg 16"
done
} | xargs -P $J -I{} sh -c '{}' >> $F 2>&1
