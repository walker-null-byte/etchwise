#!/bin/sh
# Review follow-up, stage C (Qwen2.5-1.5B, layer by layer via big.py). Part given as $1:
#   base  fair baselines (C1)           hw     A8/KV8 at the 3/6-matched point (M2)
#   emb   LM-head ECSQ (C2)             tasks  zero-shot subsets (M4)      seeds  seeds 1, 2 at the key point (M4)
cd "$(dirname "$0")/../../.."
export MALLOC_ARENA_MAX=2
PY=.venv/bin/python
OUT=research/quant/followup/logs
M=qwen2.5-1.5b
B="$PY research/quant/big.py --model $M"
alpha() { $PY research/quant/followup/alpha_for.py $M "$1" results_1p5b.json followup/res_baselines.json; }
case "$1" in
base)
  $B --results followup/res_baselines.json --configs "mix36:gptq=1,group=64,had=1" \
    "fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" "fp4:fmt=mx,gptq=1,had=1,hb=32,mse=1" \
    "affine:bits=4,group=128,gptq=1,had=1" "ecsq:alpha=0.33,gptq=1,had=1" > $OUT/c_base.log 2>&1 ;;
hw)
  # KV8 variants on 0.5B first (MSE per-head scales, K/V only); the 1.5B run uses them only if this worked
  [ -f research/quant/followup/res_hw_kv.json ] || $PY research/quant/run.py --model qwen2.5-0.5b \
    --results followup/res_hw_kv.json --configs "ecsq:alpha=0.528,gptq=1,had=1" "bf16:ahad=1" \
    --a8 none+kvmse none+kvnoq dyn+kvmse "mse;down_in=s16+kvmse" > $OUT/b_hw_kv.log 2>&1
  KVX=""; grep -q Traceback $OUT/b_hw_kv.log || KVX="none+kvmse dyn+kvmse"
  A36=$(alpha "3/6-bit mix g64 +Had +GPTQ"); echo "1.5B alpha matched to 3/6+Had+GPTQ: $A36" >> $OUT/b_alphas.txt
  $B --no-c4 --results followup/res_hw.json --configs "ecsq:alpha=$A36,gptq=1,had=1" "bf16:ahad=1" \
    --a8 none+kv static "static;down_in=s16+kv" "mse;down_in=s16+kv" dyn+kv $KVX \
    > $OUT/c_hw.log 2>&1 ;;
emb)
  E="ecsq:alpha=$(alpha "3/6-bit mix g64 +Had +GPTQ"),gptq=1,had=1"
  $B --no-c4 --results followup/res_emb.json --configs "$E,ealpha=0.55,egptq=1,ehad=1" "$E,ealpha=0.81,egptq=1,ehad=1" \
    > $OUT/c_emb.log 2>&1 ;;
tasks)
  A36=$(alpha "3/6-bit mix g64 +Had +GPTQ"); AI3=$(alpha "INT3 g64 +Had +GPTQ")
  $B --no-c4 --results followup/res_tasks.json --tasks arc_easy arc_challenge hellaswag piqa winogrande \
    --tasks-limit arc_easy=300 arc_challenge=300 hellaswag=300 piqa=300 winogrande=300 \
    --configs bf16 nvfp4 "fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" "mix36:gptq=1,group=64,had=1" \
    "ecsq:alpha=$A36,gptq=1,had=1" \
    > $OUT/c_tasks.log 2>&1 ;;
seeds)
  [ -f research/quant/followup/DO_1P5B_SEEDS ] || { echo "1.5B seeds skipped (create followup/DO_1P5B_SEEDS)"; exit 0; }
  for S in 1 2; do
    $B --no-c4 --seed $S --results followup/res_seeds.json --configs "ecsq:alpha=0.55,gptq=1,had=1" \
      "ecsq:alpha=0.67,gptq=1,had=1" "affine:bits=3,group=64,gptq=1,had=1" "mix36:gptq=1,group=64,had=1" \
      > $OUT/c_seed$S.log 2>&1
    rm -rf research/quant/cache/$M/hess_s$S
  done ;;
esac
