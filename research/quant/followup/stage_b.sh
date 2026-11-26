#!/bin/sh
# Review follow-up, stage B (Qwen2.5-0.5B): seeds (M4), hardware arithmetic (M2), LM-head ECSQ (C2), zero-shot tasks.
# Needs stage A (alpha matched to the rotated 3/6 mix). NVFP4 GPTQ variant for the task table: $NVG.
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
OUT=research/quant/followup/logs
M=qwen2.5-0.5b
NVG=${NVG:-"fp4:fmt=nv,gptq=1,had=1,hb=16"}
A36=$($PY research/quant/followup/alpha_for.py $M "3/6-bit mix g64 +Had +GPTQ" results.json followup/res_baselines.json)
AI3=$($PY research/quant/followup/alpha_for.py $M "INT3 g64 +Had +GPTQ" results.json followup/res_baselines.json)
echo "alpha matched to 3/6+Had+GPTQ: $A36, to INT3 g64+Had+GPTQ: $AI3" | tee $OUT/b_alphas.txt
RUN="$PY research/quant/run.py --model $M"
# --- seeds 1, 2 (seed 0 = stage A / original study); Hessians of extra seeds are deleted afterwards (disk)
for S in 1 2; do
  $RUN --seed $S --results followup/res_seeds.json --configs "ecsq:alpha=0.47,gptq=1,had=1" \
    "ecsq:alpha=0.55,gptq=1,had=1" "ecsq:alpha=0.67,gptq=1,had=1" "affine:bits=3,group=64,gptq=1,had=1" \
    "mix36:gptq=1,group=64,had=1" > $OUT/b_seed$S.log 2>&1
  rm -rf research/quant/cache/$M/hess_s$S
done
# --- hardware arithmetic
$RUN --results followup/res_hw.json --configs "ecsq:alpha=$A36,gptq=1,had=1" "bf16:ahad=1" \
  "mix36:gptq=1,group=64,had=1" \
  --a8 none+kv static static+kv "static;down_in=s16+kv" "mse;down_in=s16+kv" dyn dyn+kv \
  > $OUT/b_hw.log 2>&1
# --- LM head / tied embedding with ECSQ (block linears at the 3/6-matched alpha)
E="ecsq:alpha=$A36,gptq=1,had=1"
$RUN --results followup/res_emb.json --configs "$E" "$E,ealpha=0.55,egptq=1,ehad=1" \
  "$E,ealpha=0.67,egptq=1,ehad=1" "$E,ealpha=0.81,egptq=1,ehad=1" "$E,ealpha=0.55,egptq=1,ehad=0" \
  "$E,ealpha=0.55,egptq=0,ehad=1" > $OUT/b_emb.log 2>&1
# --- zero-shot tasks (fixed random 1000-document subsets per task; the GPU is thermally throttled)
$RUN --results followup/res_tasks.json --tasks arc_easy arc_challenge hellaswag piqa winogrande \
  --tasks-limit arc_easy=1000 arc_challenge=1000 hellaswag=1000 piqa=1000 winogrande=1000 --configs bf16 nvfp4 \
  "$NVG" "affine:bits=3,group=64,gptq=1,had=1" "mix36:gptq=1,group=64,had=1" "ecsq:alpha=$A36,gptq=1,had=1" \
  "ecsq:alpha=$AI3,gptq=1,had=1" > $OUT/b_tasks.log 2>&1
