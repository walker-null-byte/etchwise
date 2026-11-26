#!/bin/sh
# Review follow-up, stage A: fair fixed-rate baselines (C1) on Qwen2.5-0.5B and SmolLM2-360M (seed 0).
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
OUT=research/quant/followup/logs
mkdir -p $OUT
$PY research/quant/run.py --model qwen2.5-0.5b --results followup/res_baselines.json --configs \
  "mix36:gptq=1,group=64,had=1" \
  "fp4:fmt=nv,gptq=1,had=1,hb=16" "fp4:fmt=nv,gptq=1,had=1" "fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" \
  "fp4:fmt=nv,gptq=0,had=1,hb=16" "fp4:fmt=nv,gptq=1,had=0" \
  "fp4:fmt=mx,gptq=1,had=1,hb=32" "fp4:fmt=mx,gptq=1,had=1" "fp4:fmt=mx,gptq=1,had=1,hb=32,mse=1" \
  "affine:bits=3,group=128,gptq=1,had=1" "affine:bits=3,group=32,gptq=1,had=1" "affine:bits=4,group=128,gptq=1,had=1" \
  "ecsq:alpha=0.47,gptq=1,had=1" "ecsq:alpha=0.33,gptq=1,had=1" "ecsq:alpha=0.28,gptq=1,had=1" \
  > $OUT/a_qwen05.log 2>&1
$PY research/quant/run.py --model smollm2-360m --results followup/res_baselines.json --configs \
  "mix36:gptq=1,group=64,had=1" "fp4:fmt=nv,gptq=1,had=1,hb=16" "fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" \
  "fp4:fmt=mx,gptq=1,had=1,hb=32" "fp4:fmt=mx,gptq=1,had=1,hb=32,mse=1" "affine:bits=4,group=0,gptq=1,had=1" \
  "ecsq:alpha=0.33,gptq=1,had=1" \
  > $OUT/a_smol.log 2>&1
