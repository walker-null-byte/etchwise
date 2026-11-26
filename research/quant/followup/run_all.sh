#!/bin/sh
# Remaining follow-up stages in the review's priority order (stage_a.sh ran first).
D="$(dirname "$0")"
"$D/stage_c.sh" base
NVG="fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" "$D/stage_b.sh"
"$D/stage_c.sh" hw
"$D/stage_c.sh" emb
"$D/stage_c.sh" tasks
"$D/stage_c.sh" seeds
# fixed-rate 2-D VQ at ~3 bpw (on the 0.5B frontier) for the other two models
.venv/bin/python research/quant/run.py --model smollm2-360m --results followup/res_baselines.json \
  --configs "vq2:b=6,gptq=1,had=1" > "$D/logs/a_smol_vq.log" 2>&1
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --results followup/res_baselines.json \
  --configs "vq2:b=6,gptq=1,had=1" > "$D/logs/c_vq.log" 2>&1
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --results followup/res_baselines.json \
  --configs "ecsq:alpha=0.28,gptq=1,had=1" > "$D/logs/c_ecsq028.log" 2>&1
# KV8 variants (MSE per-head scales; K/V only) at the 3/6-matched point, 0.5B
.venv/bin/python research/quant/run.py --model qwen2.5-0.5b --results followup/res_hw_kv.json \
  --configs "ecsq:alpha=0.528,gptq=1,had=1" "bf16:ahad=1" \
  --a8 none+kvmse none+kvnoq dyn+kvmse "mse;down_in=s16+kvmse" > "$D/logs/b_hw_kv.log" 2>&1
.venv/bin/python research/quant/run.py --model qwen2.5-0.5b --results followup/res_hw_kv2.json \
  --configs "ecsq:alpha=0.528,gptq=1,had=1" --a8 none+kvch dyn+kvch "mse;down_in=s16+kvch" > "$D/logs/b_hw_kv2.log" 2>&1
# full task sets (scoring turned out cheap): replaces the subset records in res_tasks.json
T="arc_easy arc_challenge hellaswag piqa winogrande"
.venv/bin/python research/quant/run.py --model qwen2.5-0.5b --results followup/res_tasks.json --tasks $T --configs bf16 \
  nvfp4 "fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" "affine:bits=3,group=64,gptq=1,had=1" "mix36:gptq=1,group=64,had=1" \
  "ecsq:alpha=0.528,gptq=1,had=1" "ecsq:alpha=0.603,gptq=1,had=1" \
  "ecsq:alpha=0.528,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" > "$D/logs/b_tasks_full.log" 2>&1
AI3=$(.venv/bin/python research/quant/followup/alpha_for.py qwen2.5-1.5b "INT3 g64 +Had +GPTQ" results_1p5b.json followup/res_baselines.json)
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --no-c4 --results followup/res_tasks.json --tasks $T --configs bf16 \
  nvfp4 "fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" "affine:bits=3,group=64,gptq=1,had=1" "mix36:gptq=1,group=64,had=1" \
  "ecsq:alpha=0.527,gptq=1,had=1" "ecsq:alpha=$AI3,gptq=1,had=1" \
  "ecsq:alpha=0.527,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" > "$D/logs/c_tasks_full.log" 2>&1
# all-in points at about the rotated 3/6 quality (block alpha 0.47 + ECSQ LM head)
.venv/bin/python research/quant/run.py --model qwen2.5-0.5b --results followup/res_emb.json --configs \
  "ecsq:alpha=0.47,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" "ecsq:alpha=0.47,gptq=1,had=1,ealpha=0.67,egptq=1,ehad=1" \
  "ecsq:alpha=0.39,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" > "$D/logs/b_emb2.log" 2>&1
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --no-c4 --results followup/res_emb.json --configs \
  "ecsq:alpha=0.47,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" > "$D/logs/c_emb2.log" 2>&1
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --no-c4 --results followup/res_hw_kv2.json \
  --configs "ecsq:alpha=0.527,gptq=1,had=1" --a8 none+kvch dyn+kvch "mse;down_in=s16+kvch" > "$D/logs/c_hw_kv2.log" 2>&1
