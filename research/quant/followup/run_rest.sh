#!/bin/sh
# Rest of the queue after the 0.5B full task sets (replaces the tail of run_all.sh): 1.5B tasks with HellaSwag
# limited to a fixed random 3000 of 10042 documents (other tasks full), then the small remaining runs.
D="$(dirname "$0")"
cd "$D/../../.."
while kill -0 "$1" 2>/dev/null; do sleep 20; done
T="arc_easy arc_challenge hellaswag piqa winogrande"
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --no-c4 --results followup/res_emb.json --configs \
  "ecsq:alpha=0.47,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" > "$D/logs/c_emb2.log" 2>&1
.venv/bin/python research/quant/run.py --model qwen2.5-0.5b --results followup/res_emb.json --configs \
  "ecsq:alpha=0.47,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" "ecsq:alpha=0.47,gptq=1,had=1,ealpha=0.67,egptq=1,ehad=1" \
  "ecsq:alpha=0.39,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" > "$D/logs/b_emb2.log" 2>&1
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --no-c4 --results followup/res_hw_kv2.json \
  --configs "ecsq:alpha=0.527,gptq=1,had=1" --a8 none+kvch dyn+kvch "mse;down_in=s16+kvch" > "$D/logs/c_hw_kv2.log" 2>&1
AI3=$(.venv/bin/python research/quant/followup/alpha_for.py qwen2.5-1.5b "INT3 g64 +Had +GPTQ" results_1p5b.json followup/res_baselines.json)
MALLOC_ARENA_MAX=2 .venv/bin/python research/quant/big.py --no-c4 --results followup/res_tasks.json --tasks $T \
  --tasks-limit hellaswag=3000 --configs bf16 nvfp4 "fp4:fmt=nv,gptq=1,had=1,hb=16,mse=1" \
  "affine:bits=3,group=64,gptq=1,had=1" "mix36:gptq=1,group=64,had=1" "ecsq:alpha=0.527,gptq=1,had=1" \
  "ecsq:alpha=$AI3,gptq=1,had=1" "ecsq:alpha=0.527,gptq=1,had=1,ealpha=0.55,egptq=1,ehad=1" \
  > "$D/logs/c_tasks_full.log" 2>&1
