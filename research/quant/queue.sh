#!/bin/sh
# Full rerun of the study (about 3 h on an RTX 3050 Ti 4 GB). Hessians are cached in cache/.
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
$PY research/quant/run.py --model qwen2.5-0.5b --suite baselines fixed ecsq vq ablation hadfixed noclip
$PY research/quant/run.py --model qwen2.5-0.5b --suite c4check --c4
$PY research/quant/run.py --model smollm2-360m --suite second
$PY research/quant/plot.py
