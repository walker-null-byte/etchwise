# OpenTalas

OpenTalas is a prototype compiler that turns a neural network into a chip design (Verilog) with the model's
weights **hardwired into the logic**, in the spirit of Taalas HC1, which freezes Llama 3.1 8B into silicon.
It also estimates die area, yield, cost and chiplet partitioning for LLM-scale models across process nodes.

Long-term product idea: cheap consumer chips with small frozen models (vision/speech first, then 1-8B LLMs).
This repository is a **working prototype of the flow on small MLPs plus an analytical model for LLMs**; it is not
a tape-out-ready flow (see Limitations).

## Quickstart

```bash
uv venv --system-site-packages --python /usr/bin/python3 .venv      # needs numpy/torch/sklearn from the system
uv pip install --python .venv/bin/python yowasp-yosys pytest
uv pip install --python .venv/bin/python -e .

.venv/bin/pytest -q                       # unit tests + bit-exact RTL simulation
.venv/bin/opentalas demo                  # digits MLP end-to-end (about 6 min, dominated by g++ on the CXXRTL model)
.venv/bin/opentalas estimate --config examples/configs/llama-3.1-8b.json --format nvfp4 --nodes all \
        --context 8192 --volume 100000 [--max-die 400] [--tpp taalas-anchor|measured|<number>] [--partition N6]
.venv/bin/opentalas compile --model model.npz --format mxfp4 --out build/mymodel
.venv/bin/opentalas sim build/mymodel     # CXXRTL simulation vs golden
.venv/bin/opentalas synth build/mymodel   # Yosys -> gates -> transistors -> area per node
```

Model inputs: sklearn `MLPClassifier`, torch `nn.Sequential(Linear/ReLU)`, `.npz` (`W0,b0,W1,b1,...`, optional
`calib`), `.safetensors` / torch state dict (`*.weight`, `*.bias`, ReLU between layers). LLM configs: HF
`config.json` (architecture numbers only) for the estimator.

## Architecture

```
frontend.py  model -> ir.MLP (float)            formats.py  MXFP4 / NVFP4 / int4 quantizers
golden.py    build_hw(): quantize, calibrate, integer constants; bit-exact integer reference
rtl.py       HWModel -> design.v (+ manifest.json, hw.npz)   sim.py   yosys write_cxxrtl + g++ harness
synth.py     yosys synth+abc -> gate counts -> transistors   nodes.py / estimate.py / chiplet.py  LLM-scale model
```

Generated design ("unrolled hardwired"): one Verilog module per layer, registered outputs with a valid bit,
top module `opentalas_top(clk, rst, in_valid, in_vec, out_valid, out_vec)`. Throughput 1 inference/clock,
latency = number of layers. Every weight is a constant in the netlist: zero weights emit nothing, a weight
`m` in {1,2,3,4,6,8,12} becomes shift/add of the input. Per neuron and block, inputs are grouped by |m| and sign,
`P = (s1 + 2 s2 + 4 s4 + 8 s8) + 3 (s3 + 2 s6 + 4 s12)`. Block scale and the requant multiplier are
canonical-signed-digit shift/add networks (a single shift for MXFP4 scales; a few adders for NVFP4). No `*` is emitted.
All wire widths are sized from exact worst-case bounds (`golden.layer_widths`), so nothing can overflow.

## Arithmetic spec (golden.py == rtl.py, bit-exact)

* Formats: FP4 E2M1 grid {0,.5,1,1.5,2,3,4,6} with sign, round-to-nearest, ties to even grid index, saturate at 6.
  Element codes are integers `m = 2*value` in {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}.
  MXFP4: blocks of 32 along the input dim, E8M0 scale `2^k`, `k = floor(log2 amax) - 2`; 4.25 bits/weight.
  NVFP4: blocks of 16, E4M3 block scale (bias 7, max 448, subnormals, no inf), FP32 per-tensor scale
  `amax/(6*448)`; 4.5 bits/weight. `int4` per-block symmetric (fp16 scale) is a float-only baseline.
* Input: `x = clamp(rint(x_real/in_scale), -128, 127)`, `in_scale = max|calib|/127`.
* `P_jb = sum_i m_ji x_i`; `S_jb = round(scale_jb * 0.5 * 2^F)` (F=16; the 0.5 is because m = 2*value; NVFP4 folds the
  global scale in); `B_j = round(bias_j/in_scale * 2^F)`; `A_j = sum_b P_jb S_jb + B_j`.
* Hidden layers: `y_j = clamp((A_j*M + (1 << (sh-1))) >>> sh, lo, 127)`, `lo = 0` with ReLU. `M < 2^16`, `sh >= 1` chosen so
  `M/2^sh ~ in_scale/(out_scale 2^F)`; `out_scale` = 99.9th percentile of calibration activations / 127.
* Final layer: raw wide signed `A_j` (real logit = `in_scale * A_j / 2^F`).

## Results (digits MLP 64-32-10, see build/digits/report.md after `opentalas demo`)

See the demo output: accuracy for float / dequantized / hardware-integer paths, bit-exact RTL match counts, gates,
transistors and per-node area. Headline finding: the naive fully unrolled adder-tree design costs **hundreds of
transistors per parameter** (about 310 for MXFP4, 480 for NVFP4 on this MLP), versus roughly 6.6 for Taalas HC1.
Closing that ~50x gap (shared/multiplexed MACs, bit-serial or ROM-like structures, sub-expression sharing across neurons,
hand-optimised cells) is the main R&D problem; `--tpp measured` shows what the estimator gives with this repo's number.

## Estimator model

`estimate.py`: exact parameter counts from the HF config (GQA attention, gated/ungated MLP, norms, tied embeddings;
Llama-3.1-8B = 8.03B, Llama-3.2-1B = 1.24B). Weight area = params x transistors/param / density. `taalas-anchor` =
53e9 / 8.03e9 = 6.6 tr/param at 4 bits, scaled linearly with bits/4 (assumption). KV-cache is SRAM (bitcell x 1.6 array
overhead), sliding-window layers (Gemma 3) are handled. A 1.10 factor covers IO/clock/control. Murphy yield, standard
dies-per-wafer formula, cost per good die, packaging (`$8 + $0.03/mm2` per die), NRE = full mask set x number of distinct die
designs (`--custom-mask-frac` models only re-spinning metal layers for extra dies), unit cost incl. NRE amortisation.
`chiplet.py` pipeline-partitions embedding, layers and LM head into contiguous dies under the max die area (greedy minimum
count then binary-search balancing); stages larger than a die are tensor-sliced. Tied embeddings are stored once, in the
`embed+head` stage. Node numbers live in `nodes.py` (every number is a labelled rough estimate).

## Stream-ROM architecture (research, `opentalas/arch/`)

An alternative to the unrolled design: weights live in mask ROM (1 transistor site per stored bit, or a
"one-hot" cell storing b bits per transistor) and are streamed out once per token, in a fixed order, through
small compute lanes. The fixed order allows entropy-coded (variable-length) weights. Pieces:

* `arch/lanes.py`: Verilog generators + bit-exact Python models for NVFP4, ECSQ (canonical-Huffman decoder + int
  MAC), fixed-length int MAC and 2-D VQ LUT lanes; CXXRTL simulation (`tests/test_arch_lanes.py`) and Yosys synthesis
  (`research/hw/run_lanes.py` -> `research/hw/lane_synth.json`).
* `arch/rom.py`: ROM cell area per node/corner (cpp x metal-pitch scaling, calibrated on Ankhdjet/BitROM).
* `arch/stream_rom.py`: chip model (ROM + KV SRAM or LPDDR + lanes + attention + misc) feeding the same die/yield/cost code.

```bash
.venv/bin/opentalas estimate --config examples/configs/llama-3.1-8b.json --nodes N6,28nm --arch stream-rom \
    --bpw 2.78 --tps 150 --kv lpddr --kv-bits 8 --context 4096 [--embed-bpw 8] [--cell binary|onehot --cell-bits 3] \
    [--corner central|opt|pess|sky130_1l|sky130_2l] [--eng-nre USD]   # central = primary; the others are sensitivities
```

Findings, assumptions and uncertainty bounds are in `research/hw/REPORT.md`. Headline: at consumer speeds compute is
negligible and area is ROM bits x ROM cell area, so bits/weight and the (poorly known, +-2.5x) ROM cell area decide everything.
The estimator reports cost without NRE, with mask NRE and with an assumed engineering NRE, a 10k/100k/1M volume sweep, and
an assumed-constant power model (W, J/token); embeddings / LM head default to 8 bits.

## Transformer support (`opentalas/transformer/`, Karpathy stories260K)

A Llama-style decode step (RMSNorm, RoPE, GQA, SwiGLU, KV cache) compiled to an `ot_core` RTL design: weights as
per-lane canonical-Huffman bitstreams (ECSQ, one shared code table) in mask-ROM modules, a small sequential
processor (microcode sequencer, L-lane ECSQ matvec engine reusing `arch/lanes.py`, vector unit for FWHT / RMSNorm /
RoPE / softmax / SiLU), and RAM modules for activations and the int8 KV cache.

```bash
# models/ (gitignored): stories260K.pt + tok512.model from HF karpathy/tinyllamas (stories260K/), and
# TinyStoriesV2-GPT4-valid.txt from roneneldan/TinyStories (calibration + held-out text)
.venv/bin/opentalas transformer --model models/stories260K.pt --out build/stories260k [--lanes 4] [--alpha 0.55]
.venv/bin/python examples/stories260k_demo.py --quick
```

Files: `model.py` (float reference + torch check), `quantize.py` (rotation, GPTQ-ECSQ, shared Huffman code),
`golden.py` (bit-exact integer model, fixed-point spec in its docstring), `program.py` (microcode + ROM images),
`rtl.py` (Verilog generator), `sim.py` (CXXRTL vs golden), `synth.py` (Yosys, storage bits separate).
Results and limitations: `research/transformer/REPORT.md`.

## Limitations

* The unrolled MLP flow only handles Linear+ReLU. Transformers go through the separate sequential `ot_core` flow
  (`opentalas/transformer/`), verified for stories260K only (dim 64, head_dim 8, 3 x 64 rotation blocks are hard-wired assumptions).
* Transistor counts come from a generic-gate Yosys run with a textbook cell table, not a real standard-cell flow; no
  timing, power, place and route. Area = transistors / achieved density.
* No cross-neuron sharing of adders, so the measured transistors/parameter is ~50x worse than the Taalas anchor.
* Estimator numbers (node density, wafer price, NRE, D0) are public-information approximations; power is a switching-energy lower bound.
* Activation quantisation is plain int8 with calibrated percentile scales; fixed F=16 limits precision for very small weight scales.
* RTL simulation uses 2-state CXXRTL; compile of the CXXRTL model for ~100k-gate designs takes minutes.

## Roadmap

1. Shared-operand / multiplexed MAC architectures and logic sharing to approach the ~7 tr/param anchor.
2. Conv front-ends (vision), then attention, norms, softmax and KV cache RTL for 1B-8B LLMs.
3. Real standard-cell flow (OpenROAD + PDK), timing, power.
4. Metal-only weight customisation (few mask layers) in the NRE model and floorplan.
5. Quantisation-aware calibration/fine-tuning against the exact hardware arithmetic.

## License

Copyright (c) 2026 Dilnawaz Hossain Asrafi.

This repository (code, reports, layouts and paper sources) is licensed under the
[PolyForm Noncommercial License 1.0.0](LICENSE). It is free for personal use, research, education, and use by
non-profit and government organisations. **Any commercial use needs a separate written license from the author**:
contact dilnawazhossain@gmail.com.

If you use this work in research, please cite the paper (`research/paper/`).
