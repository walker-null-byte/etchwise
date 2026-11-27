# How many bits per weight does a hardwired chip need?

ECSQ (randomized Hadamard + uniform grid + GPTQ + per-tensor Huffman) vs NVFP4 / MXFP4 / INT4 / 2-D VQ and an
unrotated GPTQ proxy of Taalas' 3/6-bit scheme. Qwen2.5-0.5B (main) and SmolLM2-360M (cross-check). Nov 2026.

## TL;DR
Updated after the review follow-up runs (last section). Numbers are block-linear bpw unless marked all-in.

**Headline.** Against the best fixed-rate *scalar* format at the same quality, entropy-coded ECSQ saves 0.33-0.57
bpw (9-16 %). The comparison format is rotated GPTQ with INT3 or INT4 groups, or NVFP4 / MXFP4 with rotation + GPTQ.
This holds on Qwen2.5-0.5B, SmolLM2-360M and Qwen2.5-1.5B at 3-bit and at 4-bit quality.

| fixed-rate format | bpw | ECSQ bpw to match: Qwen 0.5B / SmolLM2 / Qwen 1.5B |
|---|---:|---|
| INT3 g64 + Had + GPTQ | 3.30 | 2.889 ± 0.017 / 2.89 / 2.912 ± 0.009 (3 seeds) |
| INT4 g128 + Had + GPTQ | 4.16 | 3.76 / - / 3.75 |
| NVFP4 + Had + GPTQ (MR-GPTQ-style) | 4.5 | 3.79 / 3.67 / 3.91 (-0.59 to -0.83 bpw) |

**Fixed-rate 2-D VQ nearly closes the gap on Qwen, but not on SmolLM2.**
- VQ2 + Had + GPTQ (6 bits per pair, 64-entry codebook) at 3.0 bpw is only 0.08 / 0.04 bpw worse than ECSQ on
  Qwen 0.5B / 1.5B.
- On SmolLM2 it is far worse: ECSQ matches it at 2.42 bpw.
- So on Qwen, most of the gain over scalar fixed-rate grids is available without variable-length codes, if a
  codebook decoder is acceptable.

**The rotated 3/6-bit Taalas proxy (3.76 bpw) is a much stronger baseline than the unrotated one.**
- Its ppl is 14.55 / 12.87 / 10.03, against 15.45 / 14.36 / 10.50 unrotated.
- ECSQ matches it at 3.063 ± 0.017 / 3.16 / 3.048 ± 0.018 bpw, i.e. -0.6 to -0.7 bpw (16-19 %), not the
  earlier ~27 %.
- But INT3 g32 + Had + GPTQ (3.59 bpw) is about as good as the 3/6 mix, so the gain over the best fixed-rate format
  at that quality is about 0.57 bpw.
- **Use ≈ -0.4 bpw (≈ 12 %) vs the best fixed-rate rotated GPTQ format as the headline**, as the review asked.

**Against weaker baselines** (references only):
- NVFP4 RTN: matched at 3.13-3.17 bpw.
- The unrotated 3/6 proxy: matched at 2.74-2.78 bpw.

**Seeds (3 draws of calibration set and Hadamard signs).** The ppl std is 0.03-0.06, so the bits-to-match numbers
vary by ≤ 0.02 bpw.

**Downstream (zero-shot ARC-e/c, HellaSwag, PIQA, WinoGrande).**
- At equal perplexity, ECSQ is within the paired stderr (about 0.5-1 points) of the fixed-rate formats.
- On Qwen 0.5B, all ~3-bit formats lose 1.5-3.5 points of mean accuracy against BF16.
- NVFP4 + Had + GPTQ is lossless on 0.5B (-0.1 ± 0.3 points, full sets).
- At equal perplexity on 0.5B, ECSQ matches the rotated 3/6 mix (-0.1 ± 0.4) and beats INT3 g64 + Had + GPTQ
  (+1.8 ± 0.5) with 0.4-0.7 fewer bpw.
- On Qwen 1.5B (full sets, HellaSwag 3000 docs), ECSQ at 3.07 bpw is within error of BF16 (-0.2 ± 0.4) and of NVFP4
  MR-GPTQ at 4.5 bpw (-0.1 ± 0.4), and scores +1.0 ± 0.4 over the rotated 3/6 mix at equal ppl (one seed).

**Hardware arithmetic (W + int8 activations + int8 KV, at the 3/6-matched ECSQ point).**
- Static per-tensor power-of-two A8 with the RTL's max rule is unusable: ppl ×4.4 on 0.5B, ×1.7 on 1.5B. Almost all
  of the damage comes from the down_proj input (massive activations).
- With an int16 down_proj input and MSE-chosen power-of-two scales elsewhere, A8 + KV8 costs +7.5 % ppl on both
  models.
- Dynamic per-token power-of-two A8 alone costs +1.9 % (0.5B).
- An int8 KV cache with the RTL's per-head static scales costs +4.6-5.1 %.
- **A per-channel K scale fixes most of the KV cost.** The scale is shared by each RoPE channel pair, so it commutes
  with RoPE and folds into Q. KV8 then costs only +1.0 % (0.5B) / +0.6 % (1.5B).
- Best full path: MSE A8 + int16 down_proj input + KV8 with per-channel K. It costs +3.7 % (0.5B) and +3.1 % (1.5B)
  over weight-only.
- The RTL needs a wider (or dynamically scaled) down_proj input and per-channel K scales before the weight-only
  numbers can be quoted for the chip.

**Embedding / LM head (C2).**
- ECSQ + Had + GPTQ on the tied embedding at alpha 0.55: 3.0 bpw instead of 8, at +2-3 % ppl.
- That brings all-in bpw from 4.44 to 3.06 (0.5B) and from 3.82 to 3.06 (1.5B).
- GPTQ is essential here: RTN at the same rate costs +19 %.
- **Recommended all-in operating point: ≈ 3.16-3.18 bpw.** Block alpha 0.47 + LM head alpha 0.55 matches the
  rotated 3/6 mix's ppl (which is at 4.93 / 4.41 bpw all-in with its 8-bit embedding) on both Qwen models.

**Other results from the original study (unchanged):**
- Entropy coding makes 2.25-2.75 bpw usable.
- GPTQ is the most important ingredient.
- Decoder: per-tensor canonical Huffman, ≤ 64 symbols, max code length 12.

**Still open:** 8B (cloud kit ready, not run), Llama-family models, QTIP / QuIP# baselines. See Open items.

## Setup
* Models: Qwen/Qwen2.5-0.5B (494 M params; 358 M in block linears; tied 136 M embedding), HuggingFaceTB/SmolLM2-360M
  (362 M; 315 M; tied 47 M). Base models.
* Metric: WikiText-2 raw test perplexity, **seqlen 2048**, non-overlapping chunks of "\n\n".join(test), remainder dropped.
  Out-of-domain check: 128 x 2048 tokens of C4 'en' validation shard 0.
* Quantized: q,k,v,o,gate,up,down of every block. Embedding/tied LM head: 8-bit symmetric per-row RTN (fp16 scale) for
  every method except BF16 (costs +0.003 ppl on Qwen). Norms and biases bf16 (16 bits in total bpw).
* GPTQ: 128 x 2048 tokens of WikiText-2 train (seed 0), damp 1 %, block 128, act-order (not for VQ); Hessians collected
  once from the full-precision model (non-sequential), identical for all methods. Fake-quant to bf16; rotated methods use
  W_hat = Q(W R) R^T.
* Randomized Hadamard: R = diag(+-1) blockdiag(H_b), H_b Sylvester of size b = largest power of 2 dividing the input dim
  (Qwen: 128 for 896, 256 for 4864; SmolLM2: 64 for 960, 512 for 2560). One R per layer input (q/k/v share, gate/up
  share; o and down own) -> 4 small FWHTs per layer on activations. No storage cost.
* Bits (block linears): NVFP4 4.5, MXFP4 4.25, INT4 g128 4.125 (opentalas/formats.py); INT-b affine = b + (16+b)/group
  (fp16 scale + b-bit zero, MSE clip search); ECSQ = actual canonical-Huffman bitstream (max len 12) + 8 bits/row step
  (E4M3 relative to fp32 tensor scale) + code-length table (8 + 4 bits/symbol); VQ2 = b bits/pair + 8 bits/row +
  fp16 codebook. "Entropy" rows replace the Huffman payload by the per-tensor Shannon entropy.
* ECSQ: Delta_r = alpha * std(row of W R), q = clip(round(w/Delta_r), +-31); GPTQ on exactly this grid.
* Taalas-style approximation (scheme not public): INT3 g64 (3.30 bpw); 3/6 mix = rank matrices by relative
  Hessian-weighted 3-bit RTN error tr(E H E^T)/tr(W H W^T), 6-bit g64 for the worst until 15-20 % of block weights
  (Qwen 15.1 %, 37 matrices, mostly o/v/up; SmolLM2 15.6 %, 53 matrices, mostly v_proj); GPTQ on both.

## Results

![ppl vs bits](ppl_vs_bits.png)

Raw numbers: `results.json`. Block bpw includes scales and code tables; total bpw adds the 8-bit embedding and bf16
norms/biases.

### Qwen2.5-0.5B (WikiText-2, seqlen 2048)

| method | block bpw | total bpw | ppl |
|---|---:|---:|---:|
| BF16 | 16 | 16 | 13.076 |
| BF16 blocks + 8-bit emb | 16 | 13.80 | 13.079 |
| NVFP4 RTN | 4.500 | 5.471 | 14.387 |
| MXFP4 RTN | 4.250 | 5.290 | 16.155 |
| INT4 g128 RTN | 4.125 | 5.199 | 18.201 |
| INT4 per-row +GPTQ | 4.017 | 5.121 | 17.969 |
| INT4 per-row +Had +GPTQ | 4.017 | 5.121 | 13.707 |
| 3/6 mix g64 +GPTQ (unrotated Taalas-style proxy) | 3.758 | 4.933 | 15.445 |
| INT3 g64 RTN | 3.297 | 4.600 | 37.108 |
| INT3 g64 +GPTQ | 3.297 | 4.600 | 16.286 |
| INT3 g64 +Had +GPTQ | 3.297 | 4.600 | 15.110 |
| INT3 per-row +GPTQ | 3.016 | 4.396 | 23.872 |
| INT3 per-row +Had +GPTQ | 3.016 | 4.396 | 15.956 |
| INT2 g64 +Had +GPTQ | 2.281 | 3.864 | 48.772 |
| **ECSQ +Had +GPTQ** α=0.39 | 3.469 | 4.724 | **13.867** |
| **ECSQ +Had +GPTQ** α=0.55 | 3.013 | 4.394 | **14.711** |
| **ECSQ +Had +GPTQ** α=0.67 | 2.729 | 4.188 | **15.624** |
| **ECSQ +Had +GPTQ** α=0.81 | 2.456 | 3.991 | **17.433** |
| **ECSQ +Had +GPTQ** α=0.97 | 2.274 | 3.859 | **20.959** |
| **ECSQ +Had +GPTQ** α=1.2 | 2.012 | 3.669 | **34.734** |
| ECSQ +Had RTN α=0.39 / 0.55 / 0.67 / 0.97 | 3.466 / 3.004 / 2.715 / 2.259 | | 16.119 / 20.207 / 26.995 / 158.0 |
| ECSQ +GPTQ, no Had, clip ±31, α=0.39 / 0.67 / 0.97 | 3.471 / 2.733 / 2.276 | | 218.0 / 224.7 / 23.20 |
| ECSQ +GPTQ, no Had, ±1023, α=0.39 / 0.67 / 0.97 | 3.474 / 2.733 / 2.276 | | 13.979 / 16.226 / 22.561 |
| ECSQ RTN, no Had, α=0.39 / 0.67 | 3.466 / 2.717 | | 64.56 / 28.90 |
| VQ2 +Had +GPTQ b=6 / 5 / 4 | 3.008 / 2.507 / 2.007 | 4.390 / 4.028 / 3.665 | 14.989 / 17.940 / 38.681 |
| VQ2 +Had RTN b=5 | 2.507 | 4.028 | 78.465 |

ECSQ with the Shannon entropy instead of the Huffman payload (same quantized weights, same ppl): 3.429 / 2.945 /
2.673 / 2.416 / 2.178 / 1.909 bpw.

### SmolLM2-360M (WikiText-2, seqlen 2048)

| method | block bpw | total bpw | ppl |
|---|---:|---:|---:|
| BF16 | 16 | 16 | 11.473 |
| NVFP4 RTN | 4.500 | 4.961 | 12.859 |
| MXFP4 RTN | 4.250 | 4.743 | 15.739 |
| INT4 per-row +GPTQ | 4.018 | 4.541 | 15.185 |
| 3/6 mix g64 +GPTQ | 3.773 | 4.328 | 14.361 |
| INT3 g64 RTN / +GPTQ / +Had +GPTQ | 3.297 | 3.915 | 333.4 / 17.077 / 13.708 |
| INT3 per-row +Had +GPTQ | 3.017 | 3.671 | 14.586 |
| **ECSQ +Had +GPTQ** α=0.39 / 0.47 / 0.55 / 0.67 / 0.81 / 0.97 / 1.2 | 3.469 / 3.211 / 3.012 / 2.726 / 2.454 / 2.272 / 2.007 | 4.064 / 3.840 / 3.667 / 3.419 / 3.182 / 3.023 / 2.793 | **12.224 / 12.730 / 13.281 / 14.328 / 16.259 / 20.658 / 41.655** |
| ECSQ +Had RTN α=0.55 / 0.97 | 3.004 / 2.259 | | 26.03 / 1897 |
| ECSQ +GPTQ, no Had (±31 and ±1023 identical) α=0.55 / 0.97 | 3.012 / 2.274 | | 15.00 / 35.01 |
| VQ2 +Had +GPTQ b=5 | 2.508 | 3.229 | 21.119 |

### Out-of-domain check (C4 validation, Qwen2.5-0.5B)

| method | C4 ppl |
|---|---:|
| BF16 | 19.69 |
| NVFP4 | 21.46 |
| INT3 g64 +GPTQ | 26.85 |
| 3/6 mix | 24.97 |
| INT3 g64 +Had +GPTQ | 23.63 |
| ECSQ 2.73 / 3.01 / 3.47 bpw | 24.52 / 22.80 / 21.09 |

## Bits needed to match (ECSQ +Had +GPTQ, Huffman; entropy bound in brackets)

Linear interpolation in log-ppl between measured points.

| target | Qwen2.5-0.5B | SmolLM2-360M |
|---|---|---|
| NVFP4 RTN (4.5) | 3.18 (3.13); C4: ~3.37 | 3.16 (3.11) |
| Taalas-style 3/6 mix (3.76/3.77) | 2.78 (2.72); C4: <= 2.73 | 2.72 (2.67) |
| INT3 g64 +GPTQ (3.30) | 2.63 | 2.42 |
| INT3 g64 +Had +GPTQ (3.30) | ~2.89; C4 ~2.87 | ~2.89 |
| INT3 per-row +Had +GPTQ (3.02) | ~2.68 | ~2.69 |

## Ablations
* No GPTQ: RTN ECSQ needs ~0.8 bpw more (Qwen 3.44 vs 2.63 to reach 16.3 ppl); collapses at 2.26 bpw.
* No Hadamard: SmolLM2 15.0 vs 13.3 (3.01 bpw), 35.0 vs 20.7 (2.27 bpw). Qwen with ±31 clip: GPTQ diverges (ppl ~220);
  with ±1023 (no clipping): NVFP4 match 3.33 vs 3.18 bpw but alphabet grows to 120 symbols.
* Entropy coding vs fixed rate (same Had + GPTQ): -0.41 bpw vs INT3 g64, -0.34 vs INT3 per-row, both models.
* 2-D VQ (fixed rate) is worse than ECSQ at every rate; Huffman on its indices saves only 0.03-0.09 bpw.
* Lagrangian RD-optimized rounding in GPTQ: no gain (single-layer prototype).
* Huffman - entropy gap: 0.10 bpw at ~2 bpw, 0.04 at 3.5 bpw; pair-symbol Huffman closes ~2/3 of it at low rate.

## Huffman decoder requirements
Per tensor canonical code; max length 12 used everywhere (cap at 10: < 0.01 bpw loss; 8: 0.02-0.05; 7: 0.12-0.16;
6: 0.17-0.37; see huffman_maxlen.txt). Alphabet used (max over tensors) 16/20/23/27/33/44 symbols at
2.0/2.27/2.46/2.73/3.0/3.47 bpw on Qwen (SmolLM2: 20/24/29/33/39/53); decoded values within ±31 (6-bit signed).
Side info: ~4 bits/symbol table + 8 bits/row + 32 bits per tensor.

## Caveats
Small models (an 8 B may quantize better or worse; Llama-3.1-8B quantizes worse than Llama-2; gaps may shrink or grow); Qwen 0.5B has strong outliers; in-domain GPTQ calibration
(C4 shows ~0.2 bpw bias for the NVFP4 match); fake quant (bf16 activations); non-sequential GPTQ; Taalas scheme is an
approximation that uses GPTQ and no rotation (the proxy is weaker than INT3 g64 + Had + GPTQ); NVFP4/MXFP4 use RTN; single seed (differences < ~0.1 ppl are noise); bits are ROM
bits, not area: variable-rate streams need parallel decoders, buffering and synchronization, and the argument applies to
a ROM-storage architecture (not to the logic-constant RTL in `opentalas/rtl.py`). See `research/hw/REPORT.md` for the
hardware side.

## Conclusion
On Qwen2.5-0.5B, SmolLM2-360M and (at scale) Qwen2.5-1.5B, entropy-coded uniform scalar quantization after a randomized
block-Hadamard rotation, with GPTQ error compensation on the same grid, saves about **0.4 bpw (~12 %) of block-linear weight
bits against the best fixed-rate rotated GPTQ format (INT3 g64 + Had + GPTQ, 3.30 bpw) at equal perplexity** (2.89-2.91 bpw
vs 3.30). Against our unrotated GPTQ proxy of Taalas' 3/6-bit mix the saving is ~27 % (2.75 vs 3.76 bpw) and against NVFP4
with round-to-nearest ~30 % (3.17 vs 4.5 bpw), but roughly two thirds of the gain over the 3/6 proxy is rotation + GPTQ, which
a fixed-rate INT3 g64 format with the same Hadamard + GPTQ gets without variable-length codes, and INT4 per-row + Had + GPTQ
(4.02 bpw) already beats NVFP4 RTN. Variable-length coding adds ~0.4 bpw on top and opens the 2.3-2.8 bpw range.
Recommended OpenTalas weight format: per-input randomized block Hadamard (applied to activations online), uniform grid with
an 8-bit per-row step, GPTQ (calibrated on broad data), per-tensor canonical Huffman with max code length 10-12 and an
alphabet of <= 64 symbols; operating point alpha ~0.55-0.67 (2.7-3.0 bpw). Fixed-rate INT3 g64 + Hadamard + GPTQ is the
fallback if the variable-rate decoder turns out too costly. An 8B at "2.78 bpw" means the block linears; with an 8-bit
embedding / LM head it is about 3.46 bpw all-in.

## Open items
Done in the review follow-up (last section):
- 3/6 mix + Had + GPTQ;
- MR-GPTQ-style NVFP4 / MXFP4;
- 3 seeds;
- weight-ECSQ + A8 + KV8 at 0.5B and 1.5B;
- LM-head ECSQ;
- zero-shot tasks.

Still open:
* **8B.** `cloud8b/` runs the key subset on Qwen2.5-7B and Llama-3.1-8B. It needs about 8 A100-hours and has not
  been run. The 8B claim is still an extrapolation, and Llama-3.1-8B is known to quantize worse than Llama-2.
* **Llama-family models.** Llama-3.2-1B / 3B, the Llama-3.x architecture at small scale.
* **QTIP / QuIP# at matched bpw.** These are trellis and lattice codebooks, fixed-rate. Fixed-rate 2-D VQ already
  comes within 0.04-0.08 bpw of ECSQ on Qwen, so a stronger vector codebook could match or beat ECSQ there. This is
  the most important missing baseline.
* **Activation path in the RTL.**
  - Make the down_proj input wider (int16) or give it per-token dynamic scaling. Static int8 fails there.
  - Implement per-channel K scales folded into Q. This brought KV8 from +5 % to +1 % in simulation; it is not
    yet in the RTL.
  - Make GPTQ / calibration aware of activation quantization.
  - Model softmax, norm and residual precision, which the simulation leaves in floating point.
* **Calibration control.** In-domain calibration at 0.5B / 360M: 0.5B uses WikiText-only calibration. C4 numbers are
  in the tables.

## Scale check: Qwen2.5-1.5B
`big.py` (layer-by-layer evaluation and quantization so a 1.5 B model fits a 4 GB GPU; same quantizers and bit
accounting as `run.py`), `plot_1p5b.py`, `results_1p5b.json`, `ppl_vs_bits_1p5b.png`. 1.31 B block-linear weights out of
1.54 B. GPTQ calibration: 64 x 2048 tokens of C4 train + 64 x 2048 of WikiText-2 train (broad, unlike the 0.5 B runs).
Eval: WikiText-2 test and a C4 validation slice, seqlen 2048.

| method | block bpw | WikiText-2 ppl | C4 ppl |
|---|---:|---:|---:|
| BF16 | 16.00 | 9.270 | 14.582 |
| NVFP4 RTN | 4.50 | 9.903 | 15.437 |
| MXFP4 RTN | 4.25 | 10.467 | 16.376 |
| INT4 per-row +Had +GPTQ | 4.01 | 9.603 | 15.115 |
| 3/6-bit mix g64 +GPTQ (15.2 % at 6 bit) | 3.76 | 10.498 | 16.579 |
| INT3 g64 +Had +GPTQ | 3.30 | 10.249 | 16.203 |
| ECSQ a=0.39 +Had +GPTQ | 3.47 | 9.623 | 15.134 |
| ECSQ a=0.47 +Had +GPTQ | 3.21 | 9.852 | 15.435 |
| ECSQ a=0.55 +Had +GPTQ | 3.01 | 10.108 | 15.762 |
| ECSQ a=0.55 +Had +GPTQ, sequential | 3.01 | 10.074 | 15.760 |
| ECSQ a=0.55 +Had RTN (no GPTQ) | 3.00 | 11.902 | 18.231 |
| ECSQ a=0.67 +Had +GPTQ | 2.72 | 10.522 | 16.488 |
| ECSQ a=0.67 +Had +GPTQ, sequential | 2.72 | 10.516 | 16.430 |
| ECSQ a=0.81 +Had +GPTQ | 2.45 | 11.251 | 17.536 |
| ECSQ a=0.97 +Had +GPTQ | 2.27 | 12.691 | 19.573 |

Bits needed to match (ECSQ +Had +GPTQ, Huffman bpw; log-ppl interpolation):

| target | eval | Qwen2.5-0.5B | SmolLM2-360M | Qwen2.5-1.5B |
|---|---|---:|---:|---:|
| NVFP4 (4.50) | WikiText-2 | 3.18 | 3.16 | **3.17** |
| NVFP4 (4.50) | C4 | 3.37 | n/a | **3.21** |
| 3/6 mix (3.76) | WikiText-2 | 2.78 | 2.72 | **2.74** |
| 3/6 mix (3.76) | C4 | <= 2.73 | n/a | **2.70** |
| INT3 g64 +Had +GPTQ (3.30) | WikiText-2 / C4 | | | 2.91 / 2.84 |

Findings:
* **The ~2.75 bpw operating point holds at 1.5 B** (2.70-2.74), and the NVFP4-equivalent point stays at ~3.2 bpw.
  With broad calibration, WikiText-2 and C4 agree within 0.04 bpw, so the 0.2 bpw C4 shift at 0.5 B was calibration
  bias, not a weakness of the format.
* GPTQ is still the main ingredient: at a=0.55, RTN costs +1.8 ppl (11.90 vs 10.11). Sequential GPTQ is worth only
  0.00-0.03 ppl (noise level), so the cheaper non-sequential flow is enough.
* Fixed-rate INT4 per-row +Had +GPTQ (4.01 bpw) beats NVFP4 RTN (9.60 vs 9.90) and almost equals ECSQ at 3.47 bpw. As
  at 0.5 B, ECSQ saves ~0.3-0.4 bpw over the best fixed-rate format of equal quality (INT3 g64: 3.30 vs 2.84-2.91).
* Decoder requirements are unchanged or easier: max code length 12, alphabet <= 37 symbols (<= 27 at a=0.55),
  values within [-20, 19], all well inside the 64-symbol / +-31 budget.
* Rate is very uniform, which helps a fixed ROM floorplan: per-tensor bpw max/min <= 1.02, per-layer bpw within
  +-0.4 %, and the worst single row is <= 1.06x its tensor's mean. A lane needs only ~6 % rate headroom (or a small
  FIFO) to stream rows at a fixed weight rate.

Remaining caveats (see Open items): still fake quant with bf16 activations, a single seed, and a 1.5 B model (the 8 B is an extrapolation: Llama-3.1-8B quantizes worse than Llama-2). The 3/6 mix is our unrotated GPTQ approximation of Taalas' scheme, and NVFP4 / MXFP4 are RTN.

## Review follow-up experiments
Runs requested by the independent review (`research/review/REVIEW.md`: C1, C2, M2, M4 and "needed for (a)").

**Code.**
- `run.py` / `big.py`: new methods and options:
  - `fp4:` MR-GPTQ-style FP4;
  - `mix36:had=1`;
  - `ealpha=` LM-head ECSQ;
  - `--seed`, `--a8`, `--tasks`.
- `hwsim.py`: A8 / KV8 simulation.
- `tasks.py`: zero-shot scorer.
- `followup/`:
  - queues `stage_a.sh`, `stage_b.sh`, `stage_c.sh`, `run_all.sh`;
  - logs and results `res_*.json`;
  - `analyze.py`, which prints every table below;
  - `plot_followup.py`;
  - `fair_baselines.png`.
- `cloud8b/`: the 8B kit.

The same Hessians, calibration sets and GPTQ settings as the original study are used throughout:
- 0.5B / 360M: WikiText-2 train;
- 1.5B: C4 + WikiText-2.

The laptop GPU ran at 85-94 °C for much of the session, with eval up to 4x slower. Some parts were therefore
reduced; see the end.

![fair baselines](followup/fair_baselines.png)

### C1: fair fixed-rate baselines and bits to match
New fixed-rate baselines, all with Hadamard + GPTQ on the same Hessians:
* **3/6-bit mix g64 + Had + GPTQ.** The rotated Taalas proxy. The sensitivity ranking is done after the same
  rotation; 15-20 % of the weights are at 6 bit.
* **NVFP4 / MXFP4 + Had + GPTQ (MR-GPTQ-style).**
  - Rotation: a randomized block Hadamard of the group size (16 / 32), or our default 128 / 256 block.
  - Static block scales come from the rotated weights. Plain = amax rule. `mse` = best block MSE among 13 E4M3
    scales from 0.70 to 1.00 × amax/6 (NVFP4), or among 2^(k-1..k+1) (MXFP4).
  - GPTQ then runs on the E2M1 grid. Bits are unchanged: 4.5 / 4.25.
  - Ablations on 0.5B, ppl:

    | NVFP4 variant | ppl |
    |---|---:|
    | RTN | 14.39 |
    | + Had16 (RTN) | 14.82 |
    | + GPTQ, no Had | 13.68 |
    | + Had16 + GPTQ | 13.57 |
    | + Had128/256 + GPTQ | 13.56 |
    | + Had16 + GPTQ + mse | 13.52 |

    The best MXFP4 variant (+ Had32 + GPTQ + mse) gives 13.68.
* **INT3 g32 / g128 and INT4 g128 + Had + GPTQ.** These fill in the scalar frontier.
* **VQ2 b=6 + Had + GPTQ** on SmolLM2 and 1.5B. It was measured only on 0.5B before.
* **ECSQ alpha 0.47 / 0.33 / 0.28.** These extend the ECSQ curve to 3.2-3.94 bpw, so no target needs extrapolation.

ECSQ bits needed to match each fixed-rate format, WikiText-2. Formats in bold are on the fixed-rate Pareto frontier
(no other fixed-rate format is both smaller and better).

| model | fixed-rate format | bpw | ppl | ECSQ bpw | saving |
|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | NVFP4 RTN | 4.50 | 14.387 | 3.13 | -1.37 (-31 %) |
| Qwen2.5-0.5B | **NVFP4 +Had16 +GPTQ mse** | 4.50 | 13.520 | 3.79 | -0.71 (-16 %) |
| Qwen2.5-0.5B | MXFP4 +Had32 +GPTQ mse | 4.25 | 13.684 | 3.61 | -0.64 (-15 %) |
| Qwen2.5-0.5B | **INT4 g128 +Had +GPTQ** | 4.16 | 13.533 | 3.76 | -0.39 (-9 %) |
| Qwen2.5-0.5B | **INT4 per-row +Had +GPTQ** | 4.02 | 13.707 | 3.59 | -0.43 (-11 %) |
| Qwen2.5-0.5B | 3/6-bit mix g64 +GPTQ | 3.76 | 15.445 | 2.78 | -0.97 (-26 %) |
| Qwen2.5-0.5B | **3/6-bit mix g64 +Had +GPTQ** | 3.76 | 14.553 | 3.07 | -0.69 (-18 %) |
| Qwen2.5-0.5B | **INT3 g32 +Had +GPTQ** | 3.59 | 14.690 | 3.02 | -0.57 (-16 %) |
| Qwen2.5-0.5B | INT3 g64 +Had +GPTQ | 3.30 | 15.110 | 2.89 | -0.41 (-12 %) |
| Qwen2.5-0.5B | INT3 g128 +Had +GPTQ | 3.15 | 15.366 | 2.81 | -0.34 (-11 %) |
| Qwen2.5-0.5B | INT3 per-row +Had +GPTQ | 3.02 | 15.956 | 2.68 | -0.34 (-11 %) |
| Qwen2.5-0.5B | **VQ2 b=6 +Had +GPTQ** | 3.01 | 14.989 | 2.92 | -0.08 (-3 %) |
| Qwen2.5-0.5B | **VQ2 b=5 +Had +GPTQ** | 2.51 | 17.940 | 2.43 | -0.08 (-3 %) |
| SmolLM2-360M | NVFP4 RTN | 4.50 | 12.859 | 3.16 | -1.34 (-30 %) |
| SmolLM2-360M | **NVFP4 +Had16 +GPTQ mse** | 4.50 | 12.025 | 3.67 | -0.83 (-18 %) |
| SmolLM2-360M | MXFP4 +Had32 +GPTQ mse | 4.25 | 12.273 | 3.44 | -0.81 (-19 %) |
| SmolLM2-360M | **INT4 per-row +Had +GPTQ** | 4.02 | 12.146 | 3.55 | -0.47 (-12 %) |
| SmolLM2-360M | 3/6-bit mix g64 +GPTQ | 3.77 | 14.361 | 2.72 | -1.05 (-28 %) |
| SmolLM2-360M | **3/6-bit mix g64 +Had +GPTQ** | 3.77 | 12.874 | 3.16 | -0.61 (-16 %) |
| SmolLM2-360M | **INT3 g64 +Had +GPTQ** | 3.30 | 13.708 | 2.89 | -0.40 (-12 %) |
| SmolLM2-360M | **INT3 per-row +Had +GPTQ** | 3.02 | 14.586 | 2.69 | -0.33 (-11 %) |
| SmolLM2-360M | **VQ2 b=6 +Had +GPTQ** | 3.01 | 17.040 | 2.42 | -0.59 (-20 %) |
| SmolLM2-360M | **VQ2 b=5 +Had +GPTQ** | 2.51 | 21.119 | 2.26 | -0.24 (-10 %) |
| Qwen2.5-1.5B | NVFP4 RTN | 4.50 | 9.903 | 3.17 | -1.33 (-30 %) |
| Qwen2.5-1.5B | **NVFP4 +Had16 +GPTQ mse** | 4.50 | 9.462 | 3.91 | -0.59 (-13 %) |
| Qwen2.5-1.5B | MXFP4 +Had32 +GPTQ mse | 4.25 | 9.578 | 3.58 | -0.67 (-16 %) |
| Qwen2.5-1.5B | **INT4 g128 +Had +GPTQ** | 4.16 | 9.517 | 3.75 | -0.41 (-10 %) |
| Qwen2.5-1.5B | **INT4 per-row +Had +GPTQ** | 4.01 | 9.603 | 3.52 | -0.49 (-12 %) |
| Qwen2.5-1.5B | **3/6-bit mix g64 +Had +GPTQ** | 3.77 | 10.033 | 3.07 | -0.70 (-19 %) |
| Qwen2.5-1.5B | 3/6-bit mix g64 +GPTQ | 3.76 | 10.498 | 2.74 | -1.02 (-27 %) |
| Qwen2.5-1.5B | INT3 g64 +Had +GPTQ | 3.30 | 10.249 | 2.91 | -0.39 (-12 %) |
| Qwen2.5-1.5B | **VQ2 b=6 +Had +GPTQ** | 3.00 | 10.166 | 2.97 | -0.04 (-1 %) |

On C4 validation (1.5B; broad calibration), the savings are similar or slightly larger:

| fixed-rate format (1.5B) | ECSQ bpw to match on C4 | saving |
|---|---:|---:|
| NVFP4 + Had16 + GPTQ mse | 3.69 | -0.81 |
| INT4 g128 + Had + GPTQ | 3.66 | -0.49 |
| 3/6 + Had + GPTQ | 2.99 | -0.78 |
| INT3 g64 + Had + GPTQ | 2.84 | -0.46 |
| VQ2 b=6 + Had + GPTQ | 2.87 | -0.13 |

Reading:
* **Rotation + GPTQ fixes most of the old baselines.** 3/6 + Had beats the unrotated proxy by 0.9 / 1.5 / 0.47 ppl,
  and MR-GPTQ NVFP4 beats NVFP4 RTN by 0.87 / 0.83 / 0.44.
* **ECSQ's margin over the best scalar fixed-rate format** is 0.33-0.57 bpw (9-16 %) at every quality level
  measured, about 2.7 to 4 bpw.
* **Against fixed-rate 2-D VQ + Had + GPTQ the margin is model dependent:**
  - 0.04-0.08 bpw (1-3 %) on Qwen 0.5B / 1.5B;
  - but VQ is much worse on SmolLM2: at 3.0 bpw it gives ppl 17.0, against 13.3 for ECSQ.
* **The variable-length code is not the only way to get the gain.** A small fixed-rate vector codebook gets most of
  it on Qwen. QTIP / QuIP#-style trellis or lattice codebooks were not run and could do better still.

### M4: seeds
Three seeds: 0 = the original study, 1 and 2 = new. Each seed redraws the calibration set (random WikiText-2
windows; for 1.5B, also the C4 documents) and all Hadamard signs. The Hessians are recomputed for each seed.

Qwen2.5-0.5B (seeds 0, 1, 2):

| method | bpw | ppl mean ± std | per seed |
|---|---:|---:|---|
| ECSQ a=0.470 +Had +GPTQ | 3.212 | 14.189 ± 0.034 | 14.150 / 14.204 / 14.213 |
| ECSQ a=0.550 +Had +GPTQ | 3.013 | 14.673 ± 0.034 | 14.711 / 14.658 / 14.649 |
| ECSQ a=0.670 +Had +GPTQ | 2.729 | 15.654 ± 0.026 | 15.624 / 15.667 / 15.671 |
| INT3 g64 +Had +GPTQ | 3.297 | 15.092 ± 0.060 | 15.110 / 15.026 / 15.141 |
| 3/6-bit mix g64 +Had +GPTQ | 3.767 | 14.549 ± 0.034 | 14.553 / 14.514 / 14.581 |
| ECSQ bpw to match INT3 g64 +Had +GPTQ (3.30) | | **2.889 ± 0.017** | 2.887 / 2.908 / 2.874 |
| ECSQ bpw to match 3/6-bit mix g64 +Had +GPTQ (3.76) | | **3.063 ± 0.017** | 3.068 / 3.076 / 3.044 |

Qwen2.5-1.5B (seeds 0, 1, 2):

| method | bpw | ppl mean ± std | per seed |
|---|---:|---:|---|
| ECSQ a=0.550 +Had +GPTQ | 3.010 | 10.084 ± 0.028 | 10.108 / 10.053 / 10.093 |
| ECSQ a=0.670 +Had +GPTQ | 2.724 | 10.540 ± 0.035 | 10.522 / 10.516 / 10.580 |
| INT3 g64 +Had +GPTQ | 3.297 | 10.238 ± 0.039 | 10.249 / 10.194 / 10.270 |
| 3/6-bit mix g64 +Had +GPTQ | 3.765 | 10.028 ± 0.029 | 10.033 / 9.998 / 10.055 |
| ECSQ bpw to match INT3 g64 +Had +GPTQ (3.30) | | **2.912 ± 0.009** | 2.911 / 2.921 / 2.904 |
| ECSQ bpw to match 3/6-bit mix g64 +Had +GPTQ (3.77) | | **3.048 ± 0.018** | 3.068 / 3.045 / 3.033 |

- The seed-to-seed std is 0.03-0.06 ppl, roughly 0.2-0.4 %.
- The bits-to-match numbers move by ≤ 0.02 bpw.
- The ECSQ advantage is therefore far outside seed noise:
  - 0.41 ± 0.02 bpw vs INT3 g64 + Had + GPTQ;
  - 0.69-0.72 ± 0.02 bpw vs the rotated 3/6 mix.
- On 1.5B, seeds 1 and 2 have no alpha = 0.47 point, so their 3/6 match is extrapolated by ≤ 0.03 bpw from the
  0.55 / 0.67 slope.

### M2: hardware arithmetic (A8 / KV8)
`hwsim.py` puts forward pre-hooks on every linear (q/k/v, o, gate/up, down and the LM head):
- The input is rotated with the same Hadamard as the stored weights and fake-quantized to int8, then rotated back.
  This is exactly Q8(x R) · Q(W R)^T.
- The attention function quantizes Q, K (after RoPE) and V.

Calibration uses 16 × 2048 calibration tokens on the weight-quantized model.

Modes:
- `static`: the RTL compiler's rule, 2^ceil(log2(1.15 · max / 127)) per tensor, never clipping.
- `mse`: the power-of-two scale with the smallest calibration MSE.
- `s16`: the static rule with int16 codes.
- `dyn`: per-token dynamic power of two.
- `kv`: the RTL's per-kv-head static scale 120 / (1.1 · max) for K and V, per-layer for Q.
- `kvmse`: per-head scale c · max / 120, with c chosen by MSE.
- `kvnoq`: K, V only.
- `kvch`: per-channel K scale shared by RoPE pairs, which can be folded into Q.

Softmax, norms and the residual stream stay in floating point. WikiText-2 ppl:

Each cell gives ppl, then the change relative to W only.

| model | weights (block bpw) | W only | KV8 | KV8 per-ch K | A8 static (RTL rule) | A8 static, down int16 + KV8 | A8 mse, down int16 + KV8 | A8 mse, down int16 + KV8 per-ch K | A8 dyn | A8 dyn + KV8 | A8 dyn + KV8 mse | A8 dyn + KV8 per-ch K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | ECSQ a=0.528 +Had +GPTQ (3.07) | 14.500 | 15.17 (+5 %) | 14.65 (+1 %) | 63.2 (×4.4) | 16.51 (+14 %) | 15.59 (+8 %) | 15.04 (+4 %) | 14.77 (+2 %) | 15.47 (+7 %) | 15.45 (+7 %) | 14.93 (+3 %) |
| Qwen2.5-0.5B | 3/6-bit mix g64 +Had +GPTQ (3.76) | 14.553 | 15.23 (+5 %) |  | 61.8 (×4.2) | 16.54 (+14 %) | 15.63 (+7 %) |  | 14.82 (+2 %) | 15.52 (+7 %) |  |  |
| Qwen2.5-0.5B | BF16 (16.00) | 13.076 | 13.61 (+4 %) |  | 51.1 (×3.9) | 14.75 (+13 %) | 13.97 (+7 %) |  | 13.31 (+2 %) | 13.85 (+6 %) | 13.80 (+6 %) |  |
| Qwen2.5-1.5B | ECSQ a=0.527 +Had +GPTQ (3.07) | 9.984 | 10.49 (+5 %) | 10.04 (+1 %) | 17.34 (+74 %) | 11.40 (+14 %) | 10.74 (+8 %) | 10.30 (+3 %) |  | 10.82 (+8 %) | 10.61 (+6 %) | 10.36 (+4 %) |
| Qwen2.5-1.5B | BF16 (16.00) | 9.270 | 9.59 (+3 %) |  | 15.37 (+66 %) | 10.40 (+12 %) | 9.84 (+6 %) |  |  | 9.90 (+7 %) | 9.74 (+5 %) |  |

Per-site diagnosis (BF16 weights + rotation, 8 eval chunks, 0.5B), each site alone with the static rule:

| site | ppl |
|---|---:|
| none (bf16) | 11.59 |
| attn_in | 11.62 |
| o_in | 11.62 |
| mlp_in | 11.63 |
| LM-head input | 12.40 |
| down_proj input | 38.42 |

Rotated calibration maxima of the down_proj input reach about 105 (layers 2 and 21), far above the typical value.

Findings:
* **The RTL's static int8 rule cannot be used as is.** The down_proj input needs int16 codes (or a per-token scale),
  and the LM-head input needs an MSE / clipping scale.
* With those two fixes, A8 + KV8 costs +7.5 % ppl at the 3/6-matched point on both models.
* Dynamic per-token A8 + KV8 costs +6.7 % (0.5B) and +8.4 % (1.5B). With MSE-chosen KV scales it is +6.3 % on 1.5B.
* **KV8 with the RTL's per-head scales costs +4.6 % (0.5B) and +5.1 % (1.5B).**
  - MSE-chosen per-head scales: +4.5 % / +2.8 %.
  - Leaving Q in bf16: +3.5 % (0.5B).
* **A per-channel K scale shared by RoPE pairs brings KV8 down to +1.0 % / +0.6 %.** It costs no extra hardware: the
  scale folds into Q, and V stays per head.
* **Best measured end-to-end path:** MSE power-of-two A8 + int16 down_proj input + KV8 with per-channel K. It costs
  +3.7 % (0.5B) and +3.1 % (1.5B) over weight-only.
* **ECSQ and the rotated 3/6 mix degrade identically under A8 / KV8** (0.5B: 15.59 vs 15.63 with
  `mse;down_in=s16+kv`). The weight-format comparison is therefore unchanged by the activation path.

### C2: embedding / LM head with ECSQ
How it is done:
- The tied embedding / LM head is quantized with ECSQ, with a step of alpha · std(row of E R).
- GPTQ uses the Hessian of the LM-head input (final-norm output, same calibration set).
- `+Had` rotates the LM-head input with a randomized block Hadamard; the embedding lookup then needs one inverse FWHT
  per token.
- The block linears are at the 3/6-matched ECSQ point.

"All-in" = all ROM bits / all parameters (embedding, norms and biases included).

| model | block linears | embedding / LM head | block bpw | emb bpw | all-in bpw | WikiText-2 ppl |
|---|---|---|---:|---:|---:|---:|
| Qwen2.5-0.5B | ECSQ a=0.528 +Had +GPTQ | 8-bit RTN | 3.07 | 8.02 | 4.44 | 14.500 |
| Qwen2.5-0.5B | ECSQ a=0.528 +Had +GPTQ | ECSQ a=0.55 +GPTQ | 3.07 | 3.02 | 3.06 | 14.988 |
| Qwen2.5-0.5B | ECSQ a=0.528 +Had +GPTQ | ECSQ a=0.55 +Had +GPTQ | 3.07 | 3.02 | 3.06 | 14.916 |
| Qwen2.5-0.5B | ECSQ a=0.528 +Had +GPTQ | ECSQ a=0.55 +Had RTN | 3.07 | 3.01 | 3.06 | 17.287 |
| Qwen2.5-0.5B | ECSQ a=0.528 +Had +GPTQ | ECSQ a=0.67 +Had +GPTQ | 3.07 | 2.73 | 2.98 | 15.155 |
| Qwen2.5-0.5B | ECSQ a=0.528 +Had +GPTQ | ECSQ a=0.81 +Had +GPTQ | 3.07 | 2.46 | 2.90 | 15.446 |
| Qwen2.5-0.5B | ECSQ a=0.470 +Had +GPTQ | ECSQ a=0.55 +Had +GPTQ | 3.21 | 3.02 | 3.16 | 14.544 |
| Qwen2.5-0.5B | ECSQ a=0.470 +Had +GPTQ | ECSQ a=0.67 +Had +GPTQ | 3.21 | 2.73 | 3.08 | 14.796 |
| Qwen2.5-0.5B | ECSQ a=0.390 +Had +GPTQ | ECSQ a=0.55 +Had +GPTQ | 3.47 | 3.02 | 3.35 | 14.253 |
| Qwen2.5-1.5B | ECSQ a=0.527 +Had +GPTQ | ECSQ a=0.55 +Had +GPTQ | 3.07 | 3.01 | 3.06 | 10.182 |
| Qwen2.5-1.5B | ECSQ a=0.527 +Had +GPTQ | ECSQ a=0.81 +Had +GPTQ | 3.07 | 2.45 | 2.98 | 10.445 |
| Qwen2.5-1.5B | ECSQ a=0.470 +Had +GPTQ | ECSQ a=0.55 +Had +GPTQ | 3.21 | 3.01 | 3.18 | 10.043 |
| Qwen2.5-1.5B | ECSQ a=0.527 +Had +GPTQ | 8-bit RTN | 3.07 | 8.01 | 3.82 | 9.984 |
| Qwen2.5-0.5B | 3/6-bit mix g64 +Had +GPTQ (reference) | 8-bit RTN | 3.76 | 8.02 | 4.93 | 14.553 |
| Qwen2.5-1.5B | 3/6-bit mix g64 +Had +GPTQ (reference) | 8-bit RTN | 3.77 | 8.02 | 4.41 | 10.033 |

Findings:
* **Alpha 0.55 + Had + GPTQ on the LM head is the recommended setting.**
  - It costs 3.0 bpw instead of 8.
  - ppl rises by 2.9 % (0.5B) or 2.0 % (1.5B).
  - All-in bpw falls from 4.44 to 3.06 (0.5B) and from 3.82 to 3.06 (1.5B).
  - Alphabet ≤ 24 symbols, max code length 12: the same decoder as the block linears.
* Without GPTQ the same rate costs +19 %. Without the Hadamard it costs +0.5 % more ppl and needs 35 symbols.
* **At equal quality, all-in bpw drops from 4.93 / 4.41 to 3.16 / 3.18.** The comparison is with the rotated 3/6 mix
  plus an 8-bit embedding.
  - Setting: block linears at alpha 0.47 (3.21 bpw) and the LM head at alpha 0.55.
  - ppl: 14.544 vs 14.553 (0.5B), 10.043 vs 10.033 (1.5B).
  - Part of this gain is not specific to ECSQ: a fixed-rate format could also quantize its LM head below 8 bit with
    GPTQ. That was not measured.
  - **Recommended all-in operating point: about 3.1-3.2 bpw** (block alpha ≈ 0.47-0.53, LM-head alpha 0.55, Had +
    GPTQ on both).

Arithmetic for Llama-3.1-8B: 8.03 B parameters, an untied embedding + head of 2 × 525 M, and block linears at
2.78 bpw (the hw estimator's point).

| embedding / LM head | all-in bpw |
|---|---:|
| both 8 bit (the review's number) | 3.46 |
| LM head ECSQ at 3.0 bpw, input embedding 8 bit | 3.14 |
| both ECSQ at 3.0 bpw | 2.81 |

At the 3/6-matched block point (3.06 bpw), the three rows become 3.71 / 3.40 / 3.07. These are arithmetic, not
measurements: the 8B quality cost of a quantized embedding / head is not measured.

### M4: zero-shot tasks
How the tasks are scored:
- Prompts, splits, target delimiter and metrics are those of lm-evaluation-harness v0.4, re-implemented in `tasks.py`.
  lm_eval itself was not installed, to avoid changing the shared venv.
- acc_norm is used, except WinoGrande (acc).
- Mean = unweighted mean over the 5 tasks.
- "vs BF16" = paired per-document difference, ± stderr.

Qwen2.5-0.5B, **full sets** (ARC-e 2376, ARC-c 1172, HellaSwag 10042, PIQA 1838, WinoGrande 1267 documents):

| method | block bpw | ppl | arc_easy | arc_challenge | hellaswag | piqa | winogrande | mean | Δ mean vs BF16 (paired) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 16.00 | 13.08 | 58.4 ± 1.0 | 32.3 ± 1.4 | 52.2 ± 0.5 | 70.1 ± 1.1 | 56.8 ± 1.4 | 53.9 |  |
| NVFP4 RTN | 4.50 | 14.39 | 58.3 ± 1.0 | 31.3 ± 1.4 | 50.9 ± 0.5 | 69.2 ± 1.1 | 55.9 ± 1.4 | 53.1 | -0.8 ± 0.3 |
| NVFP4 +Had16 +GPTQ mse | 4.50 | 13.52 | 60.4 ± 1.0 | 32.1 ± 1.4 | 50.8 ± 0.5 | 70.2 ± 1.1 | 55.8 ± 1.4 | 53.9 | -0.1 ± 0.3 |
| INT3 g64 +Had +GPTQ | 3.30 | 15.11 | 52.9 ± 1.0 | 29.4 ± 1.3 | 47.3 ± 0.5 | 66.7 ± 1.1 | 56.0 ± 1.4 | 50.5 | -3.5 ± 0.4 |
| 3/6-bit mix g64 +Had +GPTQ | 3.76 | 14.55 | 54.3 ± 1.0 | 30.1 ± 1.3 | 48.4 ± 0.5 | 67.7 ± 1.1 | 56.0 ± 1.4 | 51.3 | -2.6 ± 0.4 |
| ECSQ a=0.528 +Had +GPTQ | 3.07 | 14.50 | 52.4 ± 1.0 | 29.8 ± 1.3 | 49.8 ± 0.5 | 67.6 ± 1.1 | 56.6 ± 1.4 | 51.2 | -2.7 ± 0.4 |
| ECSQ a=0.603 +Had +GPTQ | 2.87 | 15.22 | 56.6 ± 1.0 | 32.4 ± 1.4 | 48.7 ± 0.5 | 68.7 ± 1.1 | 55.0 ± 1.4 | 52.3 | -1.7 ± 0.4 |
| ECSQ a=0.528 +Had +GPTQ, LM head ECSQ a=0.55 +Had +GPTQ (3.06 all-in) | 3.07 | 14.92 | 51.9 ± 1.0 | 29.9 ± 1.3 | 49.6 ± 0.5 | 67.2 ± 1.1 | 56.4 ± 1.4 | 51.0 | -3.0 ± 0.4 |

Qwen2.5-1.5B, **full sets except HellaSwag** (ARC-e 2376, ARC-c 1172, HellaSwag a fixed random 3000 of 10042, PIQA 1838, WinoGrande 1267 documents; the same documents for every method):

| method | block bpw | ppl | arc_easy | arc_challenge | hellaswag | piqa | winogrande | mean | Δ mean vs BF16 (paired) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 16.00 | 9.27 | 71.7 ± 0.9 | 44.8 ± 1.5 | 67.8 ± 0.9 | 76.0 ± 1.0 | 63.3 ± 1.4 | 64.7 |  |
| NVFP4 RTN | 4.50 | 9.90 | 66.9 ± 1.0 | 41.3 ± 1.4 | 65.7 ± 0.9 | 75.9 ± 1.0 | 62.0 ± 1.4 | 62.4 | -2.3 ± 0.4 |
| NVFP4 +Had16 +GPTQ mse | 4.50 | 9.46 | 72.4 ± 0.9 | 44.5 ± 1.5 | 66.9 ± 0.9 | 75.5 ± 1.0 | 63.3 ± 1.4 | 64.5 | -0.2 ± 0.3 |
| INT3 g64 +Had +GPTQ | 3.30 | 10.25 | 71.5 ± 0.9 | 40.4 ± 1.4 | 63.9 ± 0.9 | 74.4 ± 1.0 | 62.1 ± 1.4 | 62.5 | -2.3 ± 0.4 |
| 3/6-bit mix g64 +Had +GPTQ | 3.77 | 10.03 | 72.7 ± 0.9 | 42.4 ± 1.4 | 65.4 ± 0.9 | 75.1 ± 1.0 | 61.9 ± 1.4 | 63.5 | -1.2 ± 0.4 |
| ECSQ a=0.527 +Had +GPTQ | 3.07 | 9.98 | 73.4 ± 0.9 | 45.3 ± 1.5 | 65.5 ± 0.9 | 74.8 ± 1.0 | 63.3 ± 1.4 | 64.5 | -0.2 ± 0.4 |
| ECSQ a=0.592 +Had +GPTQ | 2.89 | 10.22 | 71.8 ± 0.9 | 41.8 ± 1.4 | 65.4 ± 0.9 | 75.5 ± 1.0 | 61.2 ± 1.4 | 63.1 | -1.6 ± 0.4 |
| ECSQ a=0.527 +Had +GPTQ, LM head ECSQ a=0.55 +Had +GPTQ (3.06 all-in) | 3.07 | 10.18 | 73.4 ± 0.9 | 45.9 ± 1.5 | 65.4 ± 0.9 | 74.4 ± 1.0 | 61.6 ± 1.4 | 64.1 | -0.6 ± 0.4 |

Findings:
* **Our scorer reproduces lm-eval's numbers for this model.** BF16 Qwen2.5-0.5B scores ARC-e acc 64.5, ARC-c acc_norm
  32.3, HellaSwag acc_norm 52.2, PIQA 70.2 and WinoGrande 56.8, the commonly reported values.
* **Losses against BF16 on 0.5B (full sets):**
  - NVFP4 + Had + GPTQ is lossless (-0.1 ± 0.3).
  - NVFP4 RTN loses 0.8 ± 0.3.
  - Every ~3-bit format loses 1.7-3.5 points of mean accuracy.
* **At equal perplexity, ECSQ is at least as good as the fixed-rate formats** (0.5B, paired over all 16.7k
  documents):
  - ECSQ at 3.07 bpw vs the rotated 3/6 mix at 3.76 bpw: -0.1 ± 0.4 points.
  - ECSQ at 2.87 bpw vs INT3 g64 + Had + GPTQ at 3.30 bpw: +1.8 ± 0.5 points.
* **Accuracy does not follow perplexity exactly at this resolution.** ECSQ alpha 0.603 has higher ppl than alpha 0.528
  but scores 1.1 points more, mostly on ARC-e (+4.2). Treat differences of 1-2 points between formats of similar ppl
  as unresolved. Tasks were scored for one seed only.
* **The ECSQ LM head (3.06 bpw all-in) costs a further 0.2 ± 0.3 points** against the 8-bit embedding.
* **1.5B (full sets, HellaSwag 3000 documents; paired over 9.65k documents):**
  - ECSQ at 3.07 bpw is within error of BF16 (-0.2 ± 0.4) and of NVFP4 + Had + GPTQ at 4.5 bpw (-0.1 ± 0.4).
  - ECSQ at 3.07 bpw vs the rotated 3/6 mix at 3.77 bpw (equal ppl): +1.0 ± 0.4 points.
  - ECSQ at 2.89 bpw vs INT3 g64 + Had + GPTQ at 3.30 bpw (equal ppl): +0.7 ± 0.4 points.
  - The ECSQ LM head (3.06 bpw all-in) costs a further 0.3 ± 0.3 points.
  - NVFP4 RTN and INT3 g64 both lose 2.3 ± 0.4.
  - The 0.5B result (ECSQ = 3/6 mix) and the 1.5B result (ECSQ ahead by 1.0) together support "at least as good at
    equal ppl", not "better": one seed, and differences of ~1 point between formats of similar ppl were unresolved
    on 0.5B.

### Skipped / reduced, and why
* **The GPU was thermally throttled** (85-94 °C, 25-50 W) for much of the session. To fit:
  - task scoring first used 1000-document subsets (0.5B) and 300-document subsets (1.5B). It then turned out to be
    cheap, and the full sets were rerun.
    - 0.5B: done on the full sets.
    - 1.5B: rerun with 8 configs, HellaSwag limited to a fixed random 3000 of 10042 (other tasks full) to save GPU
      time. The run was cut off once when a session ended and was relaunched; the table above is the complete rerun.
  - The 1.5B A8 / KV8 table covers only ECSQ and BF16 (no 3/6 mix); on 0.5B the two weight formats behave
    identically.
  - 1.5B LM-head ECSQ: two alphas plus one matched point.
* **Not run:**
  - QTIP / QuIP#, which would need their own codebook implementations;
  - Llama-family models, which are gated;
  - the 8B models, in the cloud kit;
  - lm_eval itself (own scorer instead);
  - per-token dynamic A8 on every 1.5B config.
* **Calibration domain.** Seeds vary the calibration draw but not its domain. 0.5B / 360M still calibrate on
  WikiText-2 train.
