# How many bits per weight does a hardwired chip need?

ECSQ (randomized Hadamard + uniform grid + GPTQ + per-tensor Huffman) vs NVFP4 / MXFP4 / INT4 / 2-D VQ and an
unrotated GPTQ proxy of Taalas' 3/6-bit scheme. Qwen2.5-0.5B (main) and SmolLM2-360M (cross-check). Nov 2026.

## TL;DR
* **Headline: entropy-coded ECSQ (randomized Hadamard + uniform grid + GPTQ + per-tensor Huffman) saves about 0.4 bpw
  (~12 %) on the block linears against the best fixed-rate rotated GPTQ format we measured, INT3 g64 + Had + GPTQ (3.30
  bpw), at equal perplexity.** ECSQ matches that format at 2.89 bpw (Qwen2.5-0.5B and SmolLM2-360M, WikiText-2) and 2.91 bpw
  (Qwen2.5-1.5B; 2.84 on C4). This is the fair number, and it is what the 0.4 bpw of Huffman coding versus a fixed-rate code
  buys once rotation and GPTQ are held equal.
* Against weaker baselines the gap is larger, but those comparisons are not claims about the best alternative:
  * **vs our unrotated GPTQ proxy of Taalas' 3/6-bit scheme (3.76 bpw; the scheme itself is not public):** ECSQ matches its
    quality at ~2.75 bpw (2.74-2.78), i.e. ~27 % fewer bits. The proxy has no Hadamard rotation, and fixed-rate INT3 g64 +
    Had + GPTQ (3.30 bpw) already beats it on all three models (ppl 15.11 vs 15.45, 13.71 vs 14.36, 10.25 vs 10.50), so most
    of that gap is rotation, not entropy coding.
  * **vs NVFP4 with round-to-nearest (RTN, 4.5 bpw):** ECSQ matches its quality at ~3.17 bpw (3.16-3.21; on C4 at 0.5B ~3.37
    because GPTQ was calibrated on WikiText). NVFP4 with rotation + GPTQ (MR-GPTQ) was not measured, and INT4 per-row + Had +
    GPTQ (4.02 bpw) already beats NVFP4 RTN at lower bpw.
* Entropy coding adds **0.33-0.41 bpw** of savings at 3-bit quality and makes 2.25-2.75 bpw usable (fixed-rate INT2 g64 +Had
  +GPTQ: ppl 48.8 at 2.28 bpw vs ECSQ 21.0 at 2.27).
* GPTQ is the most important ingredient; Hadamard matters a lot on SmolLM2 and, on Qwen, is needed unless the code alphabet is
  allowed to grow to ~120 symbols.
* Decoder: per-tensor canonical Huffman, <= 44-53 symbols used, max code length 12 (10 costs < 0.01 bpw).
* **All numbers are block-linear bpw.** The embedding / LM head are 8-bit RTN in every row: for Llama-3.1-8B that is block
  linears 2.78 bpw but about **3.46 bpw all-in** (ROM bits / parameters, including 8-bit embedding / LM head and bf16 norms).
* **Scale check (Qwen2.5-1.5B, broad C4+WikiText calibration): holds.** 3/6-mix quality at 2.70-2.74 bpw, NVFP4 RTN at
  3.17-3.21 bpw, INT3 g64 + Had + GPTQ at 2.84-2.91 bpw, on both WikiText-2 and C4 (the C4 gap seen at 0.5B was calibration
  bias). See the last section.
* Open items (3/6 mix + Had, MR-GPTQ FP4, seeds, A8/KV8, LM-head ECSQ, downstream tasks, 8B) are listed at the end.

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
* TODO: 3/6 mix **with** Hadamard + GPTQ (the current proxy has no rotation), to see how much of the 27 % survives.
* TODO: MR-GPTQ NVFP4 / MXFP4 (rotation + GPTQ) baselines, and QTIP / QuIP# at matched bpw.
* TODO: seeds (>= 3; differences below ~0.1 ppl are noise today) and in-domain calibration controls at 0.5B / 360M.
* TODO: activation / KV quantisation: weight-ECSQ + static int8 activations + int8 KV cache at >= 1.5B (the hardware
  arithmetic; all results here use bf16 activations).
* TODO: ECSQ for the embedding / LM head (kept at 8 bits here, which makes the 8B 3.46 bpw all-in).
* TODO: downstream tasks (lm-eval zero-shot), not only perplexity.
* TODO: Llama-3.x 1B / 3B and the 8B itself (the 8B claim is an extrapolation; Llama-3.1-8B quantizes worse than Llama-2).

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
