## Lane synthesis (MEASURED, Yosys generic gates -> transistors)

Huffman test distribution: entropy 2.978 b, canonical Huffman (lmax 12) mean 3.059 b.

| variant | params | gates | transistors | of which FF | weights/clk | tr per (weight/clk) |
|---|---|---|---|---|---|---|
| nvfp4 | W=1, share3x=True | 1,029 | 8,230 | 1,800 | 1 | 8,230 |
| nvfp4 | W=4, share3x=True | 1,640 | 11,818 | 1,800 | 4 | 2,954 |
| nvfp4 | W=16, share3x=True | 4,067 | 25,624 | 1,320 | 16 | 1,602 |
| nvfp4_no_share3x | W=16, share3x=False | 4,376 | 28,130 | 1,320 | 16 | 1,758 |
| x3_pre | W=16 | 512 | 3,306 | 0 | 16 | 207 |
| huffdec_l8 | lmax=8, F=8 | 235 | 2,210 | 762 | 1 | 2,210 |
| huffdec_l12 | lmax=12, F=16 | 452 | 4,130 | 1,276 | 1 | 4,130 |
| huffdec_l16 | lmax=16, F=16 | 564 | 4,950 | 1,276 | 1 | 4,950 |
| ecsq | W=1, lmax=12, F=16 | 1,214 | 9,992 | 2,116 | 1 | 9,992 |
| ecsq | W=4, lmax=12, F=16 | 3,950 | 31,568 | 5,944 | 4 | 7,892 |
| ecsq | W=16, lmax=12, F=16 | 14,309 | 114,052 | 21,256 | 16 | 7,128 |
| sq6 | W=1, qbits=6 | 735 | 5,450 | 840 | 1 | 5,450 |
| sq6 | W=4, qbits=6 | 2,169 | 14,708 | 840 | 4 | 3,677 |
| sq6 | W=16, qbits=6 | 7,130 | 46,672 | 840 | 16 | 2,917 |
| sq4 | W=16, qbits=4 | 4,839 | 32,032 | 840 | 16 | 2,002 |
| mac_int8 | W=1, qbits=8 | 1,017 | 7,406 | 960 | 1 | 7,406 |
| mac_int8 | W=4, qbits=8 | 2,838 | 19,080 | 960 | 4 | 4,770 |
| mac_int8 | W=16, qbits=8 | 9,745 | 63,898 | 960 | 16 | 3,994 |
| vq_pre_b4 | b=4, P=1 | 1,536 | 10,356 | 0 | 2 | 5,178 |
| vq_b4 | b=4, P=1, W=2 | 499 | 4,600 | 840 | 2 | 2,300 |
| vq_b4 | b=4, P=2, W=4 | 871 | 7,880 | 840 | 4 | 1,970 |
| vq_b4 | b=4, P=8, W=16 | 3,214 | 27,822 | 840 | 16 | 1,739 |
| vq_pre_b6 | b=6, P=1 | 3,613 | 24,064 | 0 | 2 | 12,032 |
| vq_b6 | b=6, P=1, W=2 | 1,612 | 13,488 | 840 | 2 | 6,744 |
| vq_b6 | b=6, P=2, W=4 | 3,066 | 25,490 | 840 | 4 | 6,372 |
| vq_b6 | b=6, P=8, W=16 | 12,190 | 98,618 | 840 | 16 | 6,164 |
| vq_pre_b8 | b=8, P=1 | 9,983 | 65,190 | 0 | 2 | 32,595 |
| vq_b8 | b=8, P=1, W=2 | 7,284 | 50,234 | 840 | 2 | 25,117 |
| vq_b8 | b=8, P=2, W=4 | 14,371 | 99,014 | 840 | 4 | 24,754 |
| vq_b8 | b=8, P=8, W=16 | 57,678 | 395,726 | 840 | 16 | 24,733 |
| ecsq_booth | W=1, lmax=12, F=16 | 916 | 7,896 | 2,116 | 1 | 7,896 |
| ecsq_booth | W=4, lmax=12, F=16 | 3,271 | 27,066 | 5,944 | 4 | 6,766 |
| ecsq_booth | W=16, lmax=12, F=16 | 12,838 | 104,586 | 21,256 | 16 | 6,537 |
| sq6_booth | W=1, qbits=6 | 466 | 3,712 | 840 | 1 | 3,712 |
| sq6_booth | W=4, qbits=6 | 1,539 | 10,540 | 840 | 4 | 2,635 |
| sq6_booth | W=16, qbits=6 | 5,840 | 38,378 | 840 | 16 | 2,399 |
| mac_int8_booth | W=1, qbits=8 | 547 | 4,302 | 960 | 1 | 4,302 |
| mac_int8_booth | W=4, qbits=8 | 1,798 | 12,348 | 960 | 4 | 3,087 |
| mac_int8_booth | W=16, qbits=8 | 6,821 | 44,948 | 960 | 16 | 2,809 |

### Canonical Huffman overhead over entropy (Laplacian q in [-31,31], MODELED)

| entropy b | p(q=0) | lmax 8 | lmax 10 | lmax 12 | lmax 16 |
|---|---|---|---|---|---|
| 1.49 | 0.68 | +0.369 | +0.171 | +0.138 | +0.131 |
| 1.98 | 0.55 | +0.386 | +0.114 | +0.068 | +0.051 |
| 2.34 | 0.46 | +0.424 | +0.095 | +0.053 | +0.048 |
| 2.63 | 0.39 | +0.358 | +0.122 | +0.059 | +0.046 |
| 2.98 | 0.32 | +0.302 | +0.122 | +0.081 | +0.069 |

## ROM cell model (MODELED)

Calibration check: sky130_binary_gu=3.09, sky130_ternary_vs_ankhdjet=0.32, ankhdjet_cell_gu=14.13, ankhdjet_model_gu=14.15, ankhdjet_macro_factor=1.18, ankhdjet_with_samplers=1.66, bitrom_kb_gu_per_bit=4.47, bitrom_kB_gu_per_bit=0.56, asscc24_gu_per_bit=4.83, jssc23_gu_per_bit=5.58

6T SRAM bitcell in GU: N4 14.7, N6 11.8, N7 11.8, 12nm 10.8, 16nm 12.8, 28nm 11.4, 40nm 12.3, 65nm 11.6, 130nm 12.8

| node | GU (1e-3 um2) | binary opt | binary sky130_1l | binary sky130_2l | binary central | binary pess | onehot3 opt | onehot3 sky130_1l | onehot3 sky130_2l | onehot3 central | onehot3 pess | 6T SRAM array |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| N4 | 1.43 | 0.0031 | 0.0054 | 0.0054 | 0.0107 | 0.0268 | 0.0018 | 0.0073 | 0.0046 | 0.0075 | 0.0231 | 0.0336 |
| N6 | 2.28 | 0.0050 | 0.0086 | 0.0086 | 0.0171 | 0.0428 | 0.0028 | 0.0116 | 0.0074 | 0.0120 | 0.0370 | 0.0432 |
| N7 | 2.28 | 0.0050 | 0.0086 | 0.0086 | 0.0171 | 0.0428 | 0.0028 | 0.0116 | 0.0074 | 0.0120 | 0.0370 | 0.0432 |
| 12nm | 5.76 | 0.0127 | 0.0216 | 0.0216 | 0.0432 | 0.1082 | 0.0071 | 0.0294 | 0.0186 | 0.0304 | 0.0933 | 0.0992 |
| 16nm | 5.76 | 0.0127 | 0.0216 | 0.0216 | 0.0432 | 0.1082 | 0.0071 | 0.0294 | 0.0186 | 0.0304 | 0.0933 | 0.1184 |
| 28nm | 10.53 | 0.0232 | 0.0395 | 0.0395 | 0.0790 | 0.1979 | 0.0130 | 0.0538 | 0.0341 | 0.0555 | 0.1707 | 0.1920 |
| 40nm | 19.44 | 0.0428 | 0.0729 | 0.0729 | 0.1458 | 0.3653 | 0.0312 | 0.0993 | 0.0629 | 0.1025 | 0.3150 | 0.3840 |
| 65nm | 45.00 | 0.0990 | 0.1687 | 0.1687 | 0.3375 | 0.8456 | 0.0722 | 0.2299 | 0.1455 | 0.2373 | 0.7293 | 0.8320 |
| 130nm | 156.40 | 0.3441 | 0.5865 | 0.5865 | 1.1730 | 2.9389 | 0.3081 | 0.7991 | 0.5059 | 0.8248 | 2.5347 | 3.2000 |

Values are um^2 per stored bit including macro periphery. One-hot vs binary, GU per bit incl. periphery (N6):

| cell | select lines | opt GU/bit | sky130_1l GU/bit | sky130_2l GU/bit | central GU/bit | pess GU/bit |
|---|---|---|---|---|---|---|
| binary | 1 | 2.20 | 3.75 | 3.75 | 7.50 | 18.79 |
| one-hot b=2 | 3 | 1.19 | 3.82 | 2.88 | 5.18 | 14.44 |
| one-hot b=3 | 7 | 1.24 | 5.11 | 3.23 | 5.27 | 16.21 |
| one-hot b=4 | 15 | 1.59 | 7.68 | 4.39 | 6.69 | 22.02 |
| one-hot b=5 | 31 | 2.34 | 12.29 | 6.67 | 9.73 | 33.40 |
| one-hot b=6 | 63 | 3.73 | 20.49 | 10.80 | 15.40 | 54.14 |

`central` is the primary corner; `opt`, `sky130_1l`, `sky130_2l` are optimistic sensitivities and `pess` a pessimistic one (they are not equally likely: see Section 5).

## Taalas HC1 consistency check (Llama 3.1 8B, N6, 17k tok/s, single die up to reticle)

Prediction of the HC1 configuration (3.6 bpw everywhere, 17,000 tok/s single stream, KV in on-die SRAM) for every ROM corner, over the unknown context (1K-8K) and KV precision (8/16 b). Real HC1: ~815 mm2, ~53B transistors (press-level). 'flat' = the old model with a flat periphery factor (no throughput term). 815 inside = the real area lies inside the predicted range, i.e. the corner is consistent with the anchor. Our consumer design runs at 150 tok/s with KV in LPDDR; HC1 numbers are 17,000 tok/s and unknown KV location/context, and there is no measured power for either.

| corner | role | range mm2 (readout term) | range mm2 (flat periphery) | 815 inside | closest to 815 (ctx/KV) |
|---|---|---|---|---|---|
| opt | optimistic sensitivity: physical floor, predicts HC1 far below 815 mm2 | 216-605 | 199-588 | **NO** | 605 (8192/16b) |
| central | primary (default); consistent with the Taalas HC1 anchor under assumed 4K fp16 KV | 617-1034 | 587-1003 | yes | 800 (4096/16b) |
| pess | pessimistic sensitivity: Ankhdjet as-built academic cell | 1477-1920 | 1437-1880 | **NO** | 1477 (1024/8b) |
| sky130_1l | optimistic sensitivity: SKY130 DRC-clean cell, 1 select-line layer; predicts HC1 at ~497 mm2 vs real 815 | 337-728 | 315-706 | **NO** | 728 (8192/16b) |
| sky130_2l | optimistic sensitivity: SKY130 cell, 2 line layers incl. an undrawn strap; predicts HC1 at ~497 mm2 vs real 815 | 337-728 | 315-706 | **NO** | 728 (8192/16b) |

Central corner detail, binary cell (area incl. throughput-dependent readout term; flat in brackets):

| ctx/KV | ROM mm2 | of which readout | KV mm2 | total mm2 (flat) | dies | Gtr | W (assumed model) | vs 815 |
|---|---|---|---|---|---|---|---|---|
| 1024/8b | 522 | 28 | 23 | 617 (587) | 1 | 32.9 | 86 | -24% |
| 1024/16b | 522 | 28 | 46 | 644 (613) | 1 | 36.2 | 87 | -21% |
| 2048/8b | 522 | 28 | 46 | 644 (613) | 1 | 36.2 | 88 | -21% |
| 2048/16b | 522 | 28 | 93 | 696 (665) | 1 | 42.7 | 91 | -15% |
| 4096/8b | 522 | 28 | 93 | 696 (665) | 1 | 42.7 | 92 | -15% |
| 4096/16b | 522 | 28 | 186 | 800 (769) | 1 | 55.7 | 99 | -2% |
| 8192/8b | 522 | 28 | 186 | 800 (769) | 1 | 55.7 | 100 | -2% |
| 8192/16b | 522 | 28 | 371 | 1034 (1003) | 2 | 83.0 | 96 | +27% |

One-hot cells at the central corner (3.6 bpw: 3-bit cells; 4.0 bpw: the 4-bit one-hot cell per weight of the CEO's description):

| cell | bpw | ctx/KV | ROM mm2 | KV mm2 | total mm2 | dies | Gtr total | Gtr ROM/SRAM/logic |
|---|---|---|---|---|---|---|---|---|
| onehot3 | 3.6 | 1024/16b | 371 | 46 | 477 | 1 | 16.9 | 9.6/6.4/0.8 |
| onehot3 | 3.6 | 2048/16b | 371 | 93 | 529 | 1 | 23.4 | 9.6/12.9/0.9 |
| onehot3 | 3.6 | 4096/16b | 371 | 186 | 634 | 1 | 36.4 | 9.6/25.8/1.0 |
| onehot3 | 3.6 | 4096/8b | 371 | 93 | 529 | 1 | 23.4 | 9.6/12.9/0.9 |
| onehot3 | 3.6 | 8192/16b | 371 | 371 | 842 | 1 | 62.5 | 9.6/51.5/1.3 |
| onehot4 | 4.0 | 1024/16b | 521 | 46 | 642 | 1 | 15.3 | 8.0/6.4/0.8 |
| onehot4 | 4.0 | 2048/16b | 521 | 93 | 694 | 1 | 21.8 | 8.0/12.9/0.9 |
| onehot4 | 4.0 | 4096/16b | 521 | 186 | 798 | 1 | 34.8 | 8.0/25.8/1.0 |
| onehot4 | 4.0 | 4096/8b | 521 | 93 | 694 | 1 | 21.8 | 8.0/12.9/0.9 |
| onehot4 | 4.0 | 8192/16b | 521 | 371 | 1032 | 2 | 62.1 | 8.0/51.5/2.6 |

Effective ROM area per bit (incl. readout term) if the die is exactly 815 mm2 (central compute/misc/IO, KV SRAM as listed):

| ctx/KV | KV mm2 | ROM budget mm2 | um2/bit @3.6 bpw | GU/bit | GU per 4-bit cell |
|---|---|---|---|---|---|
| 1024/16b | 46 | 678 | 0.0235 | 10.3 | 41.1 |
| 2048/16b | 93 | 631 | 0.0218 | 9.6 | 38.3 |
| 4096/16b | 186 | 536 | 0.0185 | 8.1 | 32.5 |
| 8192/16b | 371 | 323 | 0.0112 | 4.9 | 19.6 |
| 4096/8b | 93 | 631 | 0.0218 | 9.6 | 38.3 |

## Matched-quality scenarios

Every comparison below is between formats of EQUAL perplexity, using the measured bits-to-match numbers from research/quant (`results.json`, `results_1p5b.json`; `research/review/interp.py` re-derives them): ECSQ + Had + GPTQ needs 2.74-2.78 bpw for 3/6-mix quality, 3.16-3.21 bpw for NVFP4-RTN quality and 2.89-2.91 bpw for INT3 g64 + Had + GPTQ quality (block linears, including scales and code tables). Embedding / LM head are 8-bit in every row (all-in bpw column). Consumer configuration: 150 tok/s single stream, KV in LPDDR5X int8, 4K context, max die 858 mm2, 100k units; '$ no NRE' = silicon + package + DRAM, '+mask NRE' adds $12M/volume (N6) or $4.5M/volume (28nm), '+mask+eng NRE' adds the ASSUMED engineering NRE ($30M N6, $8M 28nm, nodes.py). Power/energy use ASSUMED constants (no measured power).

### Llama-3.2-1B @ N6: 3/6-mix quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Taalas-style 3/6 mix g64 + GPTQ, no rotation (our proxy) | 3.76 | 4.66 | 121 | 99 | 0.02 | 23 | 1 | 37 | 157 | 457 | 1.5 | 0.010 |
| INT3 g64 + Had + GPTQ (fixed rate; better quality than the target) | 3.30 | 4.30 | 113 | 91 | 0.02 | 22 | 1 | 35 | 155 | 455 | 1.5 | 0.010 |
| ECSQ + Had + GPTQ (entropy coded; 2.74-2.78, 2.78 used) | 2.78 | 3.89 | 103 | 82 | 0.05 | 21 | 1 | 33 | 153 | 453 | 1.4 | 0.009 |

ECSQ vs the first row (a different format at the same quality): area -15%; vs the INT3/INT4 +Had row: -8%.

### Llama-3.2-1B @ N6: NVFP4-RTN quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVFP4 RTN | 4.50 | 5.24 | 135 | 111 | 0.02 | 24 | 1 | 41 | 161 | 461 | 1.6 | 0.011 |
| INT4 per-row + Had + GPTQ (fixed rate; better quality than the target) | 4.02 | 4.87 | 126 | 103 | 0.02 | 23 | 1 | 38 | 158 | 458 | 1.5 | 0.010 |
| ECSQ + Had + GPTQ (3.16-3.21, 3.17 used) | 3.17 | 4.20 | 110 | 89 | 0.05 | 22 | 1 | 35 | 155 | 455 | 1.5 | 0.010 |

ECSQ vs the first row (a different format at the same quality): area -18%; vs the INT3/INT4 +Had row: -12%.

### Llama-3.2-1B @ N6: INT3 g64 + Had + GPTQ quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INT3 g64 + Had + GPTQ | 3.30 | 4.30 | 113 | 91 | 0.02 | 22 | 1 | 35 | 155 | 455 | 1.5 | 0.010 |
| ECSQ + Had + GPTQ (2.89-2.91, 2.89 used) | 2.89 | 3.98 | 105 | 84 | 0.05 | 21 | 1 | 33 | 153 | 453 | 1.4 | 0.009 |

ECSQ vs INT3 g64 + Had + GPTQ at equal quality: area -7%.

### Llama-3.2-1B @ 28nm: 3/6-mix quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Taalas-style 3/6 mix g64 + GPTQ, no rotation (our proxy) | 3.76 | 4.66 | 518 | 455 | 0.11 | 63 | 1 | 67 | 82 | 162 | 3.8 | 0.025 |
| INT3 g64 + Had + GPTQ (fixed rate; better quality than the target) | 3.30 | 4.30 | 479 | 420 | 0.11 | 59 | 1 | 62 | 77 | 157 | 3.6 | 0.024 |
| ECSQ + Had + GPTQ (entropy coded; 2.74-2.78, 2.78 used) | 2.78 | 3.89 | 435 | 380 | 0.25 | 55 | 1 | 56 | 71 | 151 | 3.4 | 0.022 |

ECSQ vs the first row (a different format at the same quality): area -16%; vs the INT3/INT4 +Had row: -9%.

### Llama-3.2-1B @ 28nm: NVFP4-RTN quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVFP4 RTN | 4.50 | 5.24 | 580 | 512 | 0.08 | 68 | 1 | 77 | 92 | 172 | 4.2 | 0.028 |
| INT4 per-row + Had + GPTQ (fixed rate; better quality than the target) | 4.02 | 4.87 | 540 | 475 | 0.09 | 65 | 1 | 71 | 86 | 166 | 3.9 | 0.026 |
| ECSQ + Had + GPTQ (3.16-3.21, 3.17 used) | 3.17 | 4.20 | 468 | 410 | 0.25 | 58 | 1 | 60 | 75 | 155 | 3.5 | 0.024 |

ECSQ vs the first row (a different format at the same quality): area -19%; vs the INT3/INT4 +Had row: -13%.

### Llama-3.2-1B @ 28nm: INT3 g64 + Had + GPTQ quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INT3 g64 + Had + GPTQ | 3.30 | 4.30 | 479 | 420 | 0.11 | 59 | 1 | 62 | 77 | 157 | 3.6 | 0.024 |
| ECSQ + Had + GPTQ (2.89-2.91, 2.89 used) | 2.89 | 3.98 | 444 | 388 | 0.25 | 56 | 1 | 57 | 72 | 152 | 3.4 | 0.023 |

ECSQ vs INT3 g64 + Had + GPTQ at equal quality: area -7%.

### Llama-3.2-3B @ N6: 3/6-mix quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Taalas-style 3/6 mix g64 + GPTQ, no rotation (our proxy) | 3.76 | 4.28 | 272 | 235 | 0.06 | 36 | 1 | 80 | 200 | 500 | 3.5 | 0.023 |
| INT3 g64 + Had + GPTQ (fixed rate; better quality than the target) | 3.30 | 3.88 | 247 | 213 | 0.06 | 34 | 1 | 72 | 192 | 492 | 3.3 | 0.022 |
| ECSQ + Had + GPTQ (entropy coded; 2.74-2.78, 2.78 used) | 2.78 | 3.42 | 220 | 188 | 0.13 | 32 | 1 | 64 | 184 | 484 | 3.1 | 0.021 |

ECSQ vs the first row (a different format at the same quality): area -19%; vs the INT3/INT4 +Had row: -11%.

### Llama-3.2-3B @ N6: NVFP4-RTN quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVFP4 RTN | 4.50 | 4.93 | 311 | 271 | 0.04 | 40 | 1 | 93 | 213 | 513 | 3.7 | 0.025 |
| INT4 per-row + Had + GPTQ (fixed rate; better quality than the target) | 4.02 | 4.51 | 285 | 248 | 0.05 | 38 | 1 | 84 | 204 | 504 | 3.5 | 0.024 |
| ECSQ + Had + GPTQ (3.16-3.21, 3.17 used) | 3.17 | 3.76 | 240 | 207 | 0.13 | 33 | 1 | 70 | 190 | 490 | 3.3 | 0.022 |

ECSQ vs the first row (a different format at the same quality): area -23%; vs the INT3/INT4 +Had row: -16%.

### Llama-3.2-3B @ N6: INT3 g64 + Had + GPTQ quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INT3 g64 + Had + GPTQ | 3.30 | 3.88 | 247 | 213 | 0.06 | 34 | 1 | 72 | 192 | 492 | 3.3 | 0.022 |
| ECSQ + Had + GPTQ (2.89-2.91, 2.89 used) | 2.89 | 3.52 | 226 | 193 | 0.13 | 32 | 1 | 65 | 185 | 485 | 3.2 | 0.021 |

ECSQ vs INT3 g64 + Had + GPTQ at equal quality: area -9%.

### Llama-3.2-3B @ 28nm: 3/6-mix quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Taalas-style 3/6 mix g64 + GPTQ, no rotation (our proxy) | 3.76 | 4.28 | 1230 | 1086 | 0.56 | 143 | 2 | 165 | 195 | 299 | 9.4 | 0.062 |
| INT3 g64 + Had + GPTQ (fixed rate; better quality than the target) | 3.30 | 3.88 | 1117 | 984 | 0.56 | 133 | 2 | 147 | 177 | 281 | 8.7 | 0.058 |
| ECSQ + Had + GPTQ (entropy coded; 2.74-2.78, 2.78 used) | 2.78 | 3.42 | 991 | 868 | 1.33 | 121 | 2 | 128 | 158 | 262 | 8.1 | 0.054 |

ECSQ vs the first row (a different format at the same quality): area -19%; vs the INT3/INT4 +Had row: -11%.

### Llama-3.2-3B @ 28nm: NVFP4-RTN quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVFP4 RTN | 4.50 | 4.93 | 1411 | 1251 | 0.41 | 160 | 2 | 196 | 226 | 330 | 10.4 | 0.069 |
| INT4 per-row + Had + GPTQ (fixed rate; better quality than the target) | 4.02 | 4.51 | 1293 | 1144 | 0.49 | 149 | 2 | 175 | 205 | 309 | 9.7 | 0.065 |
| ECSQ + Had + GPTQ (3.16-3.21, 3.17 used) | 3.17 | 3.76 | 1086 | 955 | 1.33 | 130 | 2 | 142 | 172 | 276 | 8.6 | 0.057 |

ECSQ vs the first row (a different format at the same quality): area -23%; vs the INT3/INT4 +Had row: -16%.

### Llama-3.2-3B @ 28nm: INT3 g64 + Had + GPTQ quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INT3 g64 + Had + GPTQ | 3.30 | 3.88 | 1117 | 984 | 0.56 | 133 | 2 | 147 | 177 | 281 | 8.7 | 0.058 |
| ECSQ + Had + GPTQ (2.89-2.91, 2.89 used) | 2.89 | 3.52 | 1018 | 892 | 1.33 | 124 | 2 | 132 | 162 | 266 | 8.2 | 0.055 |

ECSQ vs INT3 g64 + Had + GPTQ at equal quality: area -9%.

### Llama-3.1-8B @ N6: 3/6-mix quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Taalas-style 3/6 mix g64 + GPTQ, no rotation (our proxy) | 3.76 | 4.32 | 665 | 593 | 0.12 | 72 | 1 | 266 | 386 | 686 | 6.2 | 0.041 |
| INT3 g64 + Had + GPTQ (fixed rate; better quality than the target) | 3.30 | 3.92 | 604 | 538 | 0.12 | 67 | 1 | 230 | 350 | 650 | 5.8 | 0.039 |
| ECSQ + Had + GPTQ (entropy coded; 2.74-2.78, 2.78 used) | 2.78 | 3.46 | 536 | 476 | 0.30 | 60 | 1 | 190 | 310 | 610 | 5.3 | 0.036 |

ECSQ vs the first row (a different format at the same quality): area -19%; vs the INT3/INT4 +Had row: -11%.

### Llama-3.1-8B @ N6: NVFP4-RTN quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVFP4 RTN | 4.50 | 4.96 | 762 | 681 | 0.09 | 81 | 1 | 335 | 455 | 755 | 6.9 | 0.046 |
| INT4 per-row + Had + GPTQ (fixed rate; better quality than the target) | 4.02 | 4.54 | 699 | 624 | 0.10 | 75 | 1 | 291 | 411 | 711 | 6.4 | 0.043 |
| ECSQ + Had + GPTQ (3.16-3.21, 3.17 used) | 3.17 | 3.80 | 587 | 522 | 0.30 | 65 | 1 | 220 | 340 | 640 | 5.7 | 0.038 |

ECSQ vs the first row (a different format at the same quality): area -23%; vs the INT3/INT4 +Had row: -16%.

### Llama-3.1-8B @ N6: INT3 g64 + Had + GPTQ quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INT3 g64 + Had + GPTQ | 3.30 | 3.92 | 604 | 538 | 0.12 | 67 | 1 | 230 | 350 | 650 | 5.8 | 0.039 |
| ECSQ + Had + GPTQ (2.89-2.91, 2.89 used) | 2.89 | 3.56 | 551 | 489 | 0.30 | 62 | 1 | 199 | 319 | 619 | 5.4 | 0.036 |

ECSQ vs INT3 g64 + Had + GPTQ at equal quality: area -9%.

### Llama-3.1-8B @ 28nm: 3/6-mix quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Taalas-style 3/6 mix g64 + GPTQ, no rotation (our proxy) | 3.76 | 4.32 | 3082 | 2737 | 2.43 | 343 | 4 | 439 | 499 | 651 | 20.9 | 0.140 |
| INT3 g64 + Had + GPTQ (fixed rate; better quality than the target) | 3.30 | 3.92 | 2803 | 2483 | 2.43 | 317 | 4 | 387 | 447 | 599 | 19.4 | 0.129 |
| ECSQ + Had + GPTQ (entropy coded; 2.74-2.78, 2.78 used) | 2.78 | 3.46 | 2492 | 2196 | 6.01 | 289 | 4 | 336 | 396 | 548 | 17.7 | 0.118 |

ECSQ vs the first row (a different format at the same quality): area -19%; vs the INT3/INT4 +Had row: -11%.

### Llama-3.1-8B @ 28nm: NVFP4-RTN quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVFP4 RTN | 4.50 | 4.96 | 3547 | 3145 | 2.17 | 401 | 5 | 494 | 569 | 745 | 24.0 | 0.160 |
| INT4 per-row + Had + GPTQ (fixed rate; better quality than the target) | 4.02 | 4.54 | 3239 | 2880 | 2.08 | 357 | 4 | 470 | 530 | 682 | 21.8 | 0.145 |
| ECSQ + Had + GPTQ (3.16-3.21, 3.17 used) | 3.17 | 3.80 | 2728 | 2411 | 6.01 | 311 | 4 | 375 | 435 | 587 | 19.0 | 0.127 |

ECSQ vs the first row (a different format at the same quality): area -23%; vs the INT3/INT4 +Had row: -16%.

### Llama-3.1-8B @ 28nm: INT3 g64 + Had + GPTQ quality

| format | block bpw | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| INT3 g64 + Had + GPTQ | 3.30 | 3.92 | 2803 | 2483 | 2.43 | 317 | 4 | 387 | 447 | 599 | 19.4 | 0.129 |
| ECSQ + Had + GPTQ (2.89-2.91, 2.89 used) | 2.89 | 3.56 | 2558 | 2257 | 6.01 | 295 | 4 | 345 | 405 | 557 | 18.1 | 0.121 |

ECSQ vs INT3 g64 + Had + GPTQ at equal quality: area -9%.

## ROM cell and corner sensitivity at 3/6-mix-matched quality (ECSQ 2.78 bpw, 8-bit embedding)

`central` is the primary corner. `sky130_*` and `opt` are optimistic sensitivities (the sky130 corners predict the HC1 configuration at ~497 mm2 under the old flat periphery against the real 815 mm2, Section 5), so their rows are lower bounds on area, not predictions; the b=2 one-hot rows additionally rely on an undrawn met3 strap. Never quote them as the headline.

### Llama-3.1-8B @ N6

| corner / cell | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| central binary | 3.46 | 536 | 476 | 0.30 | 60 | 1 | 190 | 310 | 610 | 5.3 | 0.036 |
| central onehot2 | 3.46 | 374 | 328 | 0.30 | 46 | 1 | 117 | 237 | 537 | 4.4 | 0.030 |
| central onehot3 | 3.46 | 381 | 334 | 0.30 | 46 | 1 | 119 | 239 | 539 | 4.5 | 0.030 |
| sky130_2l binary | 3.46 | 275 | 238 | 0.30 | 37 | 1 | 81 | 201 | 501 | 3.9 | 0.026 |
| sky130_2l onehot2 | 3.46 | 214 | 183 | 0.30 | 31 | 1 | 62 | 182 | 482 | 3.6 | 0.024 |
| sky130_2l onehot3 | 3.46 | 239 | 205 | 0.30 | 33 | 1 | 69 | 189 | 489 | 3.7 | 0.025 |
| sky130_1l binary | 3.46 | 275 | 238 | 0.30 | 37 | 1 | 81 | 201 | 501 | 3.9 | 0.026 |
| sky130_1l onehot2 | 3.46 | 280 | 242 | 0.30 | 37 | 1 | 82 | 202 | 502 | 3.9 | 0.026 |
| sky130_1l onehot3 | 3.46 | 370 | 324 | 0.30 | 45 | 1 | 115 | 235 | 535 | 4.4 | 0.029 |
| opt binary | 3.46 | 167 | 140 | 0.23 | 27 | 1 | 49 | 169 | 469 | 3.3 | 0.022 |
| opt onehot2 | 3.46 | 96 | 75 | 0.23 | 20 | 1 | 31 | 151 | 451 | 2.9 | 0.019 |
| opt onehot3 | 3.46 | 99 | 78 | 0.23 | 21 | 1 | 32 | 152 | 452 | 2.9 | 0.019 |
| pess binary | 3.46 | 1337 | 1192 | 0.90 | 145 | 2 | 540 | 780 | 1,170 | 9.8 | 0.066 |
| pess onehot2 | 3.46 | 1034 | 916 | 0.90 | 117 | 2 | 362 | 602 | 992 | 8.3 | 0.055 |
| pess onehot3 | 3.46 | 1157 | 1028 | 0.90 | 128 | 2 | 428 | 668 | 1,058 | 8.9 | 0.059 |

### Llama-3.1-8B @ 28nm

| corner / cell | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| central binary | 3.46 | 2492 | 2196 | 6.01 | 289 | 4 | 336 | 396 | 548 | 17.7 | 0.118 |
| central onehot2 | 3.46 | 1705 | 1516 | 3.00 | 186 | 2 | 251 | 281 | 385 | 12.8 | 0.085 |
| central onehot3 | 3.46 | 1755 | 1544 | 4.51 | 206 | 3 | 233 | 278 | 406 | 13.4 | 0.090 |
| sky130_2l binary | 3.46 | 1246 | 1098 | 3.00 | 145 | 2 | 168 | 198 | 302 | 10.3 | 0.069 |
| sky130_2l onehot2 | 3.46 | 966 | 844 | 3.00 | 119 | 2 | 125 | 155 | 259 | 8.9 | 0.059 |
| sky130_2l onehot3 | 3.46 | 1080 | 947 | 3.00 | 129 | 2 | 141 | 171 | 275 | 9.5 | 0.063 |
| sky130_1l binary | 3.46 | 1246 | 1098 | 3.00 | 145 | 2 | 168 | 198 | 302 | 10.3 | 0.069 |
| sky130_1l onehot2 | 3.46 | 1268 | 1119 | 3.00 | 147 | 2 | 172 | 202 | 306 | 10.5 | 0.070 |
| sky130_1l onehot3 | 3.46 | 1684 | 1496 | 3.00 | 184 | 2 | 250 | 280 | 384 | 12.6 | 0.084 |
| opt binary | 3.46 | 727 | 644 | 1.13 | 82 | 1 | 102 | 117 | 197 | 7.2 | 0.048 |
| opt onehot2 | 3.46 | 401 | 348 | 1.13 | 52 | 1 | 52 | 67 | 147 | 5.4 | 0.036 |
| opt onehot3 | 3.46 | 417 | 362 | 1.13 | 54 | 1 | 54 | 69 | 149 | 5.5 | 0.037 |
| pess binary | 3.46 | 6231 | 5503 | 20.28 | 707 | 9 | 881 | 1,016 | 1,288 | 39.5 | 0.263 |
| pess onehot2 | 3.46 | 4771 | 4230 | 13.52 | 528 | 6 | 691 | 781 | 981 | 30.5 | 0.203 |
| pess onehot3 | 3.46 | 5359 | 4746 | 15.77 | 597 | 7 | 772 | 877 | 1,101 | 34.0 | 0.227 |

### Llama-3.2-1B @ N6

| corner / cell | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| central binary | 3.89 | 103 | 82 | 0.05 | 21 | 1 | 33 | 153 | 453 | 1.4 | 0.009 |
| central onehot2 | 3.89 | 75 | 57 | 0.05 | 18 | 1 | 27 | 147 | 447 | 1.3 | 0.008 |
| central onehot3 | 3.89 | 76 | 58 | 0.05 | 19 | 1 | 27 | 147 | 447 | 1.3 | 0.008 |
| sky130_2l binary | 3.89 | 58 | 41 | 0.05 | 17 | 1 | 23 | 143 | 443 | 1.2 | 0.008 |
| sky130_2l onehot2 | 3.89 | 48 | 32 | 0.05 | 16 | 1 | 21 | 141 | 441 | 1.1 | 0.007 |
| sky130_2l onehot3 | 3.89 | 52 | 35 | 0.05 | 16 | 1 | 22 | 142 | 442 | 1.1 | 0.008 |
| sky130_1l binary | 3.89 | 58 | 41 | 0.05 | 17 | 1 | 23 | 143 | 443 | 1.2 | 0.008 |
| sky130_1l onehot2 | 3.89 | 59 | 42 | 0.05 | 17 | 1 | 23 | 143 | 443 | 1.2 | 0.008 |
| sky130_1l onehot3 | 3.89 | 74 | 56 | 0.05 | 18 | 1 | 27 | 147 | 447 | 1.3 | 0.008 |
| opt binary | 3.89 | 39 | 24 | 0.04 | 15 | 1 | 19 | 139 | 439 | 1.1 | 0.007 |
| opt onehot2 | 3.89 | 27 | 13 | 0.04 | 14 | 1 | 17 | 137 | 437 | 1.0 | 0.007 |
| opt onehot3 | 3.89 | 28 | 14 | 0.04 | 14 | 1 | 17 | 137 | 437 | 1.0 | 0.007 |
| pess binary | 3.89 | 239 | 206 | 0.08 | 33 | 1 | 69 | 189 | 489 | 2.1 | 0.014 |
| pess onehot2 | 3.89 | 187 | 158 | 0.08 | 29 | 1 | 54 | 174 | 474 | 1.8 | 0.012 |
| pess onehot3 | 3.89 | 208 | 178 | 0.08 | 31 | 1 | 60 | 180 | 480 | 2.0 | 0.013 |

### Llama-3.2-1B @ 28nm

| corner / cell | all-in bpw | total mm2 | ROM | lanes+attn | PHY/IO/misc | dies | $ no NRE | +mask NRE | +mask+eng NRE | W | J/token |
|---|---|---|---|---|---|---|---|---|---|---|---|
| central binary | 3.89 | 435 | 380 | 0.25 | 55 | 1 | 56 | 71 | 151 | 3.4 | 0.022 |
| central onehot2 | 3.89 | 306 | 262 | 0.25 | 43 | 1 | 40 | 55 | 135 | 2.7 | 0.018 |
| central onehot3 | 3.89 | 311 | 267 | 0.25 | 44 | 1 | 41 | 56 | 136 | 2.7 | 0.018 |
| sky130_2l binary | 3.89 | 226 | 190 | 0.25 | 36 | 1 | 32 | 47 | 127 | 2.3 | 0.015 |
| sky130_2l onehot2 | 3.89 | 178 | 146 | 0.25 | 32 | 1 | 27 | 42 | 122 | 2.0 | 0.013 |
| sky130_2l onehot3 | 3.89 | 198 | 164 | 0.25 | 34 | 1 | 29 | 44 | 124 | 2.1 | 0.014 |
| sky130_1l binary | 3.89 | 226 | 190 | 0.25 | 36 | 1 | 32 | 47 | 127 | 2.3 | 0.015 |
| sky130_1l onehot2 | 3.89 | 230 | 193 | 0.25 | 37 | 1 | 32 | 47 | 127 | 2.3 | 0.015 |
| sky130_1l onehot3 | 3.89 | 302 | 259 | 0.25 | 43 | 1 | 40 | 55 | 135 | 2.7 | 0.018 |
| opt binary | 3.89 | 140 | 111 | 0.19 | 28 | 1 | 24 | 39 | 119 | 1.8 | 0.012 |
| opt onehot2 | 3.89 | 84 | 60 | 0.19 | 23 | 1 | 19 | 34 | 114 | 1.5 | 0.010 |
| opt onehot3 | 3.89 | 86 | 63 | 0.19 | 23 | 1 | 19 | 34 | 114 | 1.5 | 0.010 |
| pess binary | 3.89 | 1082 | 951 | 0.76 | 130 | 2 | 142 | 172 | 276 | 7.1 | 0.048 |
| pess onehot2 | 3.89 | 822 | 731 | 0.38 | 90 | 1 | 120 | 135 | 215 | 5.3 | 0.036 |
| pess onehot3 | 3.89 | 938 | 820 | 0.76 | 117 | 2 | 121 | 151 | 255 | 6.4 | 0.043 |

## Unit cost vs volume (3/6-mix-matched ECSQ 2.78 bpw, central binary, 150 tok/s, LPDDR int8 KV 4K)

Unit cost = silicon + package + DRAM ('no NRE') + mask NRE/volume + engineering NRE/volume. The engineering NRE (design, verification, IP licences, bring-up) is an ASSUMPTION (nodes.py `eng_nre_usd`; override with `--eng-nre`), chosen for a simple regular streaming chip, far below full-SoC figures. Mask-set costs are analyst estimates (nodes.py). Per-model masks are charged once; metal-only weight programming is not assumed.

| model | node | format | mm2 | dies | $ no NRE | 10k: +mask / +mask+eng | 100k: +mask / +mask+eng | 1M: +mask / +mask+eng |
|---|---|---|---|---|---|---|---|---|
| Llama-3.2-1B | N6 | ECSQ 2.78 | 103 | 1 | 33 | 1,233 / 4,233 | 153 / 453 | 45 / 75 |
| Llama-3.2-1B | N6 | INT3 g64+Had 3.30 | 113 | 1 | 35 | 1,235 / 4,235 | 155 / 455 | 47 / 77 |
| Llama-3.2-1B | N6 | 3/6 mix 3.76 | 121 | 1 | 37 | 1,237 / 4,237 | 157 / 457 | 49 / 79 |
| Llama-3.2-1B | 28nm | ECSQ 2.78 | 435 | 1 | 56 | 206 / 1,006 | 71 / 151 | 58 / 66 |
| Llama-3.2-1B | 28nm | INT3 g64+Had 3.30 | 479 | 1 | 62 | 212 / 1,012 | 77 / 157 | 63 / 71 |
| Llama-3.2-1B | 28nm | 3/6 mix 3.76 | 518 | 1 | 67 | 217 / 1,017 | 82 / 162 | 69 / 77 |
| Llama-3.2-3B | N6 | ECSQ 2.78 | 220 | 1 | 64 | 1,264 / 4,264 | 184 / 484 | 76 / 106 |
| Llama-3.2-3B | N6 | INT3 g64+Had 3.30 | 247 | 1 | 72 | 1,272 / 4,272 | 192 / 492 | 84 / 114 |
| Llama-3.2-3B | N6 | 3/6 mix 3.76 | 272 | 1 | 80 | 1,280 / 4,280 | 200 / 500 | 92 / 122 |
| Llama-3.2-3B | 28nm | ECSQ 2.78 | 991 | 2 | 128 | 428 / 1,468 | 158 / 262 | 131 / 142 |
| Llama-3.2-3B | 28nm | INT3 g64+Had 3.30 | 1117 | 2 | 147 | 447 / 1,487 | 177 / 281 | 150 / 161 |
| Llama-3.2-3B | 28nm | 3/6 mix 3.76 | 1230 | 2 | 165 | 465 / 1,505 | 195 / 299 | 168 / 178 |
| Llama-3.1-8B | N6 | ECSQ 2.78 | 536 | 1 | 190 | 1,390 / 4,390 | 310 / 610 | 202 / 232 |
| Llama-3.1-8B | N6 | INT3 g64+Had 3.30 | 604 | 1 | 230 | 1,430 / 4,430 | 350 / 650 | 242 / 272 |
| Llama-3.1-8B | N6 | 3/6 mix 3.76 | 665 | 1 | 266 | 1,466 / 4,466 | 386 / 686 | 278 / 308 |
| Llama-3.1-8B | 28nm | ECSQ 2.78 | 2492 | 4 | 336 | 936 / 2,456 | 396 / 548 | 342 / 357 |
| Llama-3.1-8B | 28nm | INT3 g64+Had 3.30 | 2803 | 4 | 387 | 987 / 2,507 | 447 / 599 | 393 / 408 |
| Llama-3.1-8B | 28nm | 3/6 mix 3.76 | 3082 | 4 | 439 | 1,039 / 2,559 | 499 / 651 | 445 / 460 |

## Comparison with HC1 (all the caveats)

HC1 (press-level): ~815 mm2 at N6, ~53B transistors, 17,000 tok/s. Our rows differ: 150 vs 17,000 tok/s; KV in LPDDR (150 tok/s rows) or on-die SRAM (17k rows); context 4K (assumed for HC1, unknown); our lane/compute areas are untimed (Yosys gate counts, no P&R or timing); there is no measured power for HC1 and our power is a model with assumed constants. Same quality (3/6-mix) for ours; HC1's real quality is not public.

| design (8B, N6, central, 8-bit embed) | tok/s | KV | ctx | mm2 | dies | Gtr | W (model) | J/token |
|---|---|---|---|---|---|---|---|---|
| our ECSQ 2.78 | 150 | lpddr 8b | 4096 | 536 | 1 | 27.8 | 5 | 0.036 |
| our ECSQ 2.78 | 17,000 | sram 16b | 4096 | 797 | 1 | 55.9 | 89 | 0.005 |
| our 3/6-mix proxy 3.76 (sq lane) | 17,000 | sram 16b | 4096 | 936 | 2 | 62.5 | 93 | 0.005 |
| our ECSQ 2.78 | 17,000 | sram 8b | 4096 | 693 | 1 | 42.9 | 82 | 0.005 |
| Taalas HC1 (press) | 17,000 | unknown | unknown | ~815 | 1 | ~53 | n/a (press-level only) | n/a |

