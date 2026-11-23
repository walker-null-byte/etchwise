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

Calibration check: ankhdjet_cell_gu=14.13, ankhdjet_model_gu=14.15, ankhdjet_macro_factor=1.18, ankhdjet_with_samplers=1.66, bitrom_kb_gu_per_bit=4.47, bitrom_kB_gu_per_bit=0.56, asscc24_gu_per_bit=4.83, jssc23_gu_per_bit=5.58

6T SRAM bitcell in GU: N4 14.7, N6 11.8, N7 11.8, 12nm 10.8, 16nm 12.8, 28nm 11.4, 40nm 12.3, 65nm 11.6, 130nm 12.8

| node | GU (1e-3 um2) | binary opt | binary central | binary pess | onehot3 opt | onehot3 central | onehot3 pess | 6T SRAM array |
|---|---|---|---|---|---|---|---|---|
| N4 | 1.43 | 0.0031 | 0.0107 | 0.0268 | 0.0018 | 0.0075 | 0.0231 | 0.0336 |
| N6 | 2.28 | 0.0050 | 0.0171 | 0.0428 | 0.0028 | 0.0120 | 0.0370 | 0.0432 |
| N7 | 2.28 | 0.0050 | 0.0171 | 0.0428 | 0.0028 | 0.0120 | 0.0370 | 0.0432 |
| 12nm | 5.76 | 0.0127 | 0.0432 | 0.1082 | 0.0071 | 0.0304 | 0.0933 | 0.0992 |
| 16nm | 5.76 | 0.0127 | 0.0432 | 0.1082 | 0.0071 | 0.0304 | 0.0933 | 0.1184 |
| 28nm | 10.53 | 0.0232 | 0.0790 | 0.1979 | 0.0130 | 0.0555 | 0.1707 | 0.1920 |
| 40nm | 19.44 | 0.0428 | 0.1458 | 0.3653 | 0.0312 | 0.1025 | 0.3150 | 0.3840 |
| 65nm | 45.00 | 0.0990 | 0.3375 | 0.8456 | 0.0722 | 0.2373 | 0.7293 | 0.8320 |
| 130nm | 156.40 | 0.3441 | 1.1730 | 2.9389 | 0.3081 | 0.8248 | 2.5347 | 3.2000 |

Values are um^2 per stored bit including macro periphery. One-hot vs binary, GU per bit incl. periphery (N6):

| cell | select lines | opt GU/bit | central GU/bit | pess GU/bit |
|---|---|---|---|---|
| binary | 1 | 2.20 | 7.50 | 18.79 |
| one-hot b=2 | 3 | 1.19 | 5.18 | 14.44 |
| one-hot b=3 | 7 | 1.24 | 5.27 | 16.21 |
| one-hot b=4 | 15 | 1.59 | 6.69 | 22.02 |
| one-hot b=5 | 31 | 2.34 | 9.73 | 33.40 |
| one-hot b=6 | 63 | 3.73 | 15.40 | 54.14 |

## Taalas HC1 sanity check (Llama 3.1 8B, N6, 17k tok/s, single die up to reticle)

| cell | bpw | corner | ctx/KV | ROM mm2 | KV mm2 | compute mm2 | total mm2 | dies | Gtr total | Gtr ROM/SRAM/logic |
|---|---|---|---|---|---|---|---|---|---|---|
| binary | 3.6 | opt | 1024/16b | 145 | 46 | 9.6 | 225 | 1 | 36.0 | 28.9/6.4/0.6 |
| binary | 3.6 | opt | 2048/16b | 145 | 93 | 10.3 | 277 | 1 | 42.5 | 28.9/12.9/0.7 |
| binary | 3.6 | opt | 4096/16b | 145 | 186 | 11.8 | 381 | 1 | 55.4 | 28.9/25.8/0.8 |
| binary | 3.6 | opt | 4096/8b | 145 | 93 | 10.3 | 277 | 1 | 42.5 | 28.9/12.9/0.7 |
| binary | 3.6 | central | 1024/16b | 494 | 46 | 12.8 | 613 | 1 | 36.2 | 28.9/6.4/0.8 |
| binary | 3.6 | central | 2048/16b | 494 | 93 | 13.7 | 665 | 1 | 42.7 | 28.9/12.9/0.9 |
| binary | 3.6 | central | 4096/16b | 494 | 186 | 15.7 | 769 | 1 | 55.7 | 28.9/25.8/1.0 |
| binary | 3.6 | central | 4096/8b | 494 | 93 | 13.7 | 665 | 1 | 42.7 | 28.9/12.9/0.9 |
| binary | 3.6 | pess | 1024/16b | 1239 | 46 | 38.3 | 1464 | 2 | 37.8 | 28.9/6.4/2.5 |
| binary | 3.6 | pess | 2048/16b | 1239 | 93 | 41.2 | 1518 | 2 | 44.5 | 28.9/12.9/2.7 |
| binary | 3.6 | pess | 4096/16b | 1239 | 186 | 47.1 | 1627 | 2 | 57.7 | 28.9/25.8/3.1 |
| binary | 3.6 | pess | 4096/8b | 1239 | 93 | 41.2 | 1518 | 2 | 44.5 | 28.9/12.9/2.7 |
| onehot3 | 3.6 | opt | 1024/16b | 82 | 46 | 9.6 | 155 | 1 | 16.7 | 9.6/6.4/0.6 |
| onehot3 | 3.6 | opt | 2048/16b | 82 | 93 | 10.3 | 207 | 1 | 23.2 | 9.6/12.9/0.7 |
| onehot3 | 3.6 | opt | 4096/16b | 82 | 186 | 11.8 | 311 | 1 | 36.2 | 9.6/25.8/0.8 |
| onehot3 | 3.6 | opt | 4096/8b | 82 | 93 | 10.3 | 207 | 1 | 23.2 | 9.6/12.9/0.7 |
| onehot3 | 3.6 | central | 1024/16b | 348 | 46 | 12.8 | 451 | 1 | 16.9 | 9.6/6.4/0.8 |
| onehot3 | 3.6 | central | 2048/16b | 348 | 93 | 13.7 | 504 | 1 | 23.4 | 9.6/12.9/0.9 |
| onehot3 | 3.6 | central | 4096/16b | 348 | 186 | 15.7 | 608 | 1 | 36.4 | 9.6/25.8/1.0 |
| onehot3 | 3.6 | central | 4096/8b | 348 | 93 | 13.7 | 504 | 1 | 23.4 | 9.6/12.9/0.9 |
| onehot3 | 3.6 | pess | 1024/16b | 1068 | 46 | 38.3 | 1276 | 2 | 18.6 | 9.6/6.4/2.5 |
| onehot3 | 3.6 | pess | 2048/16b | 1068 | 93 | 41.2 | 1331 | 2 | 25.2 | 9.6/12.9/2.7 |
| onehot3 | 3.6 | pess | 4096/16b | 1068 | 186 | 47.1 | 1439 | 2 | 38.5 | 9.6/25.8/3.1 |
| onehot3 | 3.6 | pess | 4096/8b | 1068 | 93 | 41.2 | 1331 | 2 | 25.2 | 9.6/12.9/2.7 |
| onehot4 | 4.0 | opt | 1024/16b | 117 | 46 | 9.6 | 194 | 1 | 15.1 | 8.0/6.4/0.6 |
| onehot4 | 4.0 | opt | 2048/16b | 117 | 93 | 10.3 | 246 | 1 | 21.6 | 8.0/12.9/0.7 |
| onehot4 | 4.0 | opt | 4096/16b | 117 | 186 | 11.8 | 350 | 1 | 34.6 | 8.0/25.8/0.8 |
| onehot4 | 4.0 | opt | 4096/8b | 117 | 93 | 10.3 | 246 | 1 | 21.6 | 8.0/12.9/0.7 |
| onehot4 | 4.0 | central | 1024/16b | 490 | 46 | 12.8 | 608 | 1 | 15.3 | 8.0/6.4/0.8 |
| onehot4 | 4.0 | central | 2048/16b | 490 | 93 | 13.7 | 660 | 1 | 21.8 | 8.0/12.9/0.9 |
| onehot4 | 4.0 | central | 4096/16b | 490 | 186 | 15.7 | 764 | 1 | 34.8 | 8.0/25.8/1.0 |
| onehot4 | 4.0 | central | 4096/8b | 490 | 93 | 13.7 | 660 | 1 | 21.8 | 8.0/12.9/0.9 |
| onehot4 | 4.0 | pess | 1024/16b | 1613 | 46 | 57.4 | 1900 | 3 | 18.2 | 8.0/6.4/3.7 |
| onehot4 | 4.0 | pess | 2048/16b | 1613 | 93 | 61.8 | 1956 | 3 | 24.9 | 8.0/12.9/4.0 |
| onehot4 | 4.0 | pess | 4096/16b | 1613 | 186 | 70.7 | 2068 | 3 | 38.4 | 8.0/25.8/4.6 |
| onehot4 | 4.0 | pess | 4096/8b | 1613 | 93 | 61.8 | 1956 | 3 | 24.9 | 8.0/12.9/4.0 |

Implied ROM area per bit if the die is exactly 815 mm2 (central compute/misc/IO, KV SRAM as listed):

| ctx/KV | KV mm2 | ROM budget mm2 | um2/bit @3.6 bpw | GU/bit | GU per 4-bit cell |
|---|---|---|---|---|---|
| 1024/16b | 46 | 678 | 0.0235 | 10.3 | 41.1 |
| 2048/16b | 93 | 631 | 0.0218 | 9.6 | 38.3 |
| 4096/16b | 186 | 536 | 0.0185 | 8.1 | 32.5 |
| 8192/16b | 371 | 323 | 0.0112 | 4.9 | 19.6 |
| 4096/8b | 93 | 631 | 0.0218 | 9.6 | 38.3 |

## Area breakdown scenarios (central corner, binary cell, 8K context, int8 KV, max die 400 mm2, 100k units)

### Llama-3.2-1B @ N6

| scenario | total mm2 | ROM | KV SRAM | lanes+attn | other (PHY/IO/misc) | dies | max die | unit $ | KV GB/s |
|---|---|---|---|---|---|---|---|---|---|
| taalas-anchor 3.6b (6.6 tr/param x bits/4) | 175 | - | 51 | - | - | 1 | 175 | 167 | - |
| stream 4.5b nvfp4 150 t/s KV sram | 160 | 95 | 46 | 0.02 | 18 | 1 | 160 | 163 | - |
| stream 4.5b nvfp4 150 t/s KV lpddr | 117 | 95 | 0 | 0.02 | 22 | 1 | 117 | 156 | 20 |
| stream 4.5b nvfp4 17000 t/s KV sram | 162 | 95 | 46 | 2.28 | 18 | 1 | 162 | 164 | - |
| stream 3.6b sq 150 t/s KV sram | 139 | 76 | 46 | 0.03 | 16 | 1 | 139 | 158 | - |
| stream 3.6b sq 150 t/s KV lpddr | 97 | 76 | 0 | 0.03 | 20 | 1 | 97 | 151 | 20 |
| stream 3.6b sq 17000 t/s KV sram | 142 | 76 | 46 | 2.92 | 17 | 1 | 142 | 158 | - |
| stream 3.0b ecsq 150 t/s KV sram | 125 | 63 | 46 | 0.06 | 15 | 1 | 125 | 154 | - |
| stream 3.0b ecsq 150 t/s KV lpddr | 83 | 63 | 0 | 0.06 | 19 | 1 | 83 | 148 | 20 |
| stream 3.0b ecsq 17000 t/s KV sram | 132 | 63 | 46 | 6.27 | 16 | 1 | 132 | 156 | - |
| stream 2.5b ecsq 150 t/s KV sram | 113 | 53 | 46 | 0.06 | 14 | 1 | 113 | 151 | - |
| stream 2.5b ecsq 150 t/s KV lpddr | 71 | 53 | 0 | 0.06 | 18 | 1 | 71 | 146 | 20 |
| stream 2.5b ecsq 17000 t/s KV sram | 120 | 53 | 46 | 6.27 | 15 | 1 | 120 | 153 | - |
| stream 2.25b ecsq 150 t/s KV sram | 107 | 48 | 46 | 0.06 | 13 | 1 | 107 | 150 | - |
| stream 2.25b ecsq 150 t/s KV lpddr | 65 | 48 | 0 | 0.06 | 18 | 1 | 65 | 145 | 20 |
| stream 2.25b ecsq 17000 t/s KV sram | 114 | 48 | 46 | 6.27 | 14 | 1 | 114 | 152 | - |
| stream 2.5b ecsq 150 t/s KV lpddr, one-hot b=3 storage cells | 54 | 37 | 0 | 0.06 | 17 | 1 | 54 | 142 | 20 |

### Llama-3.2-1B @ 28nm

| scenario | total mm2 | ROM | KV SRAM | lanes+attn | other (PHY/IO/misc) | dies | max die | unit $ | KV GB/s |
|---|---|---|---|---|---|---|---|---|---|
| taalas-anchor 3.6b (6.6 tr/param x bits/4) | 848 | - | 227 | - | - | 3 | 311 | 147 | - |
| stream 4.5b nvfp4 150 t/s KV sram | 718 | 439 | 206 | 0.20 | 73 | 2 | 372 | 115 | - |
| stream 4.5b nvfp4 150 t/s KV lpddr | 518 | 439 | 0 | 0.20 | 78 | 2 | 263 | 101 | 20 (13/die) |
| stream 4.5b nvfp4 17000 t/s KV sram | 743 | 439 | 206 | 22.81 | 75 | 2 | 385 | 118 | - |
| stream 3.6b sq 150 t/s KV sram | 622 | 351 | 206 | 0.26 | 64 | 2 | 319 | 104 | - |
| stream 3.6b sq 150 t/s KV lpddr | 421 | 351 | 0 | 0.26 | 70 | 2 | 214 | 91 | 20 (13/die) |
| stream 3.6b sq 17000 t/s KV sram | 654 | 351 | 206 | 29.24 | 67 | 2 | 335 | 108 | - |
| stream 3.0b ecsq 150 t/s KV sram | 558 | 293 | 206 | 0.55 | 58 | 2 | 283 | 97 | - |
| stream 3.0b ecsq 150 t/s KV lpddr | 340 | 293 | 0 | 0.28 | 47 | 1 | 340 | 59 | 20 |
| stream 3.0b ecsq 17000 t/s KV sram | 626 | 293 | 206 | 62.68 | 64 | 2 | 317 | 104 | - |
| stream 2.5b ecsq 150 t/s KV sram | 504 | 244 | 206 | 0.55 | 53 | 2 | 253 | 91 | - |
| stream 2.5b ecsq 150 t/s KV lpddr | 286 | 244 | 0 | 0.28 | 42 | 1 | 286 | 53 | 20 |
| stream 2.5b ecsq 17000 t/s KV sram | 572 | 244 | 206 | 62.68 | 59 | 2 | 287 | 98 | - |
| stream 2.25b ecsq 150 t/s KV sram | 477 | 220 | 206 | 0.55 | 51 | 2 | 239 | 88 | - |
| stream 2.25b ecsq 150 t/s KV lpddr | 259 | 220 | 0 | 0.28 | 39 | 1 | 259 | 50 | 20 |
| stream 2.25b ecsq 17000 t/s KV sram | 545 | 220 | 206 | 62.68 | 57 | 2 | 273 | 95 | - |
| stream 2.5b ecsq 150 t/s KV lpddr, one-hot b=3 storage cells | 206 | 172 | 0 | 0.28 | 34 | 1 | 206 | 45 | 20 |

### Llama-3.2-3B @ N6

| scenario | total mm2 | ROM | KV SRAM | lanes+attn | other (PHY/IO/misc) | dies | max die | unit $ | KV GB/s |
|---|---|---|---|---|---|---|---|---|---|
| taalas-anchor 3.6b (6.6 tr/param x bits/4) | 502 | - | 179 | - | - | 2 | 254 | 378 | - |
| stream 4.5b nvfp4 150 t/s KV sram | 459 | 247 | 162 | 0.11 | 49 | 2 | 231 | 365 | - |
| stream 4.5b nvfp4 150 t/s KV lpddr | 285 | 247 | 0 | 0.05 | 38 | 1 | 285 | 204 | 70 OVER |
| stream 4.5b nvfp4 17000 t/s KV sram | 472 | 247 | 162 | 11.91 | 50 | 2 | 238 | 369 | - |
| stream 3.6b sq 150 t/s KV sram | 404 | 198 | 162 | 0.13 | 44 | 2 | 202 | 349 | - |
| stream 3.6b sq 150 t/s KV lpddr | 230 | 198 | 0 | 0.07 | 33 | 1 | 230 | 187 | 70 OVER |
| stream 3.6b sq 17000 t/s KV sram | 421 | 198 | 162 | 15.26 | 46 | 2 | 211 | 354 | - |
| stream 3.0b ecsq 150 t/s KV sram | 364 | 165 | 162 | 0.14 | 37 | 1 | 364 | 228 | - |
| stream 3.0b ecsq 150 t/s KV lpddr | 194 | 165 | 0 | 0.14 | 29 | 1 | 194 | 176 | 70 OVER |
| stream 3.0b ecsq 17000 t/s KV sram | 382 | 165 | 162 | 16.32 | 38 | 1 | 382 | 236 | - |
| stream 2.5b ecsq 150 t/s KV sram | 334 | 137 | 162 | 0.14 | 34 | 1 | 334 | 217 | - |
| stream 2.5b ecsq 150 t/s KV lpddr | 164 | 137 | 0 | 0.14 | 27 | 1 | 164 | 168 | 70 OVER |
| stream 2.5b ecsq 17000 t/s KV sram | 352 | 137 | 162 | 16.32 | 36 | 1 | 352 | 224 | - |
| stream 2.25b ecsq 150 t/s KV sram | 319 | 124 | 162 | 0.14 | 33 | 1 | 319 | 212 | - |
| stream 2.25b ecsq 150 t/s KV lpddr | 149 | 124 | 0 | 0.14 | 25 | 1 | 149 | 164 | 70 OVER |
| stream 2.25b ecsq 17000 t/s KV sram | 337 | 124 | 162 | 16.32 | 34 | 1 | 337 | 218 | - |
| stream 2.5b ecsq 150 t/s KV lpddr, one-hot b=3 storage cells | 119 | 97 | 0 | 0.14 | 22 | 1 | 119 | 157 | 70 OVER |

### Llama-3.2-3B @ 28nm

| scenario | total mm2 | ROM | KV SRAM | lanes+attn | other (PHY/IO/misc) | dies | max die | unit $ | KV GB/s |
|---|---|---|---|---|---|---|---|---|---|
| taalas-anchor 3.6b (6.6 tr/param x bits/4) | 2409 | - | 794 | - | - | 7 | 395 | 396 | - |
| stream 4.5b nvfp4 150 t/s KV sram | 2076 | 1142 | 722 | 1.58 | 211 | 6 | 361 | 336 | - |
| stream 4.5b nvfp4 150 t/s KV lpddr | 1326 | 1142 | 0 | 1.05 | 183 | 4 | 332 | 233 | 70 (20/die) |
| stream 4.5b nvfp4 17000 t/s KV sram | 2270 | 1142 | 722 | 178.62 | 228 | 6 | 394 | 360 | - |
| stream 3.6b sq 150 t/s KV sram | 1821 | 914 | 722 | 1.68 | 184 | 5 | 367 | 291 | - |
| stream 3.6b sq 150 t/s KV lpddr | 1058 | 914 | 0 | 1.01 | 143 | 3 | 364 | 182 | 70 (28/die) |
| stream 3.6b sq 17000 t/s KV sram | 2074 | 914 | 722 | 228.83 | 210 | 6 | 349 | 336 | - |
| stream 3.0b ecsq 150 t/s KV sram | 1655 | 761 | 722 | 3.60 | 169 | 5 | 332 | 271 | - |
| stream 3.0b ecsq 150 t/s KV lpddr | 891 | 761 | 0 | 2.16 | 128 | 3 | 307 | 163 | 70 (28/die) |
| stream 3.0b ecsq 17000 t/s KV sram | 2194 | 761 | 722 | 489.59 | 221 | 6 | 367 | 350 | - |
| stream 2.5b ecsq 150 t/s KV sram | 1516 | 635 | 722 | 3.60 | 156 | 5 | 306 | 256 | - |
| stream 2.5b ecsq 150 t/s KV lpddr | 734 | 635 | 0 | 1.44 | 98 | 2 | 368 | 125 | 70 (40/die) |
| stream 2.5b ecsq 17000 t/s KV sram | 1960 | 635 | 722 | 407.99 | 196 | 5 | 395 | 308 | - |
| stream 2.25b ecsq 150 t/s KV sram | 1441 | 571 | 722 | 2.88 | 146 | 4 | 389 | 231 | - |
| stream 2.25b ecsq 150 t/s KV lpddr | 664 | 571 | 0 | 1.44 | 92 | 2 | 333 | 117 | 70 (40/die) |
| stream 2.25b ecsq 17000 t/s KV sram | 1891 | 571 | 722 | 407.99 | 190 | 5 | 382 | 300 | - |
| stream 2.5b ecsq 150 t/s KV lpddr, one-hot b=3 storage cells | 527 | 446 | 0 | 1.44 | 79 | 2 | 264 | 102 | 70 (40/die) |

### Llama-3.1-8B @ N6

| scenario | total mm2 | ROM | KV SRAM | lanes+attn | other (PHY/IO/misc) | dies | max die | unit $ | KV GB/s |
|---|---|---|---|---|---|---|---|---|---|
| taalas-anchor 3.6b (6.6 tr/param x bits/4) | 1011 | - | 204 | - | - | 3 | 340 | 655 | - |
| stream 4.5b nvfp4 150 t/s KV sram | 896 | 618 | 186 | 0.31 | 92 | 3 | 302 | 614 | - |
| stream 4.5b nvfp4 150 t/s KV lpddr | 706 | 618 | 0 | 0.21 | 87 | 2 | 353 | 457 | 81 (40/die) |
| stream 4.5b nvfp4 17000 t/s KV sram | 935 | 618 | 186 | 35.42 | 96 | 3 | 315 | 627 | - |
| stream 3.6b sq 150 t/s KV sram | 756 | 494 | 186 | 0.28 | 76 | 2 | 378 | 468 | - |
| stream 3.6b sq 150 t/s KV lpddr | 570 | 494 | 0 | 0.28 | 75 | 2 | 285 | 408 | 81 (40/die) |
| stream 3.6b sq 17000 t/s KV sram | 791 | 494 | 186 | 31.43 | 79 | 2 | 395 | 482 | - |
| stream 3.0b ecsq 150 t/s KV sram | 666 | 412 | 186 | 0.64 | 68 | 2 | 333 | 434 | - |
| stream 3.0b ecsq 150 t/s KV lpddr | 480 | 412 | 0 | 0.64 | 67 | 2 | 240 | 379 | 81 (40/die) |
| stream 3.0b ecsq 17000 t/s KV sram | 745 | 412 | 186 | 72.04 | 75 | 2 | 372 | 463 | - |
| stream 2.5b ecsq 150 t/s KV sram | 590 | 343 | 186 | 0.64 | 61 | 2 | 295 | 407 | - |
| stream 2.5b ecsq 150 t/s KV lpddr | 391 | 343 | 0 | 0.32 | 47 | 1 | 391 | 243 | 81 OVER |
| stream 2.5b ecsq 17000 t/s KV sram | 669 | 343 | 186 | 72.04 | 68 | 2 | 335 | 435 | - |
| stream 2.25b ecsq 150 t/s KV sram | 553 | 309 | 186 | 0.64 | 58 | 2 | 276 | 394 | - |
| stream 2.25b ecsq 150 t/s KV lpddr | 353 | 309 | 0 | 0.32 | 44 | 1 | 353 | 228 | 81 OVER |
| stream 2.25b ecsq 17000 t/s KV sram | 631 | 309 | 186 | 72.04 | 65 | 2 | 316 | 421 | - |
| stream 2.5b ecsq 150 t/s KV lpddr, one-hot b=3 storage cells | 279 | 241 | 0 | 0.32 | 37 | 1 | 279 | 202 | 81 OVER |

### Llama-3.1-8B @ 28nm

| scenario | total mm2 | ROM | KV SRAM | lanes+attn | other (PHY/IO/misc) | dies | max die | unit $ | KV GB/s |
|---|---|---|---|---|---|---|---|---|---|
| taalas-anchor 3.6b (6.6 tr/param x bits/4) | 4943 | - | 907 | - | - | 18 | 276 | 863 | - |
| stream 4.5b nvfp4 150 t/s KV sram | 4101 | 2854 | 825 | 6.26 | 416 | 12 | 345 | 667 | - |
| stream 4.5b nvfp4 150 t/s KV lpddr | 3299 | 2854 | 0 | 4.69 | 441 | 9 | 394 | 563 | 81 (10/die) |
| stream 4.5b nvfp4 17000 t/s KV sram | 5218 | 2854 | 825 | 1003.51 | 536 | 17 | 388 | 878 | - |
| stream 3.6b sq 150 t/s KV sram | 3462 | 2283 | 825 | 6.24 | 347 | 9 | 391 | 546 | - |
| stream 3.6b sq 150 t/s KV lpddr | 2655 | 2283 | 0 | 5.55 | 366 | 8 | 359 | 469 | 81 (13/die) |
| stream 3.6b sq 17000 t/s KV sram | 4504 | 2283 | 825 | 942.95 | 453 | 12 | 380 | 715 | - |
| stream 3.0b ecsq 150 t/s KV sram | 3052 | 1903 | 825 | 14.30 | 310 | 9 | 347 | 497 | - |
| stream 3.0b ecsq 150 t/s KV lpddr | 2207 | 1903 | 0 | 9.53 | 294 | 6 | 383 | 376 | 81 (15/die) |
| stream 3.0b ecsq 17000 t/s KV sram | 6638 | 1903 | 825 | 3241.85 | 669 | 18 | 373 | 1,057 | - |
| stream 2.5b ecsq 150 t/s KV sram | 2697 | 1586 | 825 | 12.71 | 274 | 8 | 384 | 444 | - |
| stream 2.5b ecsq 150 t/s KV lpddr | 1839 | 1586 | 0 | 7.95 | 245 | 5 | 398 | 314 | 81 (20/die) |
| stream 2.5b ecsq 17000 t/s KV sram | 6087 | 1586 | 825 | 3061.75 | 615 | 17 | 392 | 977 | - |
| stream 2.25b ecsq 150 t/s KV sram | 2517 | 1427 | 825 | 11.12 | 254 | 7 | 392 | 404 | - |
| stream 2.25b ecsq 150 t/s KV lpddr | 1665 | 1427 | 0 | 7.95 | 230 | 5 | 360 | 293 | 81 (20/die) |
| stream 2.25b ecsq 17000 t/s KV sram | 5913 | 1427 | 825 | 3061.75 | 599 | 17 | 376 | 956 | - |
| stream 2.5b ecsq 150 t/s KV lpddr, one-hot b=3 storage cells | 1302 | 1115 | 0 | 6.36 | 181 | 4 | 332 | 230 | 81 (23/die) |

## Corner sensitivity: Llama-3.1-8B, 2.5 b ecsq, 150 tok/s, KV lpddr int8 8K, N6

| cell | corner | um2/bit | ROM mm2 | total mm2 | dies | unit $ |
|---|---|---|---|---|---|---|
| binary | opt | 0.0050 | 101 | 124 | 1 | 158 |
| binary | central | 0.0171 | 343 | 391 | 1 | 243 |
| binary | pess | 0.0428 | 860 | 986 | 3 | 658 |
| onehot3 | opt | 0.0028 | 57 | 75 | 1 | 147 |
| onehot3 | central | 0.0120 | 241 | 279 | 1 | 202 |
| onehot3 | pess | 0.0370 | 742 | 856 | 3 | 613 |

