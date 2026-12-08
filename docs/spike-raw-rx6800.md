# GPU spike results
- adapter 0: AMD Radeon RX 6800, 16337 MiB
- adapter 1: Microsoft Basic Render Driver, 0 MiB (software)
- using: AMD Radeon RX 6800; VRAM budget 15569 MiB, in use 1 MiB; timestamp frequency 100000000 Hz; DirectML on

## Shader compiler

- dxcompiler 1.9+5184.21d28f72; uncached compile: first 43 ms (includes dxcompiler load), gemm_q4_k 310 ms (17368 bytes DXIL)
- disk cache round trip (compile-or-load + load): 0.8 ms

## VRAM hog

- before: 1 / 15569 MiB; holding 2048 MiB: 2049 / 15569 MiB (usage / budget)
- released: 1 / 15569 MiB

## Host -> VRAM upload (PCIe)

CPU = memcpy into the mapped staging buffer (write-combined), GPU = CopyBufferRegion staging -> default heap on the compute queue (timestamps), total = wall time of both incl. submit. Best of 3.

| size | method | CPU GB/s | GPU copy GB/s | total GB/s |
|---|---|---|---|---|
| 64 MiB | custom heap WC/L0 (UAV-capable) | 17.1 | 14.2 | 7.6 |
| 64 MiB | UPLOAD heap | 17.2 | 14.2 | 7.6 |
| 64 MiB | readback (VRAM -> READBACK heap -> host) | 1.1 | 14.4 | - |
| 256 MiB | custom heap WC/L0 (UAV-capable) | 16.0 | 14.2 | 7.4 |
| 256 MiB | UPLOAD heap | 16.2 | 14.2 | 7.5 |
| 256 MiB | readback (VRAM -> READBACK heap -> host) | 15.3 | 13.9 | - |


## Matvec (decode, n_tokens = 1): y[o] = sum_i W[o,i] x[i], fp32 x/y

Cells: effective GB/s cold / hot, and µs per call (cold). Cold = rotating over weight copies totalling >= 384 MiB so the 128 MiB Infinity Cache cannot hold them (the decode case); hot = same copy every call. Peak DRAM ~512 GB/s. Sizes are n_out x n_in. Bytes counted = weight bytes + x + y. UAV barrier between calls.

### Q8_0, GGUF 34-byte blocks

| variant | 4096x4096 | 12288x4096 | 4096x12288 | 151936x1024 | max abs / rel err |
|---|---|---|---|---|---|
| TPR 1 (thread/row) NR 1, 64 rows/group | 236 / 339 · 76 µs | 327 / 426 · 164 µs | 251 / 361 · 213 µs | 134 / 135 · 1236 µs | 7.0E-005 / 4.9E-007 |
| TPR 1 (thread/row) NR 2, 128 rows/group | 158 / 195 · 113 µs | 214 / 269 · 251 µs | 160 / 193 · 335 µs | 141 / 141 · 1177 µs | 7.0E-005 / 4.9E-007 |
| TPR 16 NR 1 x8 (128 thr), LDS tree | 357 / 449 · 50 µs | 382 / 479 · 140 µs | 379 / 468 · 141 µs | 425 / 425 · 391 µs | 2.6E-005 / 1.8E-007 |
| TPR 32 NR 1 x4 (128 thr), LDS tree | 339 / 428 · 53 µs | 358 / 451 · 149 µs | 359 / 450 · 149 µs | 446 / 443 · 372 µs | 6.6E-006 / 1.5E-007 |
| TPR 32 NR 2 x4 (128 thr), LDS tree | 414 / 640 · 43 µs | 448 / 724 · 120 µs | 436 / 701 · 123 µs | 482 / 480 · 344 µs | 6.6E-006 / 1.5E-007 |
| TPR 32 NR 4 x4 (128 thr), LDS tree | 443 / 936 · 40 µs | 446 / 1027 · 120 µs | 474 / 1103 · 113 µs | 477 / 496 · 348 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 1 x1 (64 thr), LDS tree | 388 / 461 · 46 µs | 413 / 489 · 130 µs | 387 / 478 · 139 µs | 445 / 446 · 373 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 1 x4 (256 thr), LDS tree | 382 / 456 · 47 µs | 417 / 489 · 128 µs | 391 / 469 · 137 µs | 433 / 434 · 383 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 2 x1 (64 thr), LDS tree | 448 / 739 · 40 µs | 484 / 820 · 111 µs | 473 / 790 · 113 µs | 453 / 455 · 366 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 2 x4 (256 thr), LDS tree | 439 / 695 · 41 µs | 477 / 804 · 112 µs | 460 / 778 · 116 µs | 480 / 477 · 345 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 4 x1 (64 thr), LDS tree | 443 / 908 · 40 µs | 486 / 1135 · 110 µs | 463 / 1006 · 116 µs | 478 / 480 · 347 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 4 x4 (256 thr), LDS tree | 422 / 865 · 42 µs | 471 / 1088 · 114 µs | 446 / 979 · 120 µs | 479 / 479 · 346 µs | 6.6E-006 / 1.5E-007 |
| TPR 128 NR 1 x1 (128 thr), LDS tree | 376 / 455 · 47 µs | 404 / 487 · 133 µs | 386 / 479 · 139 µs | 290 / 291 · 572 µs | 6.6E-006 / 1.5E-007 |
| TPR 128 NR 2 x1 (128 thr), LDS tree | 448 / 722 · 40 µs | 487 / 810 · 110 µs | 476 / 788 · 112 µs | 386 / 386 · 430 µs | 6.6E-006 / 1.5E-007 |
| TPR 128 NR 4 x1 (128 thr), LDS tree | 447 / 946 · 40 µs | 485 / 1130 · 110 µs | 474 / 1082 · 113 µs | 501 / 466 · 331 µs | 6.6E-006 / 1.5E-007 |
| TPR 256 NR 1 x1 (256 thr), LDS tree | 358 / 445 · 50 µs | 379 / 487 · 141 µs | 391 / 489 · 137 µs | 178 / 178 · 934 µs | 2.1E-005 / 1.5E-007 |
| TPR 256 NR 2 x1 (256 thr), LDS tree | 459 / 666 · 39 µs | 491 / 711 · 109 µs | 476 / 778 · 112 µs | 192 / 193 · 863 µs | 2.1E-005 / 1.5E-007 |
| TPR 256 NR 4 x1 (256 thr), LDS tree | 455 / 821 · 39 µs | 490 / 975 · 109 µs | 477 / 1066 · 112 µs | 328 / 328 · 505 µs | 2.1E-005 / 1.5E-007 |
| TPR 64 NR 1 x1 (64 thr), wave sum | 391 / 467 · 46 µs | 411 / 489 · 130 µs | 383 / 479 · 140 µs | 475 / 474 · 349 µs | 6.3E-006 / 1.4E-007 |
| TPR 64 NR 2 x4 (256 thr), wave sum | 441 / 732 · 41 µs | 481 / 813 · 111 µs | 459 / 780 · 117 µs | 474 / 479 · 350 µs | 6.3E-006 / 1.4E-007 |
| TPR 64 NR 4 x1 (64 thr), wave sum | 443 / 912 · 40 µs | 486 / 1125 · 110 µs | 462 / 1009 · 116 µs | 476 / 478 · 348 µs | 6.3E-006 / 1.4E-007 |
| TPR 256 NR 1 x1 (256 thr), wave sum | 381 / 493 · 47 µs | 391 / 514 · 137 µs | 396 / 490 · 135 µs | 225 / 226 · 738 µs | 2.5E-005 / 1.8E-007 |
| TPR 256 NR 4 x1 (256 thr), wave sum | 468 / 957 · 38 µs | 495 / 1072 · 108 µs | 483 / 1139 · 111 µs | 417 / 417 · 398 µs | 2.5E-005 / 1.8E-007 |

### Q8_0, repacked (qs | scales)

| variant | 4096x4096 | 12288x4096 | 4096x12288 | 151936x1024 | max abs / rel err |
|---|---|---|---|---|---|
| TPR 1 (thread/row) NR 1, 64 rows/group | 48 / 100 · 372 µs | 33 / 52 · 1635 µs | 69 / 134 · 772 µs | 93 / 98 · 1777 µs | 7.0E-005 / 4.9E-007 |
| TPR 1 (thread/row) NR 2, 128 rows/group | 34 / 69 · 518 µs | 39 / 67 · 1369 µs | 52 / 107 · 1027 µs | 70 / 77 · 2354 µs | 7.0E-005 / 4.9E-007 |
| TPR 16 NR 1 x8 (128 thr), LDS tree | 181 / 370 · 99 µs | 307 / 477 · 174 µs | 280 / 433 · 191 µs | 484 / 484 · 343 µs | 2.6E-005 / 1.8E-007 |
| TPR 32 NR 1 x4 (128 thr), LDS tree | 291 / 476 · 61 µs | 395 / 518 · 136 µs | 367 / 500 · 146 µs | 473 / 481 · 351 µs | 6.6E-006 / 1.5E-007 |
| TPR 32 NR 2 x4 (128 thr), LDS tree | 203 / 507 · 88 µs | 305 / 757 · 176 µs | 295 / 682 · 181 µs | 477 / 482 · 348 µs | 6.6E-006 / 1.5E-007 |
| TPR 32 NR 4 x4 (128 thr), LDS tree | 155 / 448 · 115 µs | 188 / 541 · 285 µs | 245 / 618 · 219 µs | 453 / 466 · 366 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 1 x1 (64 thr), LDS tree | 299 / 490 · 60 µs | 403 / 525 · 133 µs | 337 / 521 · 159 µs | 472 / 473 · 351 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 1 x4 (256 thr), LDS tree | 330 / 490 · 54 µs | 424 / 526 · 126 µs | 347 / 508 · 154 µs | 483 / 479 · 344 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 2 x1 (64 thr), LDS tree | 244 / 636 · 73 µs | 367 / 845 · 146 µs | 299 / 750 · 179 µs | 451 / 454 · 368 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 2 x4 (256 thr), LDS tree | 257 / 645 · 70 µs | 383 / 841 · 140 µs | 309 / 738 · 174 µs | 481 / 480 · 345 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 4 x1 (64 thr), LDS tree | 216 / 601 · 83 µs | 302 / 845 · 177 µs | 285 / 722 · 188 µs | 472 / 479 · 351 µs | 6.6E-006 / 1.5E-007 |
| TPR 64 NR 4 x4 (256 thr), LDS tree | 211 / 565 · 85 µs | 293 / 824 · 183 µs | 271 / 703 · 197 µs | 478 / 483 · 347 µs | 6.6E-006 / 1.5E-007 |
| TPR 128 NR 1 x1 (128 thr), LDS tree | 408 / 501 · 44 µs | 453 / 530 · 118 µs | 412 / 525 · 130 µs | 402 / 398 · 413 µs | 6.6E-006 / 1.5E-007 |
| TPR 128 NR 2 x1 (128 thr), LDS tree | 412 / 811 · 43 µs | 472 / 916 · 113 µs | 401 / 891 · 133 µs | 402 / 402 · 413 µs | 6.6E-006 / 1.5E-007 |
| TPR 128 NR 4 x1 (128 thr), LDS tree | 399 / 965 · 45 µs | 467 / 1261 · 115 µs | 405 / 1101 · 132 µs | 491 / 469 · 338 µs | 6.6E-006 / 1.5E-007 |
| TPR 256 NR 1 x1 (256 thr), LDS tree | 429 / 501 · 42 µs | 448 / 521 · 119 µs | 433 / 529 · 124 µs | 196 / 196 · 846 µs | 2.1E-005 / 1.5E-007 |
| TPR 256 NR 2 x1 (256 thr), LDS tree | 462 / 717 · 39 µs | 494 / 790 · 108 µs | 456 / 879 · 117 µs | 214 / 214 · 776 µs | 2.1E-005 / 1.5E-007 |
| TPR 256 NR 4 x1 (256 thr), LDS tree | 458 / 844 · 39 µs | 491 / 994 · 109 µs | 444 / 1089 · 120 µs | 357 / 358 · 464 µs | 2.1E-005 / 1.5E-007 |
| TPR 64 NR 1 x1 (64 thr), wave sum | 296 / 496 · 60 µs | 402 / 528 · 133 µs | 337 / 523 · 159 µs | 478 / 475 · 347 µs | 6.3E-006 / 1.4E-007 |
| TPR 64 NR 2 x4 (256 thr), wave sum | 255 / 645 · 70 µs | 381 / 856 · 141 µs | 309 / 735 · 173 µs | 478 / 480 · 347 µs | 6.3E-006 / 1.4E-007 |
| TPR 64 NR 4 x1 (64 thr), wave sum | 217 / 610 · 82 µs | 301 / 837 · 178 µs | 286 / 729 · 187 µs | 471 / 479 · 352 µs | 6.3E-006 / 1.4E-007 |
| TPR 256 NR 1 x1 (256 thr), wave sum | 445 / 517 · 40 µs | 464 / 534 · 115 µs | 436 / 533 · 123 µs | 286 / 287 · 581 µs | 2.5E-005 / 1.8E-007 |
| TPR 256 NR 4 x1 (256 thr), wave sum | 466 / 996 · 38 µs | 495 / 1188 · 108 µs | 450 / 1214 · 119 µs | 463 / 463 · 358 µs | 2.5E-005 / 1.8E-007 |

### Q4_K, GGUF 144-byte blocks

| variant | 4096x4096 | 12288x4096 | 4096x12288 | 151936x1024 | max abs / rel err |
|---|---|---|---|---|---|
| TPR 1 (thread/row) NR 1, 64 rows/group | 210 / 256 · 45 µs | 241 / 211 · 118 µs | 203 / 259 · 140 µs | 189 / 172 · 467 µs | 1.7E-004 / 1.1E-006 |
| TPR 1 (thread/row) NR 2, 128 rows/group | 125 / 139 · 75 µs | 212 / 252 · 134 µs | 127 / 139 · 223 µs | 136 / 162 · 650 µs | 1.7E-004 / 1.1E-006 |
| TPR 16 NR 1 x8 (128 thr), LDS tree | 236 / 262 · 40 µs | 270 / 282 · 105 µs | 257 / 276 · 110 µs | 296 / 298 · 298 µs | 3.1E-005 / 2.1E-007 |
| TPR 32 NR 1 x4 (128 thr), LDS tree | 210 / 240 · 45 µs | 220 / 255 · 129 µs | 188 / 230 · 151 µs | 253 / 258 · 348 µs | 3.2E-005 / 2.2E-007 |
| TPR 32 NR 2 x4 (128 thr), LDS tree | 339 / 402 · 28 µs | 376 / 449 · 75 µs | 333 / 419 · 85 µs | 326 / 371 · 270 µs | 3.2E-005 / 2.2E-007 |
| TPR 32 NR 4 x4 (128 thr), LDS tree | 336 / 476 · 28 µs | 409 / 635 · 69 µs | 344 / 529 · 83 µs | 379 / 446 · 232 µs | 3.2E-005 / 2.2E-007 |
| TPR 64 NR 1 x1 (64 thr), LDS tree | 211 / 243 · 45 µs | 221 / 257 · 128 µs | 192 / 236 · 148 µs | 165 / 176 · 534 µs | 3.4E-005 / 2.3E-007 |
| TPR 64 NR 1 x4 (256 thr), LDS tree | 193 / 226 · 49 µs | 196 / 238 · 145 µs | 204 / 242 · 139 µs | 147 / 165 · 598 µs | 3.4E-005 / 2.3E-007 |
| TPR 64 NR 2 x1 (64 thr), LDS tree | 310 / 373 · 31 µs | 339 / 421 · 84 µs | 327 / 419 · 87 µs | 163 / 178 · 541 µs | 3.4E-005 / 2.3E-007 |
| TPR 64 NR 2 x4 (256 thr), LDS tree | 293 / 352 · 32 µs | 327 / 396 · 87 µs | 321 / 406 · 88 µs | 181 / 200 · 486 µs | 3.4E-005 / 2.3E-007 |
| TPR 64 NR 4 x1 (64 thr), LDS tree | 373 / 507 · 25 µs | 406 / 616 · 70 µs | 383 / 601 · 74 µs | 223 / 249 · 395 µs | 3.4E-005 / 2.3E-007 |
| TPR 64 NR 4 x4 (256 thr), LDS tree | 326 / 436 · 29 µs | 389 / 542 · 73 µs | 351 / 534 · 81 µs | 206 / 227 · 427 µs | 3.4E-005 / 2.3E-007 |
| TPR 128 NR 1 x1 (128 thr), LDS tree | 182 / 214 · 52 µs | 182 / 220 · 156 µs | 181 / 228 · 157 µs | 101 / 112 · 874 µs | 2.8E-005 / 1.9E-007 |
| TPR 128 NR 2 x1 (128 thr), LDS tree | 259 / 310 · 37 µs | 273 / 338 · 104 µs | 296 / 382 · 96 µs | 93 / 107 · 947 µs | 2.8E-005 / 1.9E-007 |
| TPR 128 NR 4 x1 (128 thr), LDS tree | 294 / 378 · 32 µs | 335 / 430 · 85 µs | 363 / 542 · 78 µs | 131 / 154 · 674 µs | 2.8E-005 / 1.9E-007 |
| TPR 256 NR 1 x1 (256 thr), LDS tree | 146 / 168 · 65 µs | 144 / 172 · 196 µs | 176 / 214 · 161 µs | 45 / 51 · 1957 µs | 4.1E-005 / 2.8E-007 |
| TPR 256 NR 2 x1 (256 thr), LDS tree | 170 / 194 · 56 µs | 171 / 201 · 166 µs | 256 / 320 · 111 µs | 46 / 53 · 1915 µs | 4.1E-005 / 2.8E-007 |
| TPR 256 NR 4 x1 (256 thr), LDS tree | 207 / 245 · 46 µs | 212 / 260 · 134 µs | 348 / 456 · 81 µs | 66 / 79 · 1328 µs | 4.1E-005 / 2.8E-007 |
| TPR 64 NR 1 x1 (64 thr), wave sum | 215 / 249 · 44 µs | 221 / 260 · 128 µs | 188 / 234 · 151 µs | 177 / 187 · 498 µs | 2.7E-005 / 1.8E-007 |
| TPR 64 NR 2 x4 (256 thr), wave sum | 310 / 372 · 31 µs | 342 / 412 · 83 µs | 326 / 412 · 87 µs | 191 / 214 · 462 µs | 2.7E-005 / 1.8E-007 |
| TPR 64 NR 4 x1 (64 thr), wave sum | 365 / 523 · 26 µs | 417 / 635 · 68 µs | 387 / 608 · 73 µs | 229 / 249 · 385 µs | 2.7E-005 / 1.8E-007 |
| TPR 256 NR 1 x1 (256 thr), wave sum | 155 / 181 · 61 µs | 152 / 186 · 187 µs | 178 / 224 · 159 µs | 67 / 78 · 1312 µs | 3.2E-005 / 2.1E-007 |
| TPR 256 NR 4 x1 (256 thr), wave sum | 237 / 294 · 40 µs | 248 / 311 · 115 µs | 357 / 495 · 80 µs | 81 / 99 · 1090 µs | 3.2E-005 / 2.1E-007 |


## Matvec with weights in system memory (streaming tier)

Q4_K 12288x4096 (27 MiB), kernel TPR 64 NR 4 x1 (64 thr), wave sum:

| path | ms per call | weight GB/s | max rel err |
|---|---|---|---|
| shader reads custom-heap (WC, L0) buffer directly | 2.03 | 13.9 | 1.6E-007 |
| CopyBufferRegion into VRAM window, then matvec | 2.04 | 13.8 | 1.6E-007 |


## Prefill GEMM: Y[M,N] = X[M,K] W[N,K]^T

Own kernel: fp32 X/Y, Q4_K W dequantized into LDS per 32-wide K step, fp32 accumulate. DirectML: GeneralMatrixMultiply, fp16 X/W/Y (W = the same Q4_K weights dequantized to fp16), recorded in the same command list right after the own kernel, followed by the own kernel again (checks that re-binding root signature + PSO after the DML dispatch works). Peak fp32 ~16.2 TFLOPS. Errors vs fp64 reference on 3 sampled tokens.

- M=64 N=4096 K=4096: DML temp 2048 KiB, persistent 0 KiB
- M=512 N=4096 K=4096: DML temp 0 KiB, persistent 0 KiB
- M=64 N=12288 K=4096: DML temp 0 KiB, persistent 0 KiB
- M=512 N=12288 K=4096: DML temp 0 KiB, persistent 0 KiB
- M=64 N=4096 K=12288: DML temp 2048 KiB, persistent 0 KiB
- M=512 N=4096 K=12288: DML temp 8192 KiB, persistent 0 KiB

| shape | kernel | ms | TFLOPS | max abs / rel err |
|---|---|---|---|---|
| M=64 N=4096 K=4096 | own Q4_K tile 64x64 | 0.43 | 5.00 | 1.9E-004 / 1.9E-006 |
| M=64 N=4096 K=4096 | own Q4_K tile 64x128 | 0.46 | 4.69 | 1.9E-004 / 1.9E-006 |
| M=64 N=4096 K=4096 | own Q4_K tile 128x128 | 0.72 | 2.98 | 1.9E-004 / 1.9E-006 |
| M=64 N=4096 K=4096 | DirectML GEMM fp16, AllowHalfPrecisionComputation | 0.27 | 8.00 | 1.3E-001 / 1.3E-003 |
| M=64 N=4096 K=4096 | DirectML GEMM fp16 | 0.27 | 8.00 | 1.3E-001 / 1.3E-003 |
| M=64 N=4096 K=4096 | mixed list: own / DML / own again (ms per call) | 0.29 / 0.27 / 0.44 | - | both own results correct and bit-identical |
| M=512 N=4096 K=4096 | own Q4_K tile 64x64 | 1.93 | 8.89 | 2.7E-004 / 2.4E-006 |
| M=512 N=4096 K=4096 | own Q4_K tile 64x128 | 1.86 | 9.24 | 2.7E-004 / 2.4E-006 |
| M=512 N=4096 K=4096 | own Q4_K tile 128x128 | 1.91 | 9.01 | 2.7E-004 / 2.4E-006 |
| M=512 N=4096 K=4096 | DirectML GEMM fp16, AllowHalfPrecisionComputation | 1.94 | 8.85 | 7.7E-002 / 6.6E-004 |
| M=512 N=4096 K=4096 | DirectML GEMM fp16 | 1.92 | 8.95 | 7.7E-002 / 6.6E-004 |
| M=512 N=4096 K=4096 | mixed list: own / DML / own again (ms per call) | 1.76 / 1.85 / 1.76 | - | both own results correct and bit-identical |
| M=64 N=12288 K=4096 | own Q4_K tile 64x64 | 0.83 | 7.72 | 2.5E-004 / 2.3E-006 |
| M=64 N=12288 K=4096 | own Q4_K tile 64x128 | 0.73 | 8.80 | 2.5E-004 / 2.3E-006 |
| M=64 N=12288 K=4096 | own Q4_K tile 128x128 | 1.25 | 5.15 | 2.5E-004 / 2.3E-006 |
| M=64 N=12288 K=4096 | DirectML GEMM fp16, AllowHalfPrecisionComputation | 0.86 | 7.46 | 8.4E-002 / 7.7E-004 |
| M=64 N=12288 K=4096 | DirectML GEMM fp16 | 0.86 | 7.49 | 8.4E-002 / 7.7E-004 |
| M=64 N=12288 K=4096 | mixed list: own / DML / own again (ms per call) | 0.79 / 0.58 / 0.75 | - | both own results correct and bit-identical |
| M=512 N=12288 K=4096 | own Q4_K tile 64x64 | 5.53 | 9.33 | 2.9E-004 / 2.5E-006 |
| M=512 N=12288 K=4096 | own Q4_K tile 64x128 | 4.96 | 10.39 | 2.9E-004 / 2.5E-006 |
| M=512 N=12288 K=4096 | own Q4_K tile 128x128 | 4.54 | 11.35 | 2.9E-004 / 2.5E-006 |
| M=512 N=12288 K=4096 | DirectML GEMM fp16, AllowHalfPrecisionComputation | 5.41 | 9.53 | 7.7E-002 / 6.7E-004 |
| M=512 N=12288 K=4096 | DirectML GEMM fp16 | 5.31 | 9.71 | 7.7E-002 / 6.7E-004 |
| M=512 N=12288 K=4096 | mixed list: own / DML / own again (ms per call) | 4.34 / 5.21 / 4.58 | - | both own results correct and bit-identical |
| M=64 N=4096 K=12288 | own Q4_K tile 64x64 | 1.26 | 5.11 | 7.7E-004 / 4.2E-006 |
| M=64 N=4096 K=12288 | own Q4_K tile 64x128 | 1.36 | 4.72 | 7.7E-004 / 4.2E-006 |
| M=64 N=4096 K=12288 | own Q4_K tile 128x128 | 2.16 | 2.98 | 7.7E-004 / 4.2E-006 |
| M=64 N=4096 K=12288 | DirectML GEMM fp16, AllowHalfPrecisionComputation | 0.79 | 8.13 | 1.9E-001 / 1.0E-003 |
| M=64 N=4096 K=12288 | DirectML GEMM fp16 | 0.79 | 8.12 | 1.9E-001 / 1.0E-003 |
| M=64 N=4096 K=12288 | mixed list: own / DML / own again (ms per call) | 0.86 / 0.80 / 1.34 | - | both own results correct and bit-identical |
| M=512 N=4096 K=12288 | own Q4_K tile 64x64 | 5.73 | 9.00 | 6.5E-004 / 3.6E-006 |
| M=512 N=4096 K=12288 | own Q4_K tile 64x128 | 5.54 | 9.30 | 6.5E-004 / 3.6E-006 |
| M=512 N=4096 K=12288 | own Q4_K tile 128x128 | 5.66 | 9.10 | 6.5E-004 / 3.6E-006 |
| M=512 N=4096 K=12288 | DirectML GEMM fp16, AllowHalfPrecisionComputation | 5.66 | 9.11 | 1.6E-001 / 8.7E-004 |
| M=512 N=4096 K=12288 | DirectML GEMM fp16 | 5.68 | 9.08 | 1.6E-001 / 8.7E-004 |
| M=512 N=4096 K=12288 | mixed list: own / DML / own again (ms per call) | 5.50 / 5.62 / 5.78 | - | both own results correct and bit-identical |


## TDR

Longest single dispatch measured: 5.73 ms (gemm 64x64 M=512 N=4096 K=12288).
Shader cache: 17 hits, 57 misses (C:\Users\asaka\AppData\Local\DirectLLM\shaders).
