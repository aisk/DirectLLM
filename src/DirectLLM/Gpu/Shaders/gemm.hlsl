// Prefill GEMM with fused weight dequant: Y[m, n] (+)= sum_k X[m, k] * W[n, k].
// X fp32 [M][K] row-major, W in GGUF row layout (N rows of K elements),
// Y fp32 [M][N]. fp32 accumulate.
//
// Tile BM x BN outputs per group of 256 threads (16 x 16), each thread
// computes (BM/16) x (BN/16) outputs. K advances 32 elements per step (one
// Q8_0 block, one Q4_K sub-block, one Q6_K scale pair); both tiles are staged
// in groupshared memory, the W tile dequantized on the way in.
//
// Defines: WTYPE (ggml type id: 0 F32, 1 F16, 3 Q4_1, 6 Q5_0, 7 Q5_1, 8 Q8_0, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K,
// 14 Q6_K, 16 IQ2_XXS, 17 IQ2_XS, 18 IQ3_XXS, 20 IQ4_NL, 21 IQ3_S, 22 IQ2_S, 23 IQ4_XS, 30 BF16, 39 MXFP4),
// BM (16, 32, 64 or 128), BN (64 or 128), ACC (1 = Y += result),
// SPLITK (1 = split-K: group z sums k in [z * KS, (z + 1) * KS) and writes its
// partial result to Y + z * M * N floats; gemm_reduce.hlsl adds the parts).
// K must be a multiple of 32 (256 for K-quants), and so must KS; checked in C#.
// Constants: M, N, K, KS. Bindings: t0 = W, t1 = X, u0 = Y. Q8_0/Q6_K read up to 2
// bytes past the last block: W needs tail padding.
#include "common.hlsl"

#ifndef WTYPE
#define WTYPE 12
#endif
#ifndef BM
#define BM 64
#endif
#ifndef BN
#define BN 64
#endif
#ifndef ACC
#define ACC 0
#endif
#ifndef SPLITK
#define SPLITK 0
#endif
#if SPLITK && ACC
#error split-K partials are stored, not accumulated
#endif
#define BK 32
#define TM (BM / 16)
#define TN (BN / 16)

#if BM % 16 != 0 || BM < 16 || BM > 128
#error BM must be 16, 32, 64 or 128
#endif
#if BN % 64 != 0 || BN > 128
#error BN must be 64 or 128 (W tiles load 64 rows per pass)
#endif
#if WTYPE != 0 && WTYPE != 1 && WTYPE != 3 && WTYPE != 6 && WTYPE != 7 && WTYPE != 8 && WTYPE != 10 && WTYPE != 11 \
    && WTYPE != 12 && WTYPE != 13 && WTYPE != 14 && WTYPE != 16 && WTYPE != 17 && WTYPE != 18 && WTYPE != 20 \
    && WTYPE != 21 && WTYPE != 22 && WTYPE != 23 && WTYPE != 30 && WTYPE != 39
#error unsupported WTYPE
#endif

cbuffer Constants : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint KS;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);

#if SPLITK
#define GEMM_K_BEGIN(gid) ((gid).z * KS)
#define GEMM_K_END(gid) min(K, ((gid).z + 1u) * KS)
#define GEMM_Y_BASE(gid) ((gid).z * M * N * 4u)
#endif

#include "gemm_body.hlsl"
