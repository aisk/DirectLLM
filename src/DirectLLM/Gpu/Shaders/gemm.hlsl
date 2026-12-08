// Prefill GEMM with fused weight dequant: Y[m, n] (+)= sum_k X[m, k] * W[n, k].
// X fp32 [M][K] row-major, W in GGUF row layout (N rows of K elements),
// Y fp32 [M][N]. fp32 accumulate.
//
// Tile BM x BN outputs per group of 256 threads (16 x 16), each thread
// computes (BM/16) x (BN/16) outputs. K advances 32 elements per step (one
// Q8_0 block, one Q4_K sub-block, one Q6_K scale pair); both tiles are staged
// in groupshared memory, the W tile dequantized on the way in.
//
// Defines: WTYPE (ggml type id: 0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 14 Q6_K),
// BM (16, 32, 64 or 128), BN (64 or 128), ACC (1 = Y += result).
// K must be a multiple of 32 (256 for K-quants); checked in C#.
// Constants: M, N, K. Bindings: t0 = W, t1 = X, u0 = Y. Q8_0/Q6_K read up to 2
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
#define BK 32
#define TM (BM / 16)
#define TN (BN / 16)

#if BM % 16 != 0 || BM < 16 || BM > 128
#error BM must be 16, 32, 64 or 128
#endif
#if BN % 64 != 0 || BN > 128
#error BN must be 64 or 128 (W tiles load 64 rows per pass)
#endif
#if WTYPE != 0 && WTYPE != 1 && WTYPE != 8 && WTYPE != 12 && WTYPE != 14
#error unsupported WTYPE
#endif

cbuffer Constants : register(b0)
{
    uint M;
    uint N;
    uint K;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);

#include "gemm_body.hlsl"
