// Int8 prefill GEMM: Y[m, n] (+)= sum_k X[m, k] * W[n, k] with X quantized to int8 by quant_q8_1.hlsl (a scale
// per 32-element block) and W in GGUF row layout, integer dot products per block (dot4add_i8packed, cs_6_4) folded into an
// fp32 accumulator (gemm_q8_body.hlsl). Same tiles, split-K and hooks as gemm.hlsl, which stays the fallback.
//
// Defines: WTYPE (8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 20 IQ4_NL), BM (16-128), BN (64, 128), ACC, SPLITK as in
// gemm.hlsl. Constants: M, N, K, KS, ds_off (byte offset of the block scales in XQ), y_stride
// (floats per row of Y, N for a whole matrix; W and Y bound at a column c compute the columns from c on). Bindings: t0 = W,
// t1 = XQ, u0 = Y. Q8_0/Q6_K read up to 2 bytes past the last block: W needs tail padding.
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

cbuffer Constants : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint KS;
    uint ds_off;
    uint y_stride;
};

#define GEMM_Y_STRIDE y_stride

ByteAddressBuffer W : register(t0);
ByteAddressBuffer XQ : register(t1);
RWByteAddressBuffer Y : register(u0);

#if SPLITK
#define GEMM_K_BEGIN(gid) ((gid).z * KS)
#define GEMM_K_END(gid) min(K, ((gid).z + 1u) * KS)
#define GEMM_Y_BASE(gid) ((gid).z * M * y_stride * 4u)
#endif

#include "gemm_q8_body.hlsl"
