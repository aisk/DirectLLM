// Activation quantization for the int8 GEMMs (gemm_q8.hlsl, gemm_q8_expert.hlsl), as llama.cpp's CPU path quantizes
// the activations of the same weight types (so both see the same rounding):
//   QK 32  (Q8_0 for Q8_0, Q4_0, IQ4_NL): per 32 values d = fp16(max|x| / 127), q = round(x * 127 / max|x|)
//          (ggml's AVX2 quantize_row_q8_0: nearest even);
//   QK 256 (Q8_K for the K-quants): per 256 values iscale = -127 / x_m, x_m the value of largest magnitude,
//          q = min(127, round(iscale * x)), d = 1 / iscale (quantize_row_q8_K_ref).
// Either way the GEMMs read a (d, d * sum q) float pair per 32 (the K-quant mins fold through the sum of the
// quantized values, as ggml's bsums). One thread per 32 values; with QK 256 the 8 threads of a super-block share
// its maximum through groupshared memory.
// XQ layout: the int8 values at byte r * K + k (rows x K bytes, the layout of X), then from byte ds_off the
// float2 (d, sum) of block r * K / 32 + k / 32.
// Constants: blocks (rows * K / 32), ds_off, gx (groups per grid row). Bindings: t0 = X, u0 = XQ.
#include "common.hlsl"

#ifndef QK
#define QK 32
#endif

cbuffer Constants : register(b0)
{
    uint blocks;
    uint ds_off;
    uint gx;
};

ByteAddressBuffer X : register(t0);
RWByteAddressBuffer XQ : register(u0);

#define QUANT_THREADS 64
#include "quant_q8_body.hlsl"

[numthreads(QUANT_THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint b = (gid.y * gx + gid.x) * 64u + gi;
    bool live = b < blocks;
    float4 v[8];
    [unroll]
    for (uint i = 0; i < 8; i++)
    {
        v[i] = live ? asfloat(X.Load4(b * 128u + i * 16u)) : 0;
    }
    // Super-blocks of 8 threads (blocks is a multiple of 8 with QK 256).
    uint q[8];
    float2 ds;
    quantize32(v, gi, q, ds);
    if (!live)
    {
        return;
    }
    XQ.Store4(b * 32u, uint4(q[0], q[1], q[2], q[3]));
    XQ.Store4(b * 32u + 16u, uint4(q[4], q[5], q[6], q[7]));
    XQ.Store2(ds_off + b * 8u, asuint(ds));
}
