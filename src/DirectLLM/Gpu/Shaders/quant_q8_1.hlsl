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

uint pack_q(float4 v, float id, inout int sum)
{
    int4 q = int4(round(v * id));
#if QK == 256
    q = min(q, 127);
#endif
    sum += (q.x + q.y) + (q.z + q.w);
    return (uint(q.x) & 0xFFu) | ((uint(q.y) & 0xFFu) << 8) | ((uint(q.z) & 0xFFu) << 16) | (uint(q.w) << 24);
}

#if QK == 256
groupshared float Peak[64];
#endif

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint b = (gid.y * gx + gid.x) * 64u + gi;
    bool live = b < blocks;
    float4 v[8];
    float amax = 0;
    float peak = 0; // the value of largest magnitude (first one on ties, as ggml)
    [unroll]
    for (uint i = 0; i < 8; i++)
    {
        v[i] = live ? asfloat(X.Load4(b * 128u + i * 16u)) : 0;
        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            float x = v[i][c];
            if (abs(x) > amax)
            {
                amax = abs(x);
                peak = x;
            }
        }
    }
#if QK == 256
    // Super-blocks of 8 threads (blocks is a multiple of 8): the first block's peak wins ties.
    Peak[gi] = peak;
    GroupMemoryBarrierWithGroupSync();
    uint first = gi & ~7u;
    peak = Peak[first];
    [unroll]
    for (uint t = 1; t < 8; t++)
    {
        float p = Peak[first + t];
        if (abs(p) > abs(peak))
        {
            peak = p;
        }
    }
    if (!live)
    {
        return;
    }
    float id = peak != 0 ? -127.0 / peak : 0;
    float d = peak != 0 ? 1.0 / id : 0;
#else
    if (!live)
    {
        return;
    }
    float d = round_f16(amax / 127.0); // f32tof16 may truncate; F16C rounds to nearest even

    float id = amax > 0 ? 127.0 / amax : 0;
#endif
    uint q[8];
    int sum = 0;
    [unroll]
    for (uint j = 0; j < 8; j++)
    {
        q[j] = pack_q(v[j], id, sum);
    }
    XQ.Store4(b * 32u, uint4(q[0], q[1], q[2], q[3]));
    XQ.Store4(b * 32u + 16u, uint4(q[4], q[5], q[6], q[7]));
    XQ.Store2(ds_off + b * 8u, uint2(asuint(d), asuint(d * float(sum))));
}
