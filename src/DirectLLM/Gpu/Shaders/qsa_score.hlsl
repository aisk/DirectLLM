// Qwen4 QSA indexer scores: S[t][p] = sum_h relu(Q[t][h] . POOLED[p]) * scale for every pool p a token sees (the
// pools that end at or before it, p < (pos0 + t + 1) / ratio); others are not written. llama.cpp
// ggml_lightning_indexer with equal head weights; ds4 ds4_qwen4_cuda.cuh:95 idx_score (ds4 drops the scale, which
// does not change the selection). A thread per pool, the token's queries in groupshared memory.
// Defines: D (indexer head dim, a multiple of 8), H (indexer heads, at most 8).
// Constants: pos0, ratio, stride (floats per score row), scale (float bits). Grid: (ceil(pools / 64), n).
// Bindings: t0 = Q fp32 [n][H][D] (normed, rotated), t1 = POOLED fp16 [pools][D], u0 = S fp32 [n][stride].
#include "common.hlsl"

#ifndef D
#define D 128
#endif
#ifndef H
#define H 4
#endif
#define THREADS 64

cbuffer Constants : register(b0)
{
    uint pos0;
    uint ratio;
    uint stride;
    uint scale_bits;
};

ByteAddressBuffer Q : register(t0);
ByteAddressBuffer POOLED : register(t1);
RWByteAddressBuffer S : register(u0);

groupshared float qs[H * D];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t = gid.y;
    for (uint i = gi; i < H * D; i += THREADS)
    {
        qs[i] = asfloat(Q.Load((t * H * D + i) * 4u));
    }
    GroupMemoryBarrierWithGroupSync();
    uint p = gid.x * THREADS + gi;
    uint visible = (pos0 + t + 1u) / ratio;
    if (p >= visible)
    {
        return;
    }
    float dots[H];
    [unroll]
    for (uint h0 = 0; h0 < H; h0++)
    {
        dots[h0] = 0;
    }
    uint base = p * D * 2u;
    for (uint d = 0; d < D; d += 8u)
    {
        uint4 k = POOLED.Load4(base + d * 2u);
        float kv[8] = { half_lo(k.x), half_hi(k.x), half_lo(k.y), half_hi(k.y),
                        half_lo(k.z), half_hi(k.z), half_lo(k.w), half_hi(k.w) };
        [unroll]
        for (uint h = 0; h < H; h++)
        {
            float a = 0;
            [unroll]
            for (uint j = 0; j < 8u; j++)
            {
                a += qs[h * D + d + j] * kv[j];
            }
            dots[h] += a;
        }
    }
    float scale = asfloat(scale_bits);
    float score = 0;
    [unroll]
    for (uint h2 = 0; h2 < H; h2++)
    {
        score += max(dots[h2], 0.0) * scale;
    }
    S.Store((t * stride + p) * 4u, asuint(score));
}
