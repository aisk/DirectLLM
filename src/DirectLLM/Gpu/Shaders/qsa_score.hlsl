// Qwen4 QSA indexer scores: S[t][p] = sum_h relu(Q[t][h] . POOLED[p]) * scale for every pool p a token sees (the
// pools that end at or before it, p < (pos0 + t + 1) / ratio); others are not written. llama.cpp
// ggml_lightning_indexer with equal head weights; ds4 ds4_qwen4_cuda.cuh:95 idx_score (ds4 drops the scale, which
// does not change the selection).
// A group scores TT tokens against 64 x PT pools: each thread holds PT pooled keys (8 dims at a time) and the
// PT x TT x H dot products in registers, so a pooled key is read once per TT tokens. The queries are read straight
// from Q at addresses the same for the whole group, which the compiler loads once per wave into scalar registers
// (staged in groupshared memory the kernel ran about 2x slower: an LDS read per 2-4 FMAs). Groups past the last
// token's visible pools return. Every dot product sums 8 dims at a time with mad() and adds the partial sums in dim
// order, whatever TT and PT are, so the scores do not depend on them (nor on the batch split) and equal the kernel's
// before token tiles bit for bit; with `a += q * k` the compiler fused some products and not others depending on
// the tile, and scores differed by up to 500 ulps after cancellation.
// Defines: D (indexer head dim, a multiple of 8), H (indexer heads, at most 8), TT (tokens per group), PT (pools
// per thread).
// Constants: pos0, ratio, stride (floats per score row), scale (float bits), n (tokens).
// Grid: (ceil(pools / (64 PT)), ceil(n / TT)).
// Bindings: t0 = Q fp32 [n][H][D] (normed, rotated), t1 = POOLED fp16 [pools][D] (pools < (pos0 + n) / ratio),
// u0 = S fp32 [n][stride].
#include "common.hlsl"

#ifndef D
#define D 128
#endif
#ifndef H
#define H 4
#endif
#ifndef TT
#define TT 1
#endif
#ifndef PT
#define PT 1
#endif
#define THREADS 64

cbuffer Constants : register(b0)
{
    uint pos0;
    uint ratio;
    uint stride;
    uint scale_bits;
    uint n;
};

ByteAddressBuffer Q : register(t0);
ByteAddressBuffer POOLED : register(t1);
RWByteAddressBuffer S : register(u0);

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t0 = gid.y * TT;
    uint tokens = min(TT, n - t0);
    uint pool0 = gid.x * THREADS * PT;
    if (pool0 >= (pos0 + t0 + tokens) / ratio)
    {
        return; // no token of the group sees these pools
    }
    uint last = (pos0 + n) / ratio - 1u; // the last pool the batch completed: every lane reads a written key
    float dots[PT][TT][H];
    [unroll]
    for (uint k0 = 0; k0 < PT; k0++)
    {
        [unroll]
        for (uint t1 = 0; t1 < TT; t1++)
        {
            [unroll]
            for (uint h0 = 0; h0 < H; h0++)
            {
                dots[k0][t1][h0] = 0;
            }
        }
    }
    for (uint d = 0; d < D; d += 8u)
    {
        float kv[PT][8];
        [unroll]
        for (uint k1 = 0; k1 < PT; k1++)
        {
            uint p = min(pool0 + k1 * THREADS + gi, last);
            uint4 k = POOLED.Load4((p * D + d) * 2u);
            kv[k1][0] = half_lo(k.x);
            kv[k1][1] = half_hi(k.x);
            kv[k1][2] = half_lo(k.y);
            kv[k1][3] = half_hi(k.y);
            kv[k1][4] = half_lo(k.z);
            kv[k1][5] = half_hi(k.z);
            kv[k1][6] = half_lo(k.w);
            kv[k1][7] = half_hi(k.w);
        }
        [unroll]
        for (uint t = 0; t < TT; t++)
        {
            uint qt = min(t0 + t, n - 1u); // a tile's missing tokens repeat the last one (not stored)
            [unroll]
            for (uint h = 0; h < H; h++)
            {
                [unroll]
                for (uint k2 = 0; k2 < PT; k2++)
                {
                    float a = 0;
                    [unroll]
                    for (uint j = 0; j < 8u; j++)
                    {
                        a = mad(asfloat(Q.Load(((qt * H + h) * D + d + j) * 4u)), kv[k2][j], a);
                    }
                    dots[k2][t][h] += a;
                }
            }
        }
    }
    float scale = asfloat(scale_bits);
    [unroll]
    for (uint t2 = 0; t2 < TT; t2++)
    {
        uint visible = (pos0 + t0 + t2 + 1u) / ratio;
        [unroll]
        for (uint k3 = 0; k3 < PT; k3++)
        {
            uint p = pool0 + k3 * THREADS + gi;
            if (t2 < tokens && p < visible)
            {
                float score = 0;
                [unroll]
                for (uint h2 = 0; h2 < H; h2++)
                {
                    score += max(dots[k3][t2][h2], 0.0) * scale;
                }
                S.Store(((t0 + t2) * stride + p) * 4u, asuint(score));
            }
        }
    }
}
