// Causal grouped-query attention over the fp16 KV cache, split over chunks of
// key positions (flash-decoding). One group per (query head, chunk, token):
// token t (position pos0 + t) attends to slots [0, pos0 + t]; chunk c covers
// slots [c * chunk_len, (c + 1) * chunk_len) of those. Each group runs an
// online softmax over tiles of 128 slots and writes its unnormalized output,
// running max and sum; attn_combine.hlsl merges the chunks. Works for decode
// (one token) and prefill (a batch, causal) alike, and bounds the work per
// group by chunk_len.
//
// Define HD (head dim: 64, 128 or 256). Define SPARSE (Qwen4 QSA): token t
// attends to the slots SEL[t][0, CNT[t]) instead of [0, pos0 + t] (ds4
// ds4_qwen4_cuda.cuh:132 attention), and chunks split that list.
// Constants: n_head, group (= n_head / n_kv), pos0, kv_dim, q_dim, chunk_len,
// n_chunks, scale (float bits), sel_stride (SPARSE). Grid: (n_head, n_chunks, n_tokens).
// Bindings: t0 = Q fp32 [n][q_dim], t1 = K cache fp16 [slots][kv_dim],
// t2 = V cache fp16, t3 = SEL uint [n][sel_stride], t4 = CNT uint [n] (SPARSE),
// u0 = partials fp32 [n][n_head][n_chunks][HD + 2] (o[HD], m, l).
#include "common.hlsl"

#ifndef HD
#define HD 128
#endif
#if HD != 64 && HD != 128 && HD != 256
#error HD must be 64, 128 or 256
#endif
#define THREADS 128
#define TILE THREADS
#define PAIRS (HD / 2)
#if PAIRS > THREADS
#error HD too large
#endif
#define PARTS (THREADS / PAIRS)
#define NEG_BIG (-1e30)

cbuffer Constants : register(b0)
{
    uint n_head;
    uint group;
    uint pos0;
    uint kv_dim;
    uint q_dim;
    uint chunk_len;
    uint n_chunks;
    uint scale_bits;
    uint sel_stride;
};

ByteAddressBuffer Q : register(t0);
ByteAddressBuffer KC : register(t1);
ByteAddressBuffer VC : register(t2);
RWByteAddressBuffer Part : register(u0);
#if defined(SPARSE) && SPARSE
ByteAddressBuffer SEL : register(t3);
ByteAddressBuffer CNT : register(t4);
groupshared uint slots[TILE];
#endif

groupshared float qs[HD];
groupshared float ps[TILE];
groupshared float red[TILE];
groupshared float2 opart[PARTS][PAIRS];

float reduce_max(uint gi, float v)
{
    red[gi] = v;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = TILE / 2; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            red[gi] = max(red[gi], red[gi + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float r = red[0];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

float reduce_sum(uint gi, float v)
{
    red[gi] = v;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = TILE / 2; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            red[gi] += red[gi + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float r = red[0];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint c = gid.y;
    uint t = gid.z;
    uint kvh = h / group;
#if defined(SPARSE) && SPARSE
    uint len = CNT.Load(t * 4u);
#else
    uint len = pos0 + t + 1u;
#endif
    uint start = c * chunk_len;
    uint end = min(start + chunk_len, len);
    uint out_base = (((t * n_head + h) * n_chunks) + c) * (HD + 2u) * 4u;
    float scale = asfloat(scale_bits);

    for (uint d0 = gi; d0 < HD; d0 += THREADS)
    {
        qs[d0] = asfloat(Q.Load((t * q_dim + h * HD + d0) * 4u));
    }
    GroupMemoryBarrierWithGroupSync();

    uint dp = gi % PAIRS;
    uint part = gi / PAIRS;
    float m = NEG_BIG;
    float l = 0;
    float2 o = 0;

    for (uint j0 = start; j0 < end; j0 += TILE)
    {
        uint j = j0 + gi;
        float s = NEG_BIG;
#if defined(SPARSE) && SPARSE
        uint slot = j < end ? SEL.Load((t * sel_stride + j) * 4u) : 0u;
        slots[gi] = slot;
#else
        uint slot = j;
#endif
        if (j < end)
        {
            uint kaddr = (slot * kv_dim + kvh * HD) * 2u;
            float dotv = 0;
            [unroll]
            for (uint k = 0; k < HD / 8u; k++)
            {
                uint4 hk = KC.Load4(kaddr + 16u * k);
                uint d = 8u * k;
                dotv += half_lo(hk.x) * qs[d + 0] + half_hi(hk.x) * qs[d + 1]
                      + half_lo(hk.y) * qs[d + 2] + half_hi(hk.y) * qs[d + 3]
                      + half_lo(hk.z) * qs[d + 4] + half_hi(hk.z) * qs[d + 5]
                      + half_lo(hk.w) * qs[d + 6] + half_hi(hk.w) * qs[d + 7];
            }
            s = dotv * scale;
        }
        float tile_max = reduce_max(gi, s);
        float new_m = max(m, tile_max);
        float p = j < end ? exp(s - new_m) : 0.0;
        ps[gi] = p;
        float tile_sum = reduce_sum(gi, p); // also publishes ps[] (barriers inside)
        float factor = exp(m - new_m);
        l = l * factor + tile_sum;
        m = new_m;

        float2 acc = 0;
        uint count = min(TILE, end - j0);
        for (uint i = part; i < count; i += PARTS)
        {
#if defined(SPARSE) && SPARSE
            uint vaddr = (slots[i] * kv_dim + kvh * HD + 2u * dp) * 2u;
#else
            uint vaddr = ((j0 + i) * kv_dim + kvh * HD + 2u * dp) * 2u;
#endif
            uint hv = VC.Load(vaddr);
            acc += ps[i] * float2(half_lo(hv), half_hi(hv));
        }
        o = o * factor + acc;
        GroupMemoryBarrierWithGroupSync(); // ps[] is rewritten by the next tile
    }

    opart[part][dp] = o;
    GroupMemoryBarrierWithGroupSync();
    if (gi < PAIRS)
    {
        float2 total = 0;
        [unroll]
        for (uint q = 0; q < PARTS; q++)
        {
            total += opart[q][gi];
        }
        Part.Store2(out_base + gi * 8u, asuint(total));
    }
    if (gi == 0)
    {
        Part.Store2(out_base + HD * 4u, asuint(float2(m, l)));
    }
}
