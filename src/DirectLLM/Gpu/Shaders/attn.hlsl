// Causal grouped-query attention over the KV cache, split over chunks of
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
// ds4_qwen4_cuda.cuh:132 attention), and chunks split that list. Define WINDOW (a sliding window): token t attends
// to the last `window` slots up to its own; a chunk wholly before them writes the empty partial (m = -1e30, l = 0),
// which attn_combine.hlsl weighs by 0.
// Define KFMT and VFMT (KvFormat): 0 = rows of fp16, 1 = q8: each KV head of a row is its fp16 scale (4 bytes) and HD
// int8 (kv_pack.hlsl). The K scale multiplies the score, the V scale the probability. Rotated rows need the query
// rotated before and the output after (fwht.hlsl).
// Constants: n_head, group (= n_head / n_kv), pos0, kv_dim, q_dim, chunk_len,
// n_chunks, scale (float bits), sel_stride (SPARSE), window (WINDOW). Grid: (n_head, n_chunks, n_tokens).
// Bindings: t0 = Q fp32 [n][q_dim], t1 = K cache [slots][kv_dim values],
// t2 = V cache, t3 = SEL uint [n][sel_stride], t4 = CNT uint [n] (SPARSE),
// u0 = partials fp32 [n][n_head][n_chunks][HD + 2] (o[HD], m, l).
#include "common.hlsl"

#ifndef HD
#define HD 128
#endif
#if HD != 64 && HD != 128 && HD != 256
#error HD must be 64, 128 or 256
#endif
#ifndef KFMT
#define KFMT 0
#endif
#ifndef VFMT
#define VFMT 0
#endif
// Bytes of a stored head.
#if KFMT
#define K_HEAD (HD + 4u)
#else
#define K_HEAD (HD * 2u)
#endif
#if VFMT
#define V_HEAD (HD + 4u)
#else
#define V_HEAD (HD * 2u)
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
#if defined(WINDOW) && WINDOW
    uint window;
#endif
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
groupshared float ps[TILE]; // the probabilities, times the V scales with VFMT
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
#if defined(WINDOW) && WINDOW
    start = max(start, len > window ? len - window : 0u);
#endif
    uint out_base = (((t * n_head + h) * n_chunks) + c) * (HD + 2u) * 4u;
    float scale = asfloat(scale_bits);
    uint n_kv = kv_dim / HD;
    uint k_row = n_kv * K_HEAD, k_head = kvh * K_HEAD;
    uint v_row = n_kv * V_HEAD, v_head = kvh * V_HEAD;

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
#if VFMT
        float v_scale = 0;
#endif
#if defined(SPARSE) && SPARSE
        uint slot = j < end ? SEL.Load((t * sel_stride + j) * 4u) : 0u;
        slots[gi] = slot;
#else
        uint slot = j;
#endif
        if (j < end)
        {
            uint kaddr = slot * k_row + k_head;
            float dotv = 0;
#if KFMT
            [unroll]
            for (uint k = 0; k < HD / 16u; k++)
            {
                uint4 b = KC.Load4(kaddr + 4u + 16u * k);
                uint d = 16u * k;
                dotv += dot(s8x4(b.x), float4(qs[d + 0], qs[d + 1], qs[d + 2], qs[d + 3]))
                      + dot(s8x4(b.y), float4(qs[d + 4], qs[d + 5], qs[d + 6], qs[d + 7]))
                      + dot(s8x4(b.z), float4(qs[d + 8], qs[d + 9], qs[d + 10], qs[d + 11]))
                      + dot(s8x4(b.w), float4(qs[d + 12], qs[d + 13], qs[d + 14], qs[d + 15]));
            }
            dotv *= half_lo(KC.Load(kaddr));
#else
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
#endif
#if VFMT
            v_scale = half_lo(VC.Load(slot * v_row + v_head));
#endif
            s = dotv * scale;
        }
        float tile_max = reduce_max(gi, s);
        float new_m = max(m, tile_max);
        float p = j < end ? exp(s - new_m) : 0.0;
#if VFMT
        ps[gi] = p * v_scale;
#else
        ps[gi] = p;
#endif
        float tile_sum = reduce_sum(gi, p); // also publishes ps[] (barriers inside)
        float factor = exp(m - new_m);
        l = l * factor + tile_sum;
        m = new_m;

        float2 acc = 0;
        uint count = min(TILE, end - j0);
        for (uint i = part; i < count; i += PARTS)
        {
#if defined(SPARSE) && SPARSE
            uint vaddr = slots[i] * v_row + v_head;
#else
            uint vaddr = (j0 + i) * v_row + v_head;
#endif
#if VFMT
            // Dims 2 dp and 2 dp + 1: the low or the high half of a dword of int8.
            uint hv = VC.Load(vaddr + 4u + (dp / 2u) * 4u) >> ((dp & 1u) * 16u);
            acc += ps[i] * s8x4(hv).xy;
#else
            uint hv = VC.Load(vaddr + 4u * dp);
            acc += ps[i] * float2(half_lo(hv), half_hi(hv));
#endif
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
