// GQA attention with one group per (KV head, chunk, token): all G = n_head / n_kv query heads of a GQA group attend
// together, so each K and V row is read from the cache once per token and KV head rather than once per query head
// (attn.hlsl, ds4 ds4_qwen4_cuda.cuh:132). Two key sets:
//  - dense (default): token t (position pos0 + t) attends to slots [0, pos0 + t], causal decode and prefill;
//  - SPARSE (Qwen4 QSA): token t attends to its selected cells SEL[t][0, CNT[t]) (qsa_select.hlsl).
// Chunks split the key list as in attn.hlsl, whose partial results this writes in the same layout for
// attn_combine.hlsl.
// Per tile of TC = 32 keys (K and V rows staged in groupshared memory as fp16, rows padded by 16 bytes):
//  1. scores: thread (head pair, cell lane, part) dots 2 heads with cells lane + 8k over the 8-dim blocks
//     part + 8j of the head dim, holding those query dims in registers; each fp16 K value is converted once for
//     two heads. The 8 parts' sums meet in groupshared memory;
//  2. thread (head, cell) adds them up; then takes its head's tile maximum (WaveActiveMax when a wave is one head's
//     32 cells, else through groupshared memory), updates the running max and writes p = exp(s - m) and the rescale
//     factor, a float4 per 4 heads; the V rows replace the K rows (their loads were issued during the previous
//     tile's P.V);
//  3. P.V: thread (head quad, dim pair, cell split) accumulates 2 dims of 4 heads over every CS-th cell of the tile
//     (one dword of V and one float4 of p per cell), each fp16 V value converted once for four heads, with the
//     running sums of p.
// RX 6800, Qwen4-35B-A3B's shapes (SPARSE, 512 tokens x 2048 cells x 16 heads of 256): 4.4 TFLOPS (4 * HD flops per
// head and cell), against 0.8 for attn.hlsl SPARSE.
// The cell splits (CS = 256 / HD) are added at the end; o and l rescale alike, so the order does not matter.
// Keys past the chunk end repeat the last key and get p = 0.
// KV_I8 (docs/design-agent-context.md 4.2): the K and V caches hold int8 rows with one fp16 scale per slot and KV
// head (KS/VS [slots][n_kv]); a tile stages the int8 rows (half the bytes), the score of a key is multiplied by its K
// scale after the dot, and the V scale folds into p in P.V.
// Define HD (128 or 256), G (query heads per KV head: 4 or 8), SPARSE (0 or 1), KV_I8 (0 or 1).
// Constants: n_head, kv_dim, q_dim, chunk_len (a multiple of 32), n_chunks, scale (float bits), sel_stride (SPARSE),
// pos0 (dense). Grid: (n_kv, n_chunks, n_tokens). Bindings: t0 = Q fp32 [n][q_dim], t1 = K cache fp16
// [slots][kv_dim], t2 = V cache fp16, t3 = SEL uint [n][sel_stride], t4 = CNT uint [n] (SPARSE),
// u0 = partials fp32 [n][n_head][n_chunks][HD + 2] (o[HD], m, l).
#include "common.hlsl"

#if HD != 128 && HD != 256
#error HD must be 128 or 256
#endif
#if G != 4 && G != 8
#error G must be 4 or 8
#endif
#ifndef SPARSE
#define SPARSE 0
#endif
#ifndef KV_I8
#define KV_I8 0
#endif
#define TC 32
#define THREADS (32 * G)
#if KV_I8
#define U4 (HD / 16)
#else
#define U4 (HD / 8)
#endif
#define ROW4 (U4 + 1)
#define LOADS ((TC * U4) / THREADS)
#define NB (HD / 64)
#define CS (256 / HD)
#define NEG_BIG (-1e30)
#define TILE_WORDS (TC * ROW4 * 4)
#define COMBINE_WORDS ((CS * (G / 4) * (HD / 2) * 2 + CS * (G / 4)) * 4)
#if KV_I8 && CS > 1 && COMBINE_WORDS > TILE_WORDS
#define KV_WORDS COMBINE_WORDS
#else
#define KV_WORDS TILE_WORDS
#endif

cbuffer Constants : register(b0)
{
    uint n_head;
    uint kv_dim;
    uint q_dim;
    uint chunk_len;
    uint n_chunks;
    uint scale_bits;
    uint sel_stride;
    uint pos0;
};

ByteAddressBuffer Q : register(t0);
ByteAddressBuffer KC : register(t1);
ByteAddressBuffer VC : register(t2);
#if SPARSE
ByteAddressBuffer SEL : register(t3);
ByteAddressBuffer CNT : register(t4);
#endif
#if KV_I8
#if SPARSE
ByteAddressBuffer KS : register(t5);
ByteAddressBuffer VS : register(t6);
#else
ByteAddressBuffer KS : register(t3);
ByteAddressBuffer VS : register(t4);
#endif
groupshared float ksc[TC];
groupshared float vsc[TC];

// fp16 scale of slot `slot`, KV head g.
float scale_of(ByteAddressBuffer b, uint slot, uint g, uint n_kv)
{
    uint i = slot * n_kv + g;
    uint w = b.Load((i / 2u) * 4u);
    return (i & 1u) ? half_hi(w) : half_lo(w);
}
#endif
RWByteAddressBuffer Part : register(u0);

// fp16 K or V rows as dwords (rows of ROW4 uint4), read as uint4 by the scores and as dwords by P.V.
groupshared uint kv[KV_WORDS];

uint4 kv4(uint i)
{
    return uint4(kv[4u * i], kv[4u * i + 1u], kv[4u * i + 2u], kv[4u * i + 3u]);
}

void kv4_store(uint i, uint4 v)
{
    kv[4u * i] = v.x;
    kv[4u * i + 1u] = v.y;
    kv[4u * i + 2u] = v.z;
    kv[4u * i + 3u] = v.w;
}
groupshared float ssp[G][TC][9]; // [8] pads the rows against bank conflicts
groupshared float ss[G][TC];
groupshared float4 pp[TC][G / 4];
groupshared float4 fac[G / 4];

// The K and V rows of tile [j0, j0 + TC) this thread copies (elements gi + k * THREADS of the tile's TC x U4
// uint4), rows past `end` clamped to the last key.
void load_tile(uint t, uint g, uint gi, uint j0, uint end, out uint4 kr[LOADS], out uint4 vr[LOADS], out float2 sc)
{
    sc = 0;
#if KV_I8
    if (gi < TC)
    {
#if SPARSE
        uint srow = SEL.Load((t * sel_stride + min(j0 + gi, end - 1u)) * 4u);
#else
        uint srow = min(j0 + gi, end - 1u);
#endif
        uint n_kv = kv_dim / HD;
        sc = float2(scale_of(KS, srow, g, n_kv), scale_of(VS, srow, g, n_kv));
    }
#endif
    [unroll]
    for (uint k = 0; k < LOADS; k++)
    {
        uint e = gi + k * THREADS;
        uint row = e / U4;
#if SPARSE
        uint slot = SEL.Load((t * sel_stride + min(j0 + row, end - 1u)) * 4u);
#else
        uint slot = min(j0 + row, end - 1u);
#endif
#if KV_I8
        uint addr = slot * kv_dim + g * HD + (e % U4) * 16u;
#else
        uint addr = (slot * kv_dim + g * HD) * 2u + (e % U4) * 16u;
#endif
        kr[k] = KC.Load4(addr);
        vr[k] = VC.Load4(addr);
    }
}

void store_tile(uint gi, uint4 r[LOADS])
{
    [unroll]
    for (uint k = 0; k < LOADS; k++)
    {
        uint e = gi + k * THREADS;
        kv4_store((e / U4) * ROW4 + e % U4, r[k]);
    }
}

float4 lo4(uint2 v)
{
    return float4(half_lo(v.x), half_hi(v.x), half_lo(v.y), half_hi(v.y));
}

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint g = gid.x;
    uint c = gid.y;
    uint t = gid.z;
#if SPARSE
    uint len = CNT.Load(t * 4u);
#else
    uint len = pos0 + t + 1u;
#endif
    uint start = c * chunk_len;
    uint end = min(start + chunk_len, len);
    float scale = asfloat(scale_bits);
    uint lanes = WaveGetLaneCount();

    // Score role: head pair hp, cell lane cl (cells cl + 8k), part (8-dim blocks part + 8j).
    uint hp = gi / 64u;
    uint part = gi % 8u;
    uint cl = (gi % 64u) / 8u;
    float4 q0[2 * NB], q1[2 * NB];
    [unroll]
    for (uint j = 0; j < NB; j++)
    {
        uint d = (part + 8u * j) * 8u;
        uint a0 = (t * q_dim + (g * G + 2u * hp) * HD + d) * 4u;
        q0[2 * j] = asfloat(Q.Load4(a0));
        q0[2 * j + 1] = asfloat(Q.Load4(a0 + 16u));
        q1[2 * j] = asfloat(Q.Load4(a0 + HD * 4u));
        q1[2 * j + 1] = asfloat(Q.Load4(a0 + HD * 4u + 16u));
    }
    // Softmax role: head sh, cell si.
    uint sh = gi / TC;
    uint si = gi % TC;
    float m = NEG_BIG;
    // P.V role: head quad vq, dim pair dp, cell split vs.
    uint vq = gi / 128u;
    uint dp = (gi % 128u) % (HD / 2u);
    uint vs = (gi % 128u) / (HD / 2u);
    float2 o[4];
    float4 l = 0;
    [unroll] for (uint h0 = 0; h0 < 4; h0++) o[h0] = 0;

    uint4 kr[LOADS], vr[LOADS];
    float2 sc = 0;
    if (start < end)
    {
        load_tile(t, g, gi, start, end, kr, vr, sc);
    }
    for (uint j0 = start; j0 < end; j0 += TC)
    {
        store_tile(gi, kr);
#if KV_I8
        if (gi < TC)
        {
            ksc[gi] = sc.x;
            vsc[gi] = sc.y;
        }
#endif
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0; k < TC / 8; k++)
        {
            uint i = cl + 8u * k;
            float s0 = 0, s1 = 0;
            [unroll]
            for (uint j1 = 0; j1 < NB; j1++)
            {
#if KV_I8
                uint w0 = i * ROW4 * 4u + (part + 8u * j1) * 2u;
                float4 a = s8x4(kv[w0]), b = s8x4(kv[w0 + 1u]);
#else
                uint4 hk = kv4(i * ROW4 + part + 8u * j1);
                float4 a = lo4(hk.xy), b = lo4(hk.zw);
#endif
                s0 += dot(a, q0[2 * j1]) + dot(b, q0[2 * j1 + 1]);
                s1 += dot(a, q1[2 * j1]) + dot(b, q1[2 * j1 + 1]);
            }
            ssp[2 * hp][i][part] = s0;
            ssp[2 * hp + 1][i][part] = s1;
        }
        GroupMemoryBarrierWithGroupSync();

        float s = 0;
        [unroll] for (uint p0 = 0; p0 < 8; p0++) s += ssp[sh][si][p0];
        bool valid = j0 + si < end;
#if KV_I8
        s = valid ? s * scale * ksc[si] : NEG_BIG;
#else
        s = valid ? s * scale : NEG_BIG;
#endif
        float tmax = NEG_BIG;
        if (lanes == TC)
        {
            // A wave holds exactly one head's cells.
            tmax = WaveActiveMax(s);
        }
        else
        {
            ss[sh][si] = s;
            GroupMemoryBarrierWithGroupSync();
            [unroll] for (uint i1 = 0; i1 < TC; i1++) tmax = max(tmax, ss[sh][i1]);
        }
        float new_m = max(m, tmax);
        float p = valid ? exp(s - new_m) : 0.0;
        float f = exp(m - new_m);
        m = new_m;
        // Heads 4k..4k+3 share a float4 of pp and fac (one read per cell in P.V).
        switch (sh % 4u)
        {
        case 0: pp[si][sh / 4u].x = p; break;
        case 1: pp[si][sh / 4u].y = p; break;
        case 2: pp[si][sh / 4u].z = p; break;
        default: pp[si][sh / 4u].w = p; break;
        }
        if (si == 0)
        {
            switch (sh % 4u)
            {
            case 0: fac[sh / 4u].x = f; break;
            case 1: fac[sh / 4u].y = f; break;
            case 2: fac[sh / 4u].z = f; break;
            default: fac[sh / 4u].w = f; break;
            }
        }
        store_tile(gi, vr);
        GroupMemoryBarrierWithGroupSync();

        if (j0 + TC < end)
        {
            load_tile(t, g, gi, j0 + TC, end, kr, vr, sc);
        }
        float4 fq = fac[vq];
        float2 acc[4];
        [unroll] for (uint h1 = 0; h1 < 4; h1++) acc[h1] = 0;
        float4 psum = 0;
        [unroll]
        for (uint i3 = 0; i3 < TC / CS; i3++)
        {
            uint i2 = i3 * CS + vs;
            float4 pq = pp[i2][vq];
            psum += pq;
#if KV_I8
            uint dw = kv[i2 * ROW4 * 4u + dp / 2u];
            uint hw = (dp & 1u) ? dw >> 16 : dw & 0xFFFFu;
            float2 v = float2(float(int(hw << 24) >> 24), float(int(hw << 16) >> 24));
            pq *= vsc[i2];
#else
            uint dw = kv[i2 * ROW4 * 4u + dp];
            float2 v = float2(half_lo(dw), half_hi(dw));
#endif
            acc[0] += pq.x * v;
            acc[1] += pq.y * v;
            acc[2] += pq.z * v;
            acc[3] += pq.w * v;
        }
        l = l * fq + psum;
        o[0] = o[0] * fq.x + acc[0];
        o[1] = o[1] * fq.y + acc[1];
        o[2] = o[2] * fq.z + acc[2];
        o[3] = o[3] * fq.w + acc[3];
        GroupMemoryBarrierWithGroupSync();
    }

    // The running max of each head, from its softmax threads; the cell splits' o and l added up.
    if (si == 0)
    {
        ss[sh][0] = m;
    }
#if CS > 1
    // kv is free here: o of split vs > 0 at [vs][head quad][dim pair] as 4 float2 = 2 uint4, l alongside.
    if (vs > 0)
    {
        uint b = ((vs * (G / 4) + vq) * (HD / 2) + dp) * 2u;
        kv4_store(b, uint4(asuint(o[0]), asuint(o[1])));
        kv4_store(b + 1, uint4(asuint(o[2]), asuint(o[3])));
        if (dp == 0)
        {
            kv4_store((CS * (G / 4) * (HD / 2)) * 2u + vs * (G / 4) + vq, asuint(l));
        }
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    if (vs == 0)
    {
#if CS > 1
        [unroll]
        for (uint v1 = 1; v1 < CS; v1++)
        {
            uint b = ((v1 * (G / 4) + vq) * (HD / 2) + dp) * 2u;
            uint4 a0 = kv4(b), a1 = kv4(b + 1);
            o[0] += asfloat(a0.xy);
            o[1] += asfloat(a0.zw);
            o[2] += asfloat(a1.xy);
            o[3] += asfloat(a1.zw);
            l += asfloat(kv4((CS * (G / 4) * (HD / 2)) * 2u + v1 * (G / 4) + vq));
        }
#endif
        [unroll]
        for (uint h2 = 0; h2 < 4; h2++)
        {
            uint head = g * G + 4u * vq + h2;
            uint out_base = ((t * n_head + head) * n_chunks + c) * (HD + 2u) * 4u;
            Part.Store2(out_base + dp * 8u, asuint(o[h2]));
            if (dp == 0)
            {
                Part.Store2(out_base + HD * 4u, asuint(float2(ss[4u * vq + h2][0], l[h2])));
            }
        }
    }
}
