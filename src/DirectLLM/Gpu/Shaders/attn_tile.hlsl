// Tiled GQA attention for prefill batches: one group per (KV head, key chunk, query tile of TQ tokens). The R = TQ x G
// query rows of a tile (G = query heads per KV head) share each staged K/V tile, so a K/V row is read from memory
// once per TQ tokens and KV head (attn_group.hlsl reads it once per token and KV head, attn.hlsl once per token and
// query head). Partial results per (row, chunk) go to the layout of attn.hlsl for attn_combine.hlsl.
// Two key sets:
//  - dense (default): causal, token t (position pos0 + t) attends to slots [0, pos0 + t];
//  - SPARSE: the tile's key list LIST[tile][0, LCNT[tile]) (cache slots, the union of its tokens' selections) and a
//    bit mask per token, MASK[t][word]: bit i of word w set when token t attends to list entry 32 w + i. One list per
//    tile is the row-list grouping of llama.cpp's sparse prefill (8 adjacent tokens' selections in one list).
// Per tile of TK keys (K, then V, staged in groupshared memory as fp16; fp32 staging was 1.6x slower on the RX 6800
// and its compiles gave wrong results for several tile shapes there, while WARP ran them right):
//  1. scores: thread (row r, dim slice ds, key subset ks) dots its query dims (in registers, scale folded in) with
//     keys ks + (SK / DS) k. The threads of a wave hold consecutive rows of the same slice and keys, so every K read
//     is one address for the whole wave (a broadcast, whatever the wave size). With DS > 1 the slices' sums meet in
//     groupshared memory;
//  2. softmax: thread (r, j) masks keys j + SK k, the row's tile maximum is taken over the SK threads of the row in
//     groupshared memory (no wave intrinsics: the kernel is correct for any wave size and lane layout); each of
//     them keeps the row's running max m, writes p = exp(s - m) to groupshared memory and the rescale factor stays
//     in its registers;
//  3. P.V: thread (r, j) accumulates output dims [j OD, j OD + OD) over every key of the tile (one p read and OD / 8
//     broadcast V reads per key), and the running sum l of its row.
// Causal skipping: a group whose chunk starts past the tile's last position runs no tile and writes an empty partial
// (m = -1e30, l = 0, o = 0), which attn_combine.hlsl weighs by 0; so does a SPARSE group past its tile's list.
// Keys past the chunk end repeat the last key and get p = 0. Every row of a tile gets its own causal limit or mask.
// Define HD (head dim), G (query heads per KV head), TQ (tokens per tile), TK (keys per staged tile), SK (threads per
// row), DS (dim slices in the scores), SPARSE (0 or 1), WAVE (0: unpinned; 4..128: [WaveSize(WAVE)]
// under cs_6_6, a pin for speed only, nothing depends on it). THREADS = TQ * G * SK.
// Constants: n_head, kv_dim, q_dim, chunk_len (a multiple of TK; of 32 with SPARSE), n_chunks, scale (float bits),
// n_tokens, pos0 (dense), list_stride (SPARSE, a multiple of 32). Grid: (n_kv, n_chunks, ceil(n_tokens / TQ)).
// Bindings: t0 = Q fp32 [n][q_dim], t1 = K cache fp16 [slots][kv_dim], t2 = V cache fp16; SPARSE: t3 = LIST uint
// [tiles][list_stride], t4 = LCNT uint [tiles], t5 = MASK uint [n][list_stride / 32];
// u0 = partials fp32 [n][n_head][n_chunks][HD + 2] (o[HD], m, l).
#include "common.hlsl"

#if !defined(HD) || !defined(G) || !defined(TQ) || !defined(TK) || !defined(SK) || !defined(DS)
#error HD, G, TQ, TK, SK and DS must be defined
#endif
#ifndef SPARSE
#define SPARSE 0
#endif
#ifndef WAVE
#define WAVE 0
#endif
#ifndef DOT2
#define DOT2 0
#endif
#if DOT2 && !(defined(NATIVE16) && NATIVE16)
#error DOT2 needs NATIVE16=1 (native 16-bit types) and shader model 6.4
#endif
// The low half of a query value is stored scaled by LO_SCALE, so it stays a normal fp16 down to |q| ~ 3e-5.
#define LO_SCALE 4096.0

#define R (TQ * G)
#define THREADS (R * SK)
#define KSN (SK / DS)
#define SKEYS (TK / KSN)
#define MKEYS (TK / SK)
#define QD (HD / DS)
#define OD (HD / SK)
#define U4 (HD / 8)
#define LOADS ((TK * U4 + THREADS - 1) / THREADS)
#define NEG_BIG (-1e30)

#if HD % 8 != 0
#error HD must be a multiple of 8
#endif
#if THREADS > 256
#error TQ * G * SK must be at most 256 (larger groups share a register file the shapes here need)
#endif
#if SK % DS != 0 || TK % KSN != 0 || TK % SK != 0
#error SK must be a multiple of DS, and TK a multiple of SK
#endif
#if QD % 8 != 0 || OD % 8 != 0
#error HD / DS and HD / SK must be multiples of 8
#endif
// Registers a thread holds across a tile, estimated as AttnTileConfig.Registers: shapes past the register file
// spill, and such compiles gave wrong results on the RX 6800.
#if QD > 128 || QD + 2 * OD + SKEYS + 8 * LOADS + 24 > 240
#error the tile shape needs too many registers a thread (at most 128 query dims and an estimate of 240)
#endif
#if SPARSE && (TK > 32 || 32 % TK != 0)
#error SPARSE needs TK to divide 32 (one mask word per tile)
#endif
#if WAVE != 0 && WAVE != 4 && WAVE != 8 && WAVE != 16 && WAVE != 32 && WAVE != 64 && WAVE != 128
#error WAVE must be 0 or a power of two from 4 to 128
#endif

cbuffer Constants : register(b0)
{
    uint n_head;
    uint kv_dim;
    uint q_dim;
    uint chunk_len;
    uint n_chunks;
    uint scale_bits;
    uint n_tokens;
    uint pos0;
    uint list_stride;
};

ByteAddressBuffer Q : register(t0);
ByteAddressBuffer KC : register(t1);
ByteAddressBuffer VC : register(t2);
#if SPARSE
ByteAddressBuffer LIST : register(t3);
ByteAddressBuffer LCNT : register(t4);
ByteAddressBuffer MASK : register(t5);
#endif
RWByteAddressBuffer Part : register(u0);

// The staged K or V tile as fp16, row c = key j0 + c (U4 uint4 of 8 values each).
groupshared uint4 kvs[TK * U4];

float4 lo4(uint2 v)
{
    return float4(half_lo(v.x), half_hi(v.x), half_lo(v.y), half_hi(v.y));
}

#if DOT2
// The two fp16 values of a dword.
half2 h2(uint v)
{
    return half2(asfloat16((uint16_t)(v & 0xFFFFu)), asfloat16((uint16_t)(v >> 16)));
}
#endif
groupshared float ps[TK * R];  // p [key][row]
groupshared float rm[SK * R];  // tile maxima [thread of the row][row]
#if DS > 1
groupshared float sp[DS * TK * R]; // score slices [slice][key][row]
#endif

// The K and V rows of tile [j0, j0 + TK) this thread copies (uint4 elements gi + k * THREADS of the tile's TK x U4),
// rows past `end` clamped to the last key.
void load_tile(uint qt, uint g, uint gi, uint j0, uint end, out uint4 kr[LOADS], out uint4 vr[LOADS])
{
    [unroll]
    for (uint k = 0; k < LOADS; k++)
    {
        uint e = min(gi + k * THREADS, TK * U4 - 1u);
        uint idx = min(j0 + e / U4, end - 1u);
#if SPARSE
        uint slot = LIST.Load((qt * list_stride + idx) * 4u);
#else
        uint slot = idx;
#endif
        uint addr = (slot * kv_dim + g * HD) * 2u + (e % U4) * 16u;
        kr[k] = KC.Load4(addr);
        vr[k] = VC.Load4(addr);
    }
}

void stage(uint gi, uint4 v[LOADS])
{
    [unroll]
    for (uint k = 0; k < LOADS; k++)
    {
        uint e = gi + k * THREADS;
        if ((TK * U4) % THREADS == 0 || e < TK * U4)
        {
            kvs[e] = v[k];
        }
    }
}

#if WAVE > 0
[WaveSize(WAVE)]
#endif
[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint g = gid.x;
    uint c = gid.y;
    uint qt = gid.z;
    // Row r = (token tq of the tile, head h of the group); thread j of the row.
    uint r = gi % R;
    uint j = gi / R;
    uint tq = r / G;
    uint h = r % G;
    uint t0 = qt * TQ;
    uint t = min(t0 + tq, n_tokens - 1u);
    uint head = g * G + h;
    uint start = c * chunk_len;
#if SPARSE
    uint end = min(start + chunk_len, LCNT.Load(qt * 4u));
    uint mask_row = t * (list_stride / 32u);
#else
    uint t_last = min(t0 + TQ, n_tokens) - 1u;
    uint end = min(start + chunk_len, pos0 + t_last + 1u);
    uint row_end = min(end, pos0 + t + 1u);
#endif

    float m = NEG_BIG;
    float l = 0;
    float4 o[OD / 4];
    [unroll] for (uint i0 = 0; i0 < OD / 4; i0++) o[i0] = 0;

    if (start < end)
    {
        // Score role: dim slice ds, key subset ks.
        uint ds = j % DS;
        uint ks = j / DS;
        float scale = asfloat(scale_bits);
        uint qa = (t * q_dim + head * HD + ds * QD) * 4u;
#if DOT2
        // q = qh + ql / LO_SCALE, both fp16: the scores take two packed fp16 dot products per pair of dims.
        half2 qh[QD / 2], ql[QD / 2];
        [unroll]
        for (uint i1 = 0; i1 < QD / 4; i1++)
        {
            float4 a = asfloat(Q.Load4(qa + i1 * 16u)) * scale;
            half4 hi = (half4)a;
            half4 lo = (half4)((a - (float4)hi) * LO_SCALE);
            qh[2 * i1] = hi.xy;
            qh[2 * i1 + 1] = hi.zw;
            ql[2 * i1] = lo.xy;
            ql[2 * i1 + 1] = lo.zw;
        }
#else
        float4 q[QD / 4];
        [unroll]
        for (uint i1 = 0; i1 < QD / 4; i1++)
        {
            q[i1] = asfloat(Q.Load4(qa + i1 * 16u)) * scale;
        }
#endif

        uint4 kr[LOADS], vr[LOADS];
        load_tile(qt, g, gi, start, end, kr, vr);
#if SPARSE
        uint mw = MASK.Load((mask_row + start / 32u) * 4u);
#endif
        for (uint j0 = start; j0 < end; j0 += TK)
        {
            stage(gi, kr);
            GroupMemoryBarrierWithGroupSync();

            float s[SKEYS];
#if DOT2
            float sl[SKEYS];
            [unroll] for (uint k0 = 0; k0 < SKEYS; k0++) { s[k0] = 0; sl[k0] = 0; }
            [unroll]
            for (uint i2 = 0; i2 < QD / 8; i2++)
            {
                [unroll]
                for (uint k1 = 0; k1 < SKEYS; k1++)
                {
                    uint4 hk = kvs[(ks + KSN * k1) * U4 + ds * (QD / 8) + i2];
                    half2 k2[4] = { h2(hk.x), h2(hk.y), h2(hk.z), h2(hk.w) };
                    [unroll]
                    for (uint e2 = 0; e2 < 4; e2++)
                    {
                        s[k1] = dot2add(qh[4 * i2 + e2], k2[e2], s[k1]);
                        sl[k1] = dot2add(ql[4 * i2 + e2], k2[e2], sl[k1]);
                    }
                }
            }
            [unroll] for (uint k6 = 0; k6 < SKEYS; k6++) s[k6] += sl[k6] * (1.0 / LO_SCALE);
#else
            [unroll] for (uint k0 = 0; k0 < SKEYS; k0++) s[k0] = 0;
            [unroll]
            for (uint i2 = 0; i2 < QD / 8; i2++)
            {
                [unroll]
                for (uint k1 = 0; k1 < SKEYS; k1++)
                {
                    uint4 hk = kvs[(ks + KSN * k1) * U4 + ds * (QD / 8) + i2];
                    s[k1] += dot(q[2 * i2], lo4(hk.xy)) + dot(q[2 * i2 + 1], lo4(hk.zw));
                }
            }
#endif
            // The softmax role's keys j + SK k (with DS = 1 the score keys themselves).
            float sv[MKEYS];
#if DS > 1
            [unroll]
            for (uint k2 = 0; k2 < SKEYS; k2++)
            {
                sp[(ds * TK + ks + KSN * k2) * R + r] = s[k2];
            }
            GroupMemoryBarrierWithGroupSync();
            [unroll]
            for (uint k3 = 0; k3 < MKEYS; k3++)
            {
                float a = 0;
                [unroll] for (uint d0 = 0; d0 < DS; d0++) a += sp[(d0 * TK + j + SK * k3) * R + r];
                sv[k3] = a;
            }
#else
            [unroll] for (uint k3 = 0; k3 < MKEYS; k3++) sv[k3] = s[k3];
#endif
            float lmax = NEG_BIG;
            [unroll]
            for (uint k4 = 0; k4 < MKEYS; k4++)
            {
                uint key = j + SK * k4;
#if SPARSE
                bool ok = j0 + key < end && ((mw >> (j0 % 32u + key)) & 1u) != 0;
#else
                bool ok = j0 + key < row_end;
#endif
                sv[k4] = ok ? sv[k4] : NEG_BIG;
                lmax = max(lmax, sv[k4]);
            }
            rm[j * R + r] = lmax;
            GroupMemoryBarrierWithGroupSync();

            float tmax = NEG_BIG;
            [unroll] for (uint j1 = 0; j1 < SK; j1++) tmax = max(tmax, rm[j1 * R + r]);
            float new_m = max(m, tmax);
            float f = exp(m - new_m);
            m = new_m;
            [unroll]
            for (uint k5 = 0; k5 < MKEYS; k5++)
            {
                ps[(j + SK * k5) * R + r] = sv[k5] > 0.5 * NEG_BIG ? exp(sv[k5] - new_m) : 0.0;
            }
            // Every K read is done (the barrier above): V replaces K, and the next tile's loads are issued.
            stage(gi, vr);
            if (j0 + TK < end)
            {
                load_tile(qt, g, gi, j0 + TK, end, kr, vr);
#if SPARSE
                mw = MASK.Load((mask_row + (j0 + TK) / 32u) * 4u);
#endif
            }
            GroupMemoryBarrierWithGroupSync();

            float psum = 0;
            float4 acc[OD / 4];
            [unroll] for (uint i3 = 0; i3 < OD / 4; i3++) acc[i3] = 0;
            [unroll]
            for (uint c1 = 0; c1 < TK; c1++)
            {
                float p = ps[c1 * R + r];
                psum += p;
                [unroll]
                for (uint i4 = 0; i4 < OD / 8; i4++)
                {
                    uint4 hv = kvs[c1 * U4 + j * (OD / 8) + i4];
                    acc[2 * i4] += p * lo4(hv.xy);
                    acc[2 * i4 + 1] += p * lo4(hv.zw);
                }
            }
            l = l * f + psum;
            [unroll] for (uint i5 = 0; i5 < OD / 4; i5++) o[i5] = o[i5] * f + acc[i5];
            GroupMemoryBarrierWithGroupSync();
        }
    }

    if (t0 + tq < n_tokens)
    {
        uint base = ((t * n_head + head) * n_chunks + c) * (HD + 2u) * 4u;
        [unroll]
        for (uint i6 = 0; i6 < OD / 4; i6++)
        {
            Part.Store4(base + (j * OD + 4u * i6) * 4u, asuint(o[i6]));
        }
        if (j == 0)
        {
            Part.Store2(base + HD * 4u, asuint(float2(m, l)));
        }
    }
}
