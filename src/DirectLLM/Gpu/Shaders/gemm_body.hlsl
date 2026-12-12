// Tiled GEMM with fused weight dequant (see gemm.hlsl), shared with
// gemm_expert.hlsl. Needs M, N, K, X, Y, BM, BN, WTYPE, ACC and the wld* loads.
// Row hooks (gemm_expert.hlsl overrides them): local tile row r of the tile
// starting at m0 is valid, reads X row GEMM_X_ROW and writes Y row GEMM_Y_ROW.
#ifndef GEMM_PROLOGUE
#define GEMM_PROLOGUE(gid, gi)
#define GEMM_ROW_VALID(m0, r) ((m0) + (r) < M)
#define GEMM_X_ROW(m0, r) ((m0) + (r))
#define GEMM_Y_ROW(m0, r) ((m0) + (r))
#endif
// K range of a group and the byte offset of its Y (split-K, see gemm.hlsl).
#ifndef GEMM_K_BEGIN
#define GEMM_K_BEGIN(gid) 0u
#define GEMM_K_END(gid) K
#define GEMM_Y_BASE(gid) 0u
#endif

#include "wload.hlsl"
// The low-bit and legacy types' helpers, only where used (declaring unused helpers has slowed DXC's GEMM code).
#if WTYPE == 3 || WTYPE == 6 || WTYPE == 7 || WTYPE == 10 || WTYPE == 11 || WTYPE == 16 || WTYPE == 17 || WTYPE == 18 || WTYPE == 20 || WTYPE == 21 || WTYPE == 22 || WTYPE == 23 || WTYPE == 39
#include "wload_bytes.hlsl"
#include "quant_lowbit.hlsl"
#endif
#if WTYPE == 16 || WTYPE == 17 || WTYPE == 18 || WTYPE == 21 || WTYPE == 22
#include "iq_tables.hlsl"
#endif

// [k][m] and [k][n]: the inner loop reads a row of each.
groupshared float Xs[BK][BM];
groupshared float Ws[BK][BN];

// Elements k0 + 8*part .. +7 of W row `row` (k0 a multiple of 32).
void dequant8(uint row, uint k0, uint part, out float4 lo, out float4 hi)
{
#if WTYPE == 0
    uint addr = WB + (row * K + k0 + part * 8u) * 4u;
    lo = asfloat(wld4(addr));
    hi = asfloat(wld4(addr + 16u));
#elif WTYPE == 1
    uint4 h = wld4(WB + (row * K + k0 + part * 8u) * 2u);
    lo = float4(half_lo(h.x), half_hi(h.x), half_lo(h.y), half_hi(h.y));
    hi = float4(half_lo(h.z), half_hi(h.z), half_lo(h.w), half_hi(h.w));
#elif WTYPE == 30
    uint4 h = wld4(WB + (row * K + k0 + part * 8u) * 2u);
    lo = float4(bf16_lo(h.x), bf16_hi(h.x), bf16_lo(h.y), bf16_hi(h.y));
    hi = float4(bf16_lo(h.z), bf16_hi(h.z), bf16_lo(h.w), bf16_hi(h.w));
#elif WTYPE == 2
    // Q4_0: parts 0, 1 are the low nibbles of qs[0..7], qs[8..15] (elements 0-15), parts 2, 3 the high ones.
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 18u;
    float d = wload_half_a2(base);
    uint2 q = wload8_a2(base + 2u + (part & 1u) * 8u);
    bool high = part >= 2u;
    lo = d * ((high ? hi_nibbles(q.x) : lo_nibbles(q.x)) - 8.0);
    hi = d * ((high ? hi_nibbles(q.y) : lo_nibbles(q.y)) - 8.0);
#elif WTYPE == 8
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 34u;
    float d = wload_half_a2(base);
    uint2 q = wload8_a2(base + 2u + part * 8u);
    lo = d * s8x4(q.x);
    hi = d * s8x4(q.y);
#elif WTYPE == 12
    uint nb = K / 256u;
    uint b = k0 / 256u;
    uint s = (k0 % 256u) / 32u;
    uint base = WB + (row * nb + b) * 144u;
    uint4 h = wld4(base);
    float sc, m;
    scale_min_k4(s, h.yzw, sc, m);
    float scale = half_lo(h.x) * sc;
    float bias = half_hi(h.x) * m;
    uint2 q = wld2(base + 16u + 32u * (s / 2u) + part * 8u);
    bool high = (s & 1u) != 0;
    lo = scale * (high ? hi_nibbles(q.x) : lo_nibbles(q.x)) - bias;
    hi = scale * (high ? hi_nibbles(q.y) : lo_nibbles(q.y)) - bias;
#elif WTYPE == 13
    uint nb = K / 256u;
    uint b = k0 / 256u;
    uint s = (k0 % 256u) / 32u;
    uint base = WB + (row * nb + b) * 176u;
    uint4 h = wld4(base);
    float sc, m;
    scale_min_k4(s, h.yzw, sc, m);
    float scale = half_lo(h.x) * sc;
    float bias = half_hi(h.x) * m;
    uint2 q = wld2(base + 48u + 32u * (s / 2u) + part * 8u);
    uint2 qh = wld2(base + 16u + part * 8u);
    bool high = (s & 1u) != 0;
    uint q0 = ((high ? (q.x >> 4) : q.x) & 0x0F0F0F0Fu) | (((qh.x >> s) & 0x01010101u) << 4);
    uint q1 = ((high ? (q.y >> 4) : q.y) & 0x0F0F0F0Fu) | (((qh.y >> s) & 0x01010101u) << 4);
    lo = scale * u8x4(q0) - bias;
    hi = scale * u8x4(q1) - bias;
#elif WTYPE == 3
    // Q4_1: as Q4_0 with a min: d * nibble + m.
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 20u;
    uint dm = wld(base);
    uint2 q = wld2(base + 4u + (part & 1u) * 8u);
    bool high = part >= 2u;
    lo = half_lo(dm) * (high ? hi_nibbles(q.x) : lo_nibbles(q.x)) + half_hi(dm);
    hi = half_lo(dm) * (high ? hi_nibbles(q.y) : lo_nibbles(q.y)) + half_hi(dm);
#elif WTYPE == 6 || WTYPE == 7
    // Q5_0 / Q5_1: element 8 part + i has the fifth bit 8 part + i of qh (parts 2, 3 are the high nibbles).
#if WTYPE == 6
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 22u;
    float d = wload_half_a2(base);
    float m = -16.0 * d;
    uint qh = wload8_a2(base + 2u).x;
    uint2 q = wload8_a2(base + 6u + (part & 1u) * 8u);
#else
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 24u;
    uint dm = wld(base);
    float d = half_lo(dm);
    float m = half_hi(dm);
    uint qh = wld(base + 4u);
    uint2 q = wld2(base + 8u + (part & 1u) * 8u);
#endif
    bool high = part >= 2u;
    uint hb = qh >> (8u * part);
    lo = d * ((high ? hi_nibbles(q.x) : lo_nibbles(q.x)) + 16.0 * bits4(hb, 0u)) + m;
    hi = d * ((high ? hi_nibbles(q.y) : lo_nibbles(q.y)) + 16.0 * bits4(hb, 4u)) + m;
#elif WTYPE == 20 || WTYPE == 39
    // IQ4_NL / MXFP4: nibbles into a 16-level table, low nibbles are elements 0-15.
    bool high = part >= 2u;
#if WTYPE == 20
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 18u;
    float d = wload_half_a2(base);
    uint2 q = wload8_a2(base + 2u + (part & 1u) * 8u);
    lo = d * (high ? iq4_hi(q.x) : iq4_lo(q.x));
    hi = d * (high ? iq4_hi(q.y) : iq4_lo(q.y));
#else
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 17u;
    float d = e8m0_half(wld_byte(base));
    uint2 q = wload8_a1(base + 1u + (part & 1u) * 8u);
    lo = d * (high ? fp4_hi(q.x) : fp4_lo(q.x));
    hi = d * (high ? fp4_hi(q.y) : fp4_lo(q.y));
#endif
#elif WTYPE == 10
    // Q2_K: element 32k + l of half h is (qs[32h + l] >> 2k) & 3, scale byte 8h + 2k + l / 16.
    uint nb = K / 256u;
    uint kb = k0 % 256u;
    uint h = kb / 128u;
    uint k = (kb % 128u) / 32u;
    uint base = WB + (row * nb + k0 / 256u) * 84u;
    uint dm = wld(base + 80u);
    uint s = wld_byte(base + 8u * h + 2u * k + part / 2u);
    uint2 q = wld2(base + 16u + 32u * h + 8u * part);
    float scale = half_lo(dm) * float(s & 0xFu);
    float bias = half_hi(dm) * float(s >> 4);
    lo = scale * u8x4((q.x >> (2u * k)) & 0x03030303u) - bias;
    hi = scale * u8x4((q.y >> (2u * k)) & 0x03030303u) - bias;
#elif WTYPE == 11
    // Q3_K: Q2_K's low bits, minus 4 where bit 4h + k of hmask[l] is clear, 6-bit scales minus 32.
    uint nb = K / 256u;
    uint kb = k0 % 256u;
    uint h = kb / 128u;
    uint k = (kb % 128u) / 32u;
    uint base = WB + (row * nb + k0 / 256u) * 110u;
    uint2 q = wload8_a2(base + 32u + 32u * h + 8u * part);
    uint2 m = wload8_a2(base + 8u * part);
    uint2 s01 = wload8_a2(base + 96u);
    uint s2 = wload8_a2(base + 104u).x;
    float scale = wload_half_a2(base + 108u) * scale_q3k(8u * h + 2u * k + part / 2u, s01.x, s01.y, s2);
    uint hs = 4u * h + k;
    lo = scale * (u8x4((q.x >> (2u * k)) & 0x03030303u) - 4.0 * u8x4((~m.x >> hs) & 0x01010101u));
    hi = scale * (u8x4((q.y >> (2u * k)) & 0x03030303u) - 4.0 * u8x4((~m.y >> hs) & 0x01010101u));
#elif WTYPE == 23
    // IQ4_XS: group ib = (k0 % 256) / 32 with a 6-bit scale minus 32, IQ4_NL levels.
    uint nb = K / 256u;
    uint ib = (k0 % 256u) / 32u;
    uint base = WB + (row * nb + k0 / 256u) * 136u;
    uint2 hd = wld2(base);
    uint ls = ((hd.y >> (8u * (ib / 2u) + 4u * (ib & 1u))) & 0xFu) | (((hd.x >> (16u + 2u * ib)) & 3u) << 4);
    float d = half_lo(hd.x) * float(int(ls) - 32);
    uint2 q = wld2(base + 8u + 16u * ib + (part & 1u) * 8u);
    bool high = part >= 2u;
    lo = d * (high ? iq4_hi(q.x) : iq4_lo(q.x));
    hi = d * (high ? iq4_hi(q.y) : iq4_lo(q.y));
#elif WTYPE == 16 || WTYPE == 17 || WTYPE == 22
    // IQ2: part = grid entry l (8 elements) of group ib.
    uint nb = K / 256u;
    uint ib = (k0 % 256u) / 32u;
    uint l = part;
#if WTYPE == 16
    uint base = WB + (row * nb + k0 / 256u) * 66u;
    uint2 v = wload8_a2(base + 2u + 8u * ib);
    uint2 g = iq2xxs_grid[(v.x >> (8u * l)) & 0xFFu];
    uint sg = ksigns((v.y >> (7u * l)) & 127u);
    float db = wload_half_a2(base) * (0.5 + float(v.y >> 28)) * 0.25;
#elif WTYPE == 17
    uint base = WB + (row * nb + k0 / 256u) * 74u;
    uint e = wld_u16(base + 2u + 8u * ib + 2u * l);
    uint2 g = iq2xs_grid[e & 511u];
    uint sg = ksigns(e >> 9);
    uint sc = wld_byte(base + 66u + ib);
    float db = wload_half_a2(base) * (0.5 + float(l < 2u ? sc & 0xFu : sc >> 4)) * 0.25;
#else
    uint base = WB + (row * nb + k0 / 256u) * 82u;
    uint qh = wld_byte(base + 66u + ib);
    uint2 g = iq2s_grid[wld_byte(base + 2u + 4u * ib + l) | ((qh << (8u - 2u * l)) & 0x300u)];
    uint sg = wld_byte(base + 34u + 4u * ib + l);
    uint sc = wld_byte(base + 74u + ib);
    float db = wload_half_a2(base) * (0.5 + float(l < 2u ? sc & 0xFu : sc >> 4)) * 0.25;
#endif
    lo = db * signed4(g.x, sg);
    hi = db * signed4(g.y, sg >> 4);
#elif WTYPE == 18 || WTYPE == 21
    // IQ3: part = index pair l (8 elements) of group ib.
    uint nb = K / 256u;
    uint ib = (k0 % 256u) / 32u;
    uint l = part;
#if WTYPE == 18
    uint base = WB + (row * nb + k0 / 256u) * 98u;
    uint pair = wld_u16(base + 2u + 8u * ib + 2u * l);
    uint aux = wload8_a2(base + 66u + 4u * ib).x;
    uint g1 = iq3xxs_grid[pair & 0xFFu];
    uint g2 = iq3xxs_grid[pair >> 8];
    uint sg = ksigns((aux >> (7u * l)) & 127u);
    float db = wload_half_a2(base) * (0.5 + float(aux >> 28)) * 0.5;
#else
    uint base = WB + (row * nb + k0 / 256u) * 110u;
    uint pair = wld_u16(base + 2u + 8u * ib + 2u * l);
    uint h = wld_byte(base + 66u + ib);
    uint g1 = iq3s_grid[(pair & 0xFFu) | ((h << (8u - 2u * l)) & 256u)];
    uint g2 = iq3s_grid[(pair >> 8) | ((h << (7u - 2u * l)) & 256u)];
    uint sg = wld_byte(base + 74u + 4u * ib + l);
    uint sc = wld_byte(base + 106u + ib / 2u);
    float db = wload_half_a2(base) * float(1u + 2u * ((sc >> (4u * (ib & 1u))) & 0xFu));
#endif
    lo = db * signed4(g1, sg);
    hi = db * signed4(g2, sg >> 4);
#else // Q6_K
    uint nb = K / 256u;
    uint b = k0 / 256u;
    uint kb = k0 % 256u;
    uint n = kb / 128u;
    uint qd = (kb % 128u) / 32u;
    uint base = WB + (row * nb + b) * 210u;
    uint2 ql = wload8_a2(base + 64u * n + 32u * (qd & 1u) + part * 8u);
    uint2 qh = wload8_a2(base + 128u + 32u * n + part * 8u);
    uint is = part / 2u + 2u * qd;
    uint scw = wld((base + 192u + 8u * n + is) & ~3u);
    uint sbyte = (scw >> (8u * ((base + 192u + 8u * n + is) & 3u))) & 0xFFu;
    float d = wload_half_a2(base + 208u) * float(int(sbyte << 24) >> 24);
    uint lsh = qd >= 2u ? 4u : 0u;
    uint hsh = 2u * qd;
    uint q0 = ((ql.x >> lsh) & 0x0F0F0F0Fu) | (((qh.x >> hsh) & 0x03030303u) << 4);
    uint q1 = ((ql.y >> lsh) & 0x0F0F0F0Fu) | (((qh.y >> hsh) & 0x03030303u) << 4);
    lo = d * (u8x4(q0) - 32.0);
    hi = d * (u8x4(q1) - 32.0);
#endif
}

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint tx = gi % 16u;
    uint ty = gi / 16u;
    uint n0 = gid.x * BN;
    uint m0 = gid.y * BM;
    GEMM_PROLOGUE(gid, gi);

    float acc[TM][TN];
    [unroll] for (uint i = 0; i < TM; i++)
        [unroll] for (uint j = 0; j < TN; j++)
            acc[i][j] = 0;

    uint kEnd = GEMM_K_END(gid);
    for (uint k0 = GEMM_K_BEGIN(gid); k0 < kEnd; k0 += BK)
    {
        // X tile: BM rows x 32 columns, 8 floats per (thread, pass); 64 rows per pass.
        [unroll]
        for (uint p = 0; p < (BM + 63) / 64; p++)
        {
            uint r = gi / 4u + 64u * p;
            uint c = (gi % 4u) * 8u;
            if (r < BM)
            {
                float4 a = 0, b = 0;
                if (GEMM_ROW_VALID(m0, r))
                {
                    uint addr = (GEMM_X_ROW(m0, r) * K + k0 + c) * 4u;
                    a = asfloat(X.Load4(addr));
                    b = asfloat(X.Load4(addr + 16u));
                }
                Xs[c + 0][r] = a.x; Xs[c + 1][r] = a.y; Xs[c + 2][r] = a.z; Xs[c + 3][r] = a.w;
                Xs[c + 4][r] = b.x; Xs[c + 5][r] = b.y; Xs[c + 6][r] = b.z; Xs[c + 7][r] = b.w;
            }
        }

        // W tile: BN rows x 32 dequantized values.
        [unroll]
        for (uint p2 = 0; p2 < BN / 64; p2++)
        {
            uint r = gi / 4u + 64u * p2;
            uint part = gi % 4u;
            float4 lo = 0, hi = 0;
            if (n0 + r < N)
            {
                dequant8(n0 + r, k0, part, lo, hi);
            }
            uint c = part * 8u;
            Ws[c + 0][r] = lo.x; Ws[c + 1][r] = lo.y; Ws[c + 2][r] = lo.z; Ws[c + 3][r] = lo.w;
            Ws[c + 4][r] = hi.x; Ws[c + 5][r] = hi.y; Ws[c + 6][r] = hi.z; Ws[c + 7][r] = hi.w;
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint k = 0; k < BK; k++)
        {
            float a[TM];
            float w[TN];
            [unroll] for (uint i2 = 0; i2 < TM; i2++) a[i2] = Xs[k][ty + 16u * i2];
            [unroll] for (uint j2 = 0; j2 < TN; j2++) w[j2] = Ws[k][tx + 16u * j2];
            [unroll] for (uint i3 = 0; i3 < TM; i3++)
                [unroll] for (uint j3 = 0; j3 < TN; j3++)
                    acc[i3][j3] = mad(a[i3], w[j3], acc[i3][j3]);
        }
        GroupMemoryBarrierWithGroupSync();
    }

    [unroll]
    for (uint i4 = 0; i4 < TM; i4++)
    {
        uint lr = ty + 16u * i4;
        if (!GEMM_ROW_VALID(m0, lr))
        {
            continue;
        }
        uint m = GEMM_Y_ROW(m0, lr);
        [unroll]
        for (uint j4 = 0; j4 < TN; j4++)
        {
            uint n = n0 + tx + 16u * j4;
            if (n < N)
            {
                float v = acc[i4][j4];
                uint addr = GEMM_Y_BASE(gid) + (m * N + n) * 4u;
#if ACC
                v += asfloat(Y.Load(addr));
#endif
                Y.Store(addr, asuint(v));
            }
        }
    }
}
