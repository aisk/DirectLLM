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
