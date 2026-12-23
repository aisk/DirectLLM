// Int8 tiled GEMM (see gemm_q8.hlsl), shared with gemm_q8_expert.hlsl. Needs M, N, K, ds_off, XQ, Y, BM, BN,
// WTYPE, ACC and the wld* loads; the row and K-range hooks are those of gemm_body.hlsl.
//
// Per 32-element block of K, X comes quantized (quant_q8_1.hlsl: int8 q_x, scale d_x, s_x = d_x * sum(q_x)) and
// each W row's block is unpacked to int8 q_w with a scale d_w (and a min m_w for Q4_K / Q5_K, two scales of 16
// elements for Q6_K), so that
//     y += d_x * d_w * sum(q_x * q_w) - m_w * s_x
// with the integer sum from dot4add_i8packed (SM 6.4), as llama.cpp's mmq kernels do.
#ifndef GEMM_PROLOGUE
#define GEMM_PROLOGUE(gid, gi)
#define GEMM_ROW_VALID(m0, r) ((m0) + (r) < M)
#define GEMM_X_ROW(m0, r) ((m0) + (r))
#define GEMM_Y_ROW(m0, r) ((m0) + (r))
#endif
#ifndef GEMM_Y_STRIDE
#define GEMM_Y_STRIDE N
#endif
#ifndef GEMM_K_BEGIN
#define GEMM_K_BEGIN(gid) 0u
#define GEMM_K_END(gid) K
#define GEMM_Y_BASE(gid) 0u
#endif

#define TM (BM / 16)
#define TN (BN / 16)
// Rows of the thread's TM whose integer sums are live at once (fewer than TM was slower on the RX 6800).
#ifndef IH
#define IH TM
#endif
#if BM % 16 != 0 || BM < 16 || BM > 128
#error BM must be a multiple of 16, at most 128
#endif
#if BN % 64 != 0 || BN > 128
#error BN must be 64 or 128 (W tiles load 64 rows per pass)
#endif
#if WTYPE != 2 && WTYPE != 8 && WTYPE != 12 && WTYPE != 13 && WTYPE != 14 && WTYPE != 20
#error unsupported WTYPE (Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL)
#endif

// Q6_K has a scale per 16 elements: two sub-blocks per 32-element block. Q4_K and Q5_K have a min.
#if WTYPE == 14
#define NSUB 2
#else
#define NSUB 1
#endif
#if WTYPE == 12 || WTYPE == 13
#define WMIN 1
#else
#define WMIN 0
#endif

#include "wload.hlsl"

// [k / 4][m] and [k / 4][n] packed int8, rows padded by 4 dwords so that the tile stores do not conflict on banks.
#define XS (BM + 4)
#define WS (BN + 4)
// NB blocks of 32 per stage (one barrier pair).
#ifndef NB
#define NB 2
#endif
groupshared uint Xq[NB * 8 * XS];
groupshared float2 Xds[NB * BM];
groupshared uint Wq[NB * 8 * WS];
groupshared float Wd[NB * NSUB * BN];
#if WMIN
groupshared float Wm[NB * BN];
#endif

// Bytes v - c for unsigned bytes v and c < 0x80 (no borrow between bytes): signed int8 results.
uint sub_bytes(uint v, uint c)
{
    return ((v | 0x80808080u) - c) ^ 0x80808080u;
}

#if WTYPE == 20
static const int kvalues_iq4nl_i8[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

// IQ4_NL levels of the 4 nibbles (low nibble of each byte) of v as packed int8.
uint iq4_bytes(uint v)
{
    return (uint(kvalues_iq4nl_i8[v & 0xFu]) & 0xFFu) | ((uint(kvalues_iq4nl_i8[(v >> 8) & 0xFu]) & 0xFFu) << 8)
        | ((uint(kvalues_iq4nl_i8[(v >> 16) & 0xFu]) & 0xFFu) << 16) | (uint(kvalues_iq4nl_i8[(v >> 24) & 0xFu]) << 24);
}
#endif

// Elements 8 part .. 8 part + 7 of the 32-element block at k0 of W row `row` as packed int8, with the scale of
// their sub-block and the block's min (0 where the type has none).
void unpack_q8(uint row, uint k0, uint part, out uint2 q, out float d, out float mn)
{
    mn = 0;
#if WTYPE == 8
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 34u;
    d = wload_half_a2(base);
    q = wload8_a2(base + 2u + part * 8u);
#elif WTYPE == 2 || WTYPE == 20
    // Q4_0 / IQ4_NL: parts 0, 1 are the low nibbles of qs[0..7], qs[8..15], parts 2, 3 the high ones.
    uint base = WB + (row * (K / 32u) + k0 / 32u) * 18u;
    d = wload_half_a2(base);
    uint2 raw = wload8_a2(base + 2u + (part & 1u) * 8u);
    if (part >= 2u)
    {
        raw >>= 4;
    }
    raw &= 0x0F0F0F0Fu;
#if WTYPE == 2
    q = uint2(sub_bytes(raw.x, 0x08080808u), sub_bytes(raw.y, 0x08080808u));
#else
    q = uint2(iq4_bytes(raw.x), iq4_bytes(raw.y));
#endif
#elif WTYPE == 12 || WTYPE == 13
    uint s = (k0 % 256u) / 32u;
#if WTYPE == 12
    uint base = WB + (row * (K / 256u) + k0 / 256u) * 144u;
#else
    uint base = WB + (row * (K / 256u) + k0 / 256u) * 176u;
#endif
    uint4 h = wld4(base);
    float sc, m;
    scale_min_k4(s, h.yzw, sc, m);
    d = half_lo(h.x) * sc;
    mn = half_hi(h.x) * m;
#if WTYPE == 12
    q = wld2(base + 16u + 32u * (s / 2u) + part * 8u);
    q = ((s & 1u) != 0 ? q >> 4 : q) & 0x0F0F0F0Fu;
#else
    q = wld2(base + 48u + 32u * (s / 2u) + part * 8u);
    uint2 qh = wld2(base + 16u + part * 8u);
    q = (((s & 1u) != 0 ? q >> 4 : q) & 0x0F0F0F0Fu) | (((qh >> s) & 0x01010101u) << 4);
#endif
#else // Q6_K
    uint kb = k0 % 256u;
    uint n = kb / 128u;
    uint qd = (kb % 128u) / 32u;
    uint base = WB + (row * (K / 256u) + k0 / 256u) * 210u;
    uint2 ql = wload8_a2(base + 64u * n + 32u * (qd & 1u) + part * 8u);
    uint2 qh = wload8_a2(base + 128u + 32u * n + part * 8u);
    uint sa = base + 192u + 8u * n + part / 2u + 2u * qd;
    uint sbyte = (wld(sa & ~3u) >> (8u * (sa & 3u))) & 0xFFu;
    d = wload_half_a2(base + 208u) * float(int(sbyte << 24) >> 24);
    uint lsh = qd >= 2u ? 4u : 0u;
    uint2 v = ((ql >> lsh) & 0x0F0F0F0Fu) | (((qh >> (2u * qd)) & 0x03030303u) << 4);
    q = uint2(sub_bytes(v.x, 0x20202020u), sub_bytes(v.y, 0x20202020u));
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
    for (uint k0 = GEMM_K_BEGIN(gid); k0 < kEnd; k0 += 32u * NB)
    {
        // X tile: NB blocks of BM rows x 8 dwords, 4 dwords per thread, and the rows' (d, sum).
        [unroll]
        for (uint p = 0; p < (NB * BM * 2 + 255) / 256; p++)
        {
            uint idx = gi + 256u * p;
            if (idx < NB * BM * 2)
            {
                uint b = idx / (BM * 2);
                uint r = (idx / 2u) % BM;
                uint h = idx % 2u;
                uint kb = k0 + 32u * b;
                uint4 q = 0;
                float2 ds = 0;
                if (GEMM_ROW_VALID(m0, r) && kb < kEnd)
                {
                    uint xr = GEMM_X_ROW(m0, r);
                    q = XQ.Load4(xr * K + kb + 16u * h);
                    ds = asfloat(XQ.Load2(ds_off + (xr * (K / 32u) + kb / 32u) * 8u));
                }
                uint c = (8u * b + 4u * h) * XS + r;
                Xq[c] = q.x;
                Xq[c + XS] = q.y;
                Xq[c + 2u * XS] = q.z;
                Xq[c + 3u * XS] = q.w;
                if (h == 0)
                {
                    Xds[b * BM + r] = ds;
                }
            }
        }

        // W tile: NB blocks of BN rows x 32 int8 values, 8 per thread, and the scales (and mins).
        [unroll]
        for (uint p2 = 0; p2 < NB * BN / 64; p2++)
        {
            uint b = p2 / (BN / 64u);
            uint r = gi / 4u + 64u * (p2 % (BN / 64u));
            uint part = gi % 4u;
            uint kb = k0 + 32u * b;
            uint2 q = 0;
            float d = 0, mn = 0;
            if (n0 + r < N && kb < kEnd)
            {
                unpack_q8(n0 + r, kb, part, q, d, mn);
            }
            Wq[(8u * b + 2u * part) * WS + r] = q.x;
            Wq[(8u * b + 2u * part + 1u) * WS + r] = q.y;
            if ((part & (4u / NSUB - 1u)) == 0)
            {
                Wd[(b * NSUB + part / (4u / NSUB)) * BN + r] = d;
            }
#if WMIN
            if (part == 0)
            {
                Wm[b * BN + r] = mn;
            }
#endif
        }
        GroupMemoryBarrierWithGroupSync();

        [unroll]
        for (uint b2 = 0; b2 < NB; b2++)
        {
            // The integer sums cover IH rows of the thread's TM at a time: fewer registers, more waves per CU.
            [unroll]
            for (uint ih = 0; ih < TM; ih += IH)
            {
                [unroll]
                for (uint s = 0; s < NSUB; s++)
                {
                    int isum[IH][TN];
                    [unroll] for (uint i1 = 0; i1 < IH; i1++)
                        [unroll] for (uint j1 = 0; j1 < TN; j1++)
                            isum[i1][j1] = 0;
                    [unroll]
                    for (uint k4 = 8u * b2 + s * (8u / NSUB); k4 < 8u * b2 + (s + 1u) * (8u / NSUB); k4++)
                    {
                        uint a[IH];
                        uint w[TN];
                        [unroll] for (uint i2 = 0; i2 < IH; i2++) a[i2] = Xq[k4 * XS + ty + 16u * (ih + i2)];
                        [unroll] for (uint j2 = 0; j2 < TN; j2++) w[j2] = Wq[k4 * WS + tx + 16u * j2];
                        [unroll] for (uint i3 = 0; i3 < IH; i3++)
                            [unroll] for (uint j3 = 0; j3 < TN; j3++)
                                isum[i3][j3] = dot4add_i8packed(a[i3], w[j3], isum[i3][j3]);
                    }
                    float dw[TN];
                    [unroll] for (uint j5 = 0; j5 < TN; j5++) dw[j5] = Wd[(b2 * NSUB + s) * BN + tx + 16u * j5];
                    [unroll]
                    for (uint i5 = 0; i5 < IH; i5++)
                    {
                        float dx = Xds[b2 * BM + ty + 16u * (ih + i5)].x;
                        [unroll] for (uint j6 = 0; j6 < TN; j6++)
                            acc[ih + i5][j6] = mad(float(isum[i5][j6]) * dx, dw[j6], acc[ih + i5][j6]);
                    }
                }
            }
#if WMIN
            float mw[TN];
            [unroll] for (uint j7 = 0; j7 < TN; j7++) mw[j7] = Wm[b2 * BN + tx + 16u * j7];
            [unroll]
            for (uint i7 = 0; i7 < TM; i7++)
            {
                float sx = Xds[b2 * BM + ty + 16u * i7].y;
                [unroll] for (uint j8 = 0; j8 < TN; j8++)
                    acc[i7][j8] = mad(-mw[j8], sx, acc[i7][j8]);
            }
#endif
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
                uint addr = GEMM_Y_BASE(gid) + (m * GEMM_Y_STRIDE + n) * 4u;
#if ACC
                v += asfloat(Y.Load(addr));
#endif
                Y.Store(addr, asuint(v));
            }
        }
    }
}
