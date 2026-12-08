// Prefill GEMM with fused weight dequant: Y[m, n] (+)= sum_k X[m, k] * W[n, k].
// X fp32 [M][K] row-major, W in GGUF row layout (N rows of K elements),
// Y fp32 [M][N]. fp32 accumulate.
//
// Tile BM x BN outputs per group of 256 threads (16 x 16), each thread
// computes (BM/16) x (BN/16) outputs. K advances 32 elements per step (one
// Q8_0 block, one Q4_K sub-block, one Q6_K scale pair); both tiles are staged
// in groupshared memory, the W tile dequantized on the way in.
//
// Defines: WTYPE (ggml type id: 0 F32, 1 F16, 8 Q8_0, 12 Q4_K, 14 Q6_K),
// BM (16, 32, 64 or 128), BN (64 or 128), ACC (1 = Y += result).
// K must be a multiple of 32 (256 for K-quants); checked in C#.
// Constants: M, N, K. Bindings: t0 = W, t1 = X, u0 = Y. Q8_0/Q6_K read up to 2
// bytes past the last block: W needs tail padding.
#include "common.hlsl"

#ifndef WTYPE
#define WTYPE 12
#endif
#ifndef BM
#define BM 64
#endif
#ifndef BN
#define BN 64
#endif
#ifndef ACC
#define ACC 0
#endif
#define BK 32
#define TM (BM / 16)
#define TN (BN / 16)

#if BM % 16 != 0 || BM < 16 || BM > 128
#error BM must be 16, 32, 64 or 128
#endif
#if BN % 64 != 0 || BN > 128
#error BN must be 64 or 128 (W tiles load 64 rows per pass)
#endif
#if WTYPE != 0 && WTYPE != 1 && WTYPE != 8 && WTYPE != 12 && WTYPE != 14
#error unsupported WTYPE
#endif

cbuffer Constants : register(b0)
{
    uint M;
    uint N;
    uint K;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);

// [k][m] and [k][n]: the inner loop reads a row of each.
groupshared float Xs[BK][BM];
groupshared float Ws[BK][BN];

// Elements k0 + 8*part .. +7 of W row `row` (k0 a multiple of 32).
void dequant8(uint row, uint k0, uint part, out float4 lo, out float4 hi)
{
#if WTYPE == 0
    uint addr = (row * K + k0 + part * 8u) * 4u;
    lo = asfloat(W.Load4(addr));
    hi = asfloat(W.Load4(addr + 16u));
#elif WTYPE == 1
    uint4 h = W.Load4((row * K + k0 + part * 8u) * 2u);
    lo = float4(half_lo(h.x), half_hi(h.x), half_lo(h.y), half_hi(h.y));
    hi = float4(half_lo(h.z), half_hi(h.z), half_lo(h.w), half_hi(h.w));
#elif WTYPE == 8
    uint base = (row * (K / 32u) + k0 / 32u) * 34u;
    float d = load_half_a2(W, base);
    uint2 q = load8_a2(W, base + 2u + part * 8u);
    lo = d * s8x4(q.x);
    hi = d * s8x4(q.y);
#elif WTYPE == 12
    uint nb = K / 256u;
    uint b = k0 / 256u;
    uint s = (k0 % 256u) / 32u;
    uint base = (row * nb + b) * 144u;
    uint4 h = W.Load4(base);
    float sc, m;
    scale_min_k4(s, h.yzw, sc, m);
    float scale = half_lo(h.x) * sc;
    float bias = half_hi(h.x) * m;
    uint2 q = W.Load2(base + 16u + 32u * (s / 2u) + part * 8u);
    bool high = (s & 1u) != 0;
    lo = scale * (high ? hi_nibbles(q.x) : lo_nibbles(q.x)) - bias;
    hi = scale * (high ? hi_nibbles(q.y) : lo_nibbles(q.y)) - bias;
#else // Q6_K
    uint nb = K / 256u;
    uint b = k0 / 256u;
    uint kb = k0 % 256u;
    uint n = kb / 128u;
    uint qd = (kb % 128u) / 32u;
    uint base = (row * nb + b) * 210u;
    uint2 ql = load8_a2(W, base + 64u * n + 32u * (qd & 1u) + part * 8u);
    uint2 qh = load8_a2(W, base + 128u + 32u * n + part * 8u);
    uint is = part / 2u + 2u * qd;
    uint scw = W.Load((base + 192u + 8u * n + is) & ~3u);
    uint sbyte = (scw >> (8u * ((base + 192u + 8u * n + is) & 3u))) & 0xFFu;
    float d = load_half_a2(W, base + 208u) * float(int(sbyte << 24) >> 24);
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

    float acc[TM][TN];
    [unroll] for (uint i = 0; i < TM; i++)
        [unroll] for (uint j = 0; j < TN; j++)
            acc[i][j] = 0;

    for (uint k0 = 0; k0 < K; k0 += BK)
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
                if (m0 + r < M)
                {
                    uint addr = ((m0 + r) * K + k0 + c) * 4u;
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
        uint m = m0 + ty + 16u * i4;
        if (m >= M)
        {
            continue;
        }
        [unroll]
        for (uint j4 = 0; j4 < TN; j4++)
        {
            uint n = n0 + tx + 16u * j4;
            if (n < N)
            {
                float v = acc[i4][j4];
#if ACC
                v += asfloat(Y.Load((m * N + n) * 4u));
#endif
                Y.Store((m * N + n) * 4u, asuint(v));
            }
        }
    }
}
