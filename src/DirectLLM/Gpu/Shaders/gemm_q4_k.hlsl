// Prefill GEMM with fused Q4_K dequant: Y[m, n] = sum_k X[m, k] * W[n, k].
// X fp32 [M][K] row-major, W Q4_K GGUF rows (n_out = N rows of K/256 blocks),
// Y fp32 [M][N]. fp32 accumulate.
//
// Tile BM x BN outputs per group of 256 threads (16 x 16), each thread
// computes (BM/16) x (BN/16) outputs. K advances 32 elements (one Q4_K
// sub-block, one scale/min pair) per step; both tiles are staged in
// groupshared memory, the W tile dequantized on the way in.
//
// Constants: M, N, K. Bindings: t0 = W, t1 = X, u0 = Y.
#include "common.hlsl"

#ifndef BM
#define BM 64
#endif
#ifndef BN
#define BN 64
#endif
#define BK 32
#define TM (BM / 16)
#define TN (BN / 16)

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

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint tx = gi % 16u;
    uint ty = gi / 16u;
    uint n0 = gid.x * BN;
    uint m0 = gid.y * BM;
    uint nb = K / 256u;

    float acc[TM][TN];
    [unroll] for (uint i = 0; i < TM; i++)
        [unroll] for (uint j = 0; j < TN; j++)
            acc[i][j] = 0;

    for (uint k0 = 0; k0 < K; k0 += BK)
    {
        // X tile: BM rows x 32 columns, 8 floats per (thread, pass).
        [unroll]
        for (uint p = 0; p < BM / 64; p++)
        {
            uint r = gi / 4u + 64u * p;
            uint c = (gi % 4u) * 8u;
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

        // W tile: BN rows x 32 dequantized values (sub-block s of block b).
        uint b = k0 / 256u;
        uint s = (k0 % 256u) / 32u;
        uint jj = s / 2u;
        bool high = (s & 1u) != 0;
        [unroll]
        for (uint p2 = 0; p2 < BN / 64; p2++)
        {
            uint r = gi / 4u + 64u * p2;
            uint part = gi % 4u;
            float4 lo = 0, hi = 0;
            if (n0 + r < N)
            {
                uint base = ((n0 + r) * nb + b) * 144u;
                uint4 h = W.Load4(base);
                float sc, m;
                scale_min_k4(s, h.yzw, sc, m);
                float scale = half_lo(h.x) * sc;
                float bias = half_hi(h.x) * m;
                uint2 q = W.Load2(base + 16u + 32u * jj + part * 8u);
                float4 q0 = high ? hi_nibbles(q.x) : lo_nibbles(q.x);
                float4 q1 = high ? hi_nibbles(q.y) : lo_nibbles(q.y);
                lo = scale * q0 - bias;
                hi = scale * q1 - bias;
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
                Y.Store((m * N + n) * 4u, asuint(acc[i4][j4]));
            }
        }
    }
}
