// Prefill GEMM as gemm.hlsl (Y[m, n] (+)= sum_k X[m, k] * W[n, k], fp32), without groupshared memory, for GPUs whose
// waves have exactly 16 lanes (path "wave16" of fp32-gemm-tiles). WRONG on any other wave size.
//
// A group is one wave and computes MR rows x 16 columns. Lane n holds 16 dequantized values of its own weight row; of
// each X row the lanes hold 16 values together, one each, and read the others' with WaveReadLaneAt at a constant lane,
// which an Intel GPU does as a register operand. No barriers, and MR = 16 fits the 64 floats a lane has on Gen9.
//
// Defines: WTYPE (8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K), ACC (1 = Y += result), MR (rows a group). K must be a multiple of 32 (256 for K-quants).
// Constants: M, N, K, unused. Bindings: t0 = W, t1 = X, u0 = Y. Q8_0/Q6_K read past the last block: W needs tail padding.
#include "common.hlsl"

#ifndef WTYPE
#define WTYPE 12
#endif
#ifndef MR
#define MR 16
#endif
#ifndef ACC
#define ACC 0
#endif

#if WTYPE != 8 && WTYPE != 12 && WTYPE != 13 && WTYPE != 14
#error unsupported WTYPE
#endif

cbuffer Constants : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint KS;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);

// 16 bytes of W at a 2-byte aligned address.
uint4 load16_a2(uint addr)
{
    uint a = addr & ~3u;
    uint sh = (addr & 2u) * 8u;
    uint4 v = W.Load4(a);
    uint e = W.Load(a + 16u);
    return uint4((v.x >> sh) | ((v.y << 1u) << (31u - sh)), (v.y >> sh) | ((v.z << 1u) << (31u - sh)),
                 (v.z >> sh) | ((v.w << 1u) << (31u - sh)), (v.w >> sh) | ((e << 1u) << (31u - sh)));
}

float half_a2(uint addr)
{
    uint v = W.Load(addr & ~3u);
    return (addr & 2u) ? half_hi(v) : half_lo(v);
}

// The scale and the constant term of the 32 weights from k0 (a multiple of 32) of a row, read once for both halves; Q6_K
// has a scale per 16.
struct Block
{
    uint base;
    float scale[2];
    float bias;
};

Block load_block(uint row, uint k0)
{
    Block b;
#if WTYPE == 8
    b.base = (row * (K / 32u) + k0 / 32u) * 34u;
    b.scale[0] = b.scale[1] = half_a2(b.base);
    b.bias = 0;
#elif WTYPE == 14
    b.base = (row * (K / 256u) + k0 / 256u) * 210u;
    uint s = (k0 & 255u) >> 5; // scale bytes 8 * (s / 4) + 2 * (s % 4) + half = 2 * s + half
    uint sa = b.base + 192u + 2u * s;
    uint sw = W.Load(sa & ~3u) >> ((sa & 2u) * 8u);
    float d = half_a2(b.base + 208u);
    b.scale[0] = d * float(int(sw << 24) >> 24);
    b.scale[1] = d * float(int(sw << 16) >> 24);
    b.bias = 0; // the -32 is in weights16: it differs with the scale
#else
    b.base = (row * (K / 256u) + k0 / 256u) * (WTYPE == 12 ? 144u : 176u);
    uint4 h = W.Load4(b.base);
    float sc, m;
    scale_min_k4((k0 & 255u) >> 5, h.yzw, sc, m);
    b.scale[0] = b.scale[1] = half_lo(h.x) * sc;
    b.bias = -half_hi(h.x) * m;
#endif
    return b;
}

// Weights k0 + 16 h .. + 15, four per element of w.
void weights16(Block b, uint k0, uint h, out float4 w[4])
{
    uint i;
#if WTYPE == 8
    uint4 q = load16_a2(b.base + 2u + 16u * h);
    [unroll] for (i = 0; i < 4; i++) w[i] = b.scale[h] * s8x4(q[i]);
#else
    uint s = (k0 & 255u) >> 5;
#if WTYPE == 14
    uint4 q = (load16_a2(b.base + 64u * (s >> 2) + 32u * (s & 1u) + 16u * h) >> (2u * (s & 2u))) & 0x0F0F0F0Fu;
    q |= ((load16_a2(b.base + 128u + 32u * (s >> 2) + 16u * h) >> (2u * (s & 3u))) & 0x03030303u) << 4;
    [unroll] for (i = 0; i < 4; i++) w[i] = b.scale[h] * (u8x4(q[i]) - 32.0);
#else
    uint4 q = (W.Load4(b.base + (WTYPE == 12 ? 16u : 48u) + 32u * (s >> 1) + 16u * h) >> (4u * (s & 1u))) & 0x0F0F0F0Fu;
#if WTYPE == 13
    q |= ((W.Load4(b.base + 16u + 16u * h) >> s) & 0x01010101u) << 4;
#endif
    [unroll] for (i = 0; i < 4; i++) w[i] = mad(u8x4(q[i]), b.scale[h], b.bias);
#endif
#endif
}

[numthreads(16, 1, 1)]
void main(uint3 gid : SV_GroupID)
{
    uint lane = WaveGetLaneIndex();
    uint n = gid.x * 16u + lane;
    uint row = min(n, N - 1u); // columns past N repeat the last one and are not stored; so are rows past M
    uint m0 = gid.y * MR;
    float acc[MR];
    uint i;
    [unroll] for (i = 0; i < MR; i++) acc[i] = 0;

    for (uint k0 = 0; k0 < K; k0 += 32u)
    {
        Block b = load_block(row, k0);
        [unroll]
        for (uint h = 0; h < 2; h++)
        {
            float4 w[4];
            weights16(b, k0, h, w);
            [unroll]
            for (i = 0; i < MR; i++)
            {
                float x = asfloat(X.Load((min(m0 + i, M - 1u) * K + k0 + 16u * h + lane) * 4u));
                [unroll]
                for (uint k = 0; k < 16; k++)
                {
                    acc[i] = mad(WaveReadLaneAt(x, k), w[k >> 2][k & 3u], acc[i]);
                }
            }
        }
    }
    if (n < N)
    {
        [unroll]
        for (i = 0; i < MR; i++)
        {
            if (m0 + i < M)
            {
                uint addr = ((m0 + i) * N + n) * 4u;
#if ACC
                acc[i] += asfloat(Y.Load(addr));
#endif
                Y.Store(addr, asuint(acc[i]));
            }
        }
    }
}
