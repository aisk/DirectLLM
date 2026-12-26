// Prefill GEMM without groupshared memory, for GPUs that run 16 lanes a wave (GemmWaveBench.cs):
// Y[m, n] = sum_k X[m, k] * W[n, k], X and Y fp32 row-major, W in GGUF row layout, as gemm.hlsl.
// A group is one wave and computes MR rows x 16 columns. Lane n holds 16 dequantized values of its own weight row; the
// lanes together hold 16 values of each X row, one each, and read the others' with WaveReadLaneAt at a constant lane,
// which an Intel GPU does as a register operand. No barriers. Wrong unless the wave has 16 lanes.
//
// Defines: WTYPE = 12 (Q4_K) or 8 (Q8_0), MR = rows a group. Constants: M, N, K, groups_x is implied by the dispatch.
#include "common.hlsl"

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

uint4 load16u(uint addr)
{
    uint a = addr & ~3u;
    uint sh = (addr & 2u) * 8u;
    uint4 v = W.Load4(a);
    uint e = W.Load(a + 16u);
    return uint4((v.x >> sh) | ((v.y << 1u) << (31u - sh)), (v.y >> sh) | ((v.z << 1u) << (31u - sh)),
                 (v.z >> sh) | ((v.w << 1u) << (31u - sh)), (v.w >> sh) | ((e << 1u) << (31u - sh)));
}

[numthreads(16, 1, 1)]
void main(uint3 gid : SV_GroupID)
{
    uint lane = WaveGetLaneIndex();
    uint n = gid.x * 16u + lane;
    uint row = min(n, N - 1u);
    uint m0 = gid.y * MR;
    float acc[MR];
    uint i;
    [unroll] for (i = 0; i < MR; i++) acc[i] = 0;

    for (uint k0 = 0; k0 < K; k0 += 32u)
    {
#if WTYPE == 12
        uint base = (row * (K / 256u) + k0 / 256u) * 144u;
        uint s = (k0 & 255u) >> 5;
        uint4 h = W.Load4(base);
        float sc, mn;
        scale_min_k4(s, h.yzw, sc, mn);
        float scale = half_lo(h.x) * sc;
        float bias = -half_hi(h.x) * mn;
        uint data = base + 16u + 32u * (s >> 1);
        uint shift = (s & 1u) * 4u;
#else
        uint base = (row * (K / 32u) + k0 / 32u) * 34u;
        uint wd = W.Load(base & ~3u);
        float scale = (base & 2u) ? half_hi(wd) : half_lo(wd);
#endif
        [unroll]
        for (uint part = 0; part < 2; part++)
        {
            float4 w[4];
            uint q4;
#if WTYPE == 12
            uint4 q = W.Load4(data + 16u * part) >> shift;
            [unroll] for (q4 = 0; q4 < 4; q4++) w[q4] = mad(lo_nibbles(q[q4]), scale, bias);
#else
            uint4 q = load16u(base + 2u + 16u * part);
            [unroll] for (q4 = 0; q4 < 4; q4++)
            {
                int v = int(q[q4]);
                w[q4] = float4((v << 24) >> 24, (v << 16) >> 24, (v << 8) >> 24, v >> 24) * scale;
            }
#endif
            [unroll]
            for (i = 0; i < MR; i++)
            {
                float x = asfloat(X.Load((min(m0 + i, M - 1u) * K + k0 + 16u * part + lane) * 4u));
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
        [unroll] for (i = 0; i < MR; i++)
        {
            if (m0 + i < M)
            {
                Y.Store(((m0 + i) * N + n) * 4u, asuint(acc[i]));
            }
        }
    }
}
