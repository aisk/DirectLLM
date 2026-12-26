// Q4_K matvec (layout: see matvec_q4_k.hlsl) with few live registers, for GPUs whose threads have a small register
// file (candidate "sliced" of matvec-shape). mv_q4_k.hlsl loads a whole unit first: 48 dwords of weights at NR = 4 and
// 64 activations, where an Intel Gen9 thread at SIMD16 has 64 dwords a lane. Here a thread loads 16 bytes of weights a
// row and the 32 activations they meet 8 at a time, uses them, and goes on. The same sums in another order.
#include "common.hlsl"

#ifndef NR
#define NR 1
#endif

cbuffer Constants : register(b0)
{
    uint n_in;
    uint n_out;
    uint groups_x;
    uint aux;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);

#include "matvec_cols.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint j = u & 3u;
        uint xi = b * 256u + 64u * j;
        float sum_lo = 0, sum_hi = 0;
        float dot_lo[NR], dot_hi[NR];
        uint r;
        [unroll] for (r = 0; r < NR; r++) { dot_lo[r] = 0; dot_hi[r] = 0; }
        [unroll]
        for (uint h = 0; h < 2; h++)
        {
            // Rows past n_out are clamped to the last row and discarded by the caller.
            uint4 q[NR];
            [unroll] for (r = 0; r < NR; r++)
            {
                q[r] = Wsrc.Load4((min(row0 + r, n_out - 1u) * nb + b) * 144u + 16u + 32u * j + 16u * h);
            }
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
                float4 xl = asfloat(X.Load4(XB + (xi + 16u * h + 4u * k) * 4u));
                float4 xh = asfloat(X.Load4(XB + (xi + 32u + 16u * h + 4u * k) * 4u));
                sum_lo += xl.x + xl.y + xl.z + xl.w;
                sum_hi += xh.x + xh.y + xh.z + xh.w;
                [unroll] for (r = 0; r < NR; r++)
                {
                    dot_lo[r] += dot(lo_nibbles(q[r][k]), xl);
                    dot_hi[r] += dot(hi_nibbles(q[r][k]), xh);
                }
            }
        }
        [unroll]
        for (r = 0; r < NR; r++)
        {
            uint4 hd = Wsrc.Load4((min(row0 + r, n_out - 1u) * nb + b) * 144u);
            float sc0, m0, sc1, m1;
            scale_min_k4(2u * j, hd.yzw, sc0, m0);
            scale_min_k4(2u * j + 1u, hd.yzw, sc1, m1);
            acc[r] += half_lo(hd.x) * (sc0 * dot_lo[r] + sc1 * dot_hi[r]) - half_hi(hd.x) * (m0 * sum_lo + m1 * sum_hi);
        }
    }
}

#include "matvec_main.hlsl"
