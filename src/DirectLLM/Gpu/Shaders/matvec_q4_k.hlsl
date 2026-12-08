// Q4_K matvec, GGUF block layout (144 bytes, 4-byte aligned):
// {half d; half dmin; u8 scales[12]; u8 qs[128]} per 256 elements.
// Work unit = one 64-element group j of a block (32 qs bytes; low nibbles are
// elements 64j..64j+31 with scale 2j, high nibbles 64j+32.. with scale 2j+1).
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

void rows_partial(uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint j = u & 3u;
        uint xi = b * 256u + 64u * j;
        float4 xl[8];
        float4 xh[8];
        float4 sl = 0, shi = 0;
        [unroll]
        for (uint k = 0; k < 8; k++)
        {
            xl[k] = asfloat(X.Load4((xi + 4u * k) * 4u));
            xh[k] = asfloat(X.Load4((xi + 32u + 4u * k) * 4u));
            sl += xl[k];
            shi += xh[k];
        }
        float sum_lo = sl.x + sl.y + sl.z + sl.w;
        float sum_hi = shi.x + shi.y + shi.z + shi.w;

        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            if (row0 + r < n_out)
            {
                uint base = ((row0 + r) * nb + b) * 144u;
                uint4 h = W.Load4(base);
                float sc0, m0, sc1, m1;
                scale_min_k4(2u * j, h.yzw, sc0, m0);
                scale_min_k4(2u * j + 1u, h.yzw, sc1, m1);
                uint4 qa = W.Load4(base + 16u + 32u * j);
                uint4 qb = W.Load4(base + 32u + 32u * j);
                uint q[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
                float dot_lo = 0, dot_hi = 0;
                [unroll]
                for (uint k2 = 0; k2 < 8; k2++)
                {
                    dot_lo += dot(lo_nibbles(q[k2]), xl[k2]);
                    dot_hi += dot(hi_nibbles(q[k2]), xh[k2]);
                }
                acc[r] += half_lo(h.x) * (sc0 * dot_lo + sc1 * dot_hi) - half_hi(h.x) * (m0 * sum_lo + m1 * sum_hi);
            }
        }
    }
}

#include "matvec_main.hlsl"
