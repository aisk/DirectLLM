// Q6_K matvec, GGUF block layout (210 bytes, 2-byte aligned):
// {u8 ql[128]; u8 qh[64]; i8 scales[16]; half d} per 256 elements.
// Work unit = 64 elements: half n (0/1) of the block and 16 values l0..l0+15
// (l0 = 0 or 16) of each of its four 32-element quarters, which share one
// scale each (scales lh, lh+2, lh+4, lh+6 of that half). Reads up to 2 bytes
// past a block (dword loads of 2-aligned data): tensors need tail padding.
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

float dot_q6(uint q, float4 x)
{
    return dot(u8x4(q) - 32.0, x);
}

void rows_partial(uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint n = (u >> 1) & 1u;
        uint lh = u & 1u;
        uint xi = b * 256u + 128u * n + 16u * lh;
        float4 x1[4], x2[4], x3[4], x4[4];
        [unroll]
        for (uint k = 0; k < 4; k++)
        {
            x1[k] = asfloat(X.Load4((xi + 4u * k) * 4u));
            x2[k] = asfloat(X.Load4((xi + 32u + 4u * k) * 4u));
            x3[k] = asfloat(X.Load4((xi + 64u + 4u * k) * 4u));
            x4[k] = asfloat(X.Load4((xi + 96u + 4u * k) * 4u));
        }

        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            if (row0 + r < n_out)
            {
                uint base = ((row0 + r) * nb + b) * 210u;
                uint4 qa = load16_a2(W, base + 64u * n + 16u * lh);
                uint4 qb = load16_a2(W, base + 64u * n + 32u + 16u * lh);
                uint4 qh = load16_a2(W, base + 128u + 32u * n + 16u * lh);
                uint2 sc = load8_a2(W, base + 192u + 8u * n);
                float d = load_half_a2(W, base + 208u);
                // Scale bytes lh, lh+2, lh+4, lh+6 of the 8 scales of this half.
                uint scw0 = sc.x >> (8u * lh);
                uint scw1 = sc.y >> (8u * lh);
                float s1 = float(int(scw0 << 24) >> 24);
                float s2 = float(int(scw0 << 8) >> 24);
                float s3 = float(int(scw1 << 24) >> 24);
                float s4 = float(int(scw1 << 8) >> 24);
                uint a[4] = { qa.x, qa.y, qa.z, qa.w };
                uint c[4] = { qb.x, qb.y, qb.z, qb.w };
                uint h[4] = { qh.x, qh.y, qh.z, qh.w };
                float d1 = 0, d2 = 0, d3 = 0, d4 = 0;
                [unroll]
                for (uint k2 = 0; k2 < 4; k2++)
                {
                    uint q1 = (a[k2] & 0x0F0F0F0Fu) | ((h[k2] & 0x03030303u) << 4);
                    uint q2 = (c[k2] & 0x0F0F0F0Fu) | (((h[k2] >> 2) & 0x03030303u) << 4);
                    uint q3 = ((a[k2] >> 4) & 0x0F0F0F0Fu) | (((h[k2] >> 4) & 0x03030303u) << 4);
                    uint q4 = ((c[k2] >> 4) & 0x0F0F0F0Fu) | (((h[k2] >> 6) & 0x03030303u) << 4);
                    d1 += dot_q6(q1, x1[k2]);
                    d2 += dot_q6(q2, x2[k2]);
                    d3 += dot_q6(q3, x3[k2]);
                    d4 += dot_q6(q4, x4[k2]);
                }
                acc[r] += d * (s1 * d1 + s2 * d2 + s3 * d3 + s4 * d4);
            }
        }
    }
}

#include "matvec_main.hlsl"
