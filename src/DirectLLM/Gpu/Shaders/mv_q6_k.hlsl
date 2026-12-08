// Q6_K matvec rows (layout: see matvec_q6_k.hlsl), shared with matvec_expert.hlsl.
#include "wload.hlsl"
#include "wload_b.hlsl"

float dot_q6(uint q, float4 x)
{
    return dot(u8x4(q) - 32.0, x);
}

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint n = (u >> 1) & 1u;
        uint lh = u & 1u;
        // All weight loads of the NR rows first (branch-free unaligned loads;
        // rows past n_out are clamped and discarded by the caller).
        uint4 qa[NR], qb[NR], qh[NR];
        uint2 sc[NR];
        float d[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 210u;
            qa[r0] = wload16_ub(Wsrc, base + 64u * n + 16u * lh);
            qb[r0] = wload16_ub(Wsrc, base + 64u * n + 32u + 16u * lh);
            qh[r0] = wload16_ub(Wsrc, base + 128u + 32u * n + 16u * lh);
            sc[r0] = wload8_ub(Wsrc, base + 192u + 8u * n);
            d[r0] = wload_half_b(Wsrc, base + 208u);
        }
        uint xi = b * 256u + 128u * n + 16u * lh;
        float4 x1[4], x2[4], x3[4], x4[4];
        [unroll]
        for (uint k = 0; k < 4; k++)
        {
            x1[k] = asfloat(X.Load4(XB + (xi + 4u * k) * 4u));
            x2[k] = asfloat(X.Load4(XB + (xi + 32u + 4u * k) * 4u));
            x3[k] = asfloat(X.Load4(XB + (xi + 64u + 4u * k) * 4u));
            x4[k] = asfloat(X.Load4(XB + (xi + 96u + 4u * k) * 4u));
        }

        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            // Scale bytes lh, lh+2, lh+4, lh+6 of the 8 scales of this half.
            uint scw0 = sc[r].x >> (8u * lh);
            uint scw1 = sc[r].y >> (8u * lh);
            float s1 = float(int(scw0 << 24) >> 24);
            float s2 = float(int(scw0 << 8) >> 24);
            float s3 = float(int(scw1 << 24) >> 24);
            float s4 = float(int(scw1 << 8) >> 24);
            uint a[4] = { qa[r].x, qa[r].y, qa[r].z, qa[r].w };
            uint c[4] = { qb[r].x, qb[r].y, qb[r].z, qb[r].w };
            uint h[4] = { qh[r].x, qh[r].y, qh[r].z, qh[r].w };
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
            acc[r] += d[r] * (s1 * d1 + s2 * d2 + s3 * d3 + s4 * d4);
        }
    }
}
