// Q5_K matvec rows (layout: see matvec_q5_k.hlsl). Needs n_in, n_out, X, NR,
// TPR; Wsrc is the weight buffer.
#include "wload.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint j = u & 3u;
        // Every weight load of the NR rows first (rows past n_out are clamped
        // to the last row and discarded by the caller).
        uint4 hd[NR], qa[NR], qb[NR], ha[NR], hb[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 176u;
            hd[r0] = Wsrc.Load4(base);
            ha[r0] = Wsrc.Load4(base + 16u);
            hb[r0] = Wsrc.Load4(base + 32u);
            qa[r0] = Wsrc.Load4(base + 48u + 32u * j);
            qb[r0] = Wsrc.Load4(base + 64u + 32u * j);
        }
        uint xi = b * 256u + 64u * j;
        float4 xl[8];
        float4 xh[8];
        float4 sl = 0, shi = 0;
        [unroll]
        for (uint k = 0; k < 8; k++)
        {
            xl[k] = asfloat(X.Load4(XB + (xi + 4u * k) * 4u));
            xh[k] = asfloat(X.Load4(XB + (xi + 32u + 4u * k) * 4u));
            sl += xl[k];
            shi += xh[k];
        }
        float sum_lo = sl.x + sl.y + sl.z + sl.w;
        float sum_hi = shi.x + shi.y + shi.z + shi.w;
        uint blo = 2u * j;
        uint bhi = 2u * j + 1u;

        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            uint4 h = hd[r];
            float sc0, m0, sc1, m1;
            scale_min_k4(2u * j, h.yzw, sc0, m0);
            scale_min_k4(2u * j + 1u, h.yzw, sc1, m1);
            uint q[8] = { qa[r].x, qa[r].y, qa[r].z, qa[r].w, qb[r].x, qb[r].y, qb[r].z, qb[r].w };
            uint qh[8] = { ha[r].x, ha[r].y, ha[r].z, ha[r].w, hb[r].x, hb[r].y, hb[r].z, hb[r].w };
            float dot_lo = 0, dot_hi = 0;
            [unroll]
            for (uint k2 = 0; k2 < 8; k2++)
            {
                uint lo = (q[k2] & 0x0F0F0F0Fu) | (((qh[k2] >> blo) & 0x01010101u) << 4);
                uint hi = ((q[k2] >> 4) & 0x0F0F0F0Fu) | (((qh[k2] >> bhi) & 0x01010101u) << 4);
                dot_lo += dot(u8x4(lo), xl[k2]);
                dot_hi += dot(u8x4(hi), xh[k2]);
            }
            acc[r] += half_lo(h.x) * (sc0 * dot_lo + sc1 * dot_hi) - half_hi(h.x) * (m0 * sum_lo + m1 * sum_hi);
        }
    }
}
