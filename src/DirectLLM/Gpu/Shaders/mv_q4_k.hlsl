// Q4_K matvec rows (layout: see matvec_q4_k.hlsl), shared by matvec_q4_k.hlsl
// and matvec_expert.hlsl. Needs n_in, n_out, X, NR, TPR; Wsrc is the weight
// buffer (a parameter, so expert kernels pick their slot page once).
#include "wload.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint j = u & 3u;
        // Issue every weight load of the NR rows first (rows past n_out are
        // clamped to the last row and discarded by the caller), so the loads
        // are in flight together instead of one row at a time.
        uint4 hd[NR], qa[NR], qb[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 144u;
            hd[r0] = Wsrc.Load4(base);
            qa[r0] = Wsrc.Load4(base + 16u + 32u * j);
            qb[r0] = Wsrc.Load4(base + 32u + 32u * j);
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

        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            uint4 h = hd[r];
            float sc0, m0, sc1, m1;
            scale_min_k4(2u * j, h.yzw, sc0, m0);
            scale_min_k4(2u * j + 1u, h.yzw, sc1, m1);
            uint q[8] = { qa[r].x, qa[r].y, qa[r].z, qa[r].w, qb[r].x, qb[r].y, qb[r].z, qb[r].w };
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
