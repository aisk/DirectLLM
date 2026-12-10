// Q5_0 and Q5_1 matvec rows. Q5_0 (Q5_1 undefined): 22 bytes, 2-aligned, {half d; uint32 qh; uint8 qs[16]},
// element j < 16 is ((qs[j] & 15) | bit j of qh << 4) - 16, element j + 16 is ((qs[j] >> 4) | bit j + 16 << 4) - 16,
// times d. Q5_1 (Q5_1 defined): 24 bytes, 4-aligned, {half d; half m; uint32 qh; uint8 qs[16]}, the 5-bit value
// times d plus m. Work unit: one block.
#include "wload.hlsl"
#include "wload_b.hlsl"
#include "quant_lowbit.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    for (uint b = lane; b < nb; b += TPR)
    {
        float d[NR], m[NR];
        uint qh[NR];
        uint4 q[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint row = min(row0 + r0, n_out - 1u);
#ifdef Q5_1
            uint base = WB + (row * nb + b) * 24u;
            uint2 h = Wsrc.Load2(base);
            d[r0] = half_lo(h.x);
            m[r0] = half_hi(h.x);
            qh[r0] = h.y;
            q[r0] = Wsrc.Load4(base + 8u);
#else
            uint base = WB + (row * nb + b) * 22u;
            uint2 h = wload8_ub(Wsrc, base);
            d[r0] = half_lo(h.x);
            m[r0] = -16.0 * d[r0];
            qh[r0] = (h.x >> 16) | (h.y << 16);
            q[r0] = wload16_ub(Wsrc, base + 6u);
#endif
        }
        float4 xl[4];
        float4 xh[4];
        float4 xs = 0;
        [unroll]
        for (uint k = 0; k < 4; k++)
        {
            xl[k] = asfloat(X.Load4(XB + (b * 32u + 4u * k) * 4u));
            xh[k] = asfloat(X.Load4(XB + (b * 32u + 16u + 4u * k) * 4u));
            xs += xl[k] + xh[k];
        }
        float sum = xs.x + xs.y + xs.z + xs.w;
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            uint qw[4] = { q[r].x, q[r].y, q[r].z, q[r].w };
            float s = 0;
            [unroll]
            for (uint k2 = 0; k2 < 4; k2++)
            {
                s += dot(lo_nibbles(qw[k2]) + 16.0 * bits4(qh[r], 4u * k2), xl[k2])
                   + dot(hi_nibbles(qw[k2]) + 16.0 * bits4(qh[r], 16u + 4u * k2), xh[k2]);
            }
            acc[r] += d[r] * s + m[r] * sum;
        }
    }
}
