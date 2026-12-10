// Q4_1 matvec rows. Block (GGUF): 20 bytes, 4-aligned, {half d; half m; uint8 qs[16]}: element j < 16 is
// (qs[j] & 15) * d + m, element j + 16 is (qs[j] >> 4) * d + m. Work unit: one block.
#include "wload.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    for (uint b = lane; b < nb; b += TPR)
    {
        uint hd[NR];
        uint4 q[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 20u;
            hd[r0] = Wsrc.Load(base);
            q[r0] = Wsrc.Load4(base + 4u);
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
                s += dot(lo_nibbles(qw[k2]), xl[k2]) + dot(hi_nibbles(qw[k2]), xh[k2]);
            }
            acc[r] += half_lo(hd[r]) * s + half_hi(hd[r]) * sum;
        }
    }
}
