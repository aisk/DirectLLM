// IQ2_XS matvec rows. Block (GGUF): 74 bytes, 2-aligned, {half d; uint16 qs[32]; uint8 scales[8]} per 256 elements:
// each qs entry is 8 elements, iq2xs_grid[q & 511] signed by ksigns(q >> 9); group ib (32 elements) has scale
// d * (0.5 + nibble) / 4, the low nibble of scales[ib] for its first 16 elements, the high one for the rest.
// Work unit: 64 elements, groups 2j and 2j + 1.
#include "wload.hlsl"
#include "wload_u.hlsl"
#include "quant_lowbit.hlsl"
#include "iq_tables.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint j = u & 3u;
        float d[NR];
        uint4 q[NR];
        uint sc[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 74u;
            d[r0] = wload_half_b(Wsrc, base);
            q[r0] = wload16_ub(Wsrc, base + 2u + 16u * j);
            sc[r0] = wload_u16_b(Wsrc, base + 66u + 2u * j);
        }
        uint xi = b * 256u + 64u * j;
        float4 x[16];
        [unroll]
        for (uint k = 0; k < 16; k++)
        {
            x[k] = asfloat(X.Load4(XB + (xi + 4u * k) * 4u));
        }
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            uint w[4] = { q[r].x, q[r].y, q[r].z, q[r].w };
            float sum = 0;
            [unroll]
            for (uint t = 0; t < 2; t++)
            {
                float s[2] = { 0, 0 };
                [unroll]
                for (uint l = 0; l < 4; l++)
                {
                    uint e = (w[2u * t + l / 2u] >> (16u * (l & 1u))) & 0xFFFFu;
                    uint2 g = iq2xs_grid[e & 511u];
                    uint sg = ksigns(e >> 9);
                    s[l / 2u] += dot_signed4(g.x, sg, x[8u * t + 2u * l]) + dot_signed4(g.y, sg >> 4, x[8u * t + 2u * l + 1u]);
                }
                uint scb = (sc[r] >> (8u * t)) & 0xFFu;
                sum += (0.5 + float(scb & 0xFu)) * 0.25 * s[0] + (0.5 + float(scb >> 4)) * 0.25 * s[1];
            }
            acc[r] += d[r] * sum;
        }
    }
}
