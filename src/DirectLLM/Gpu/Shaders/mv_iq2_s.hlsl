// IQ2_S matvec rows. Block (GGUF): 82 bytes, 2-aligned, {half d; uint8 qs[32]; uint8 signs[32]; uint8 qh[8];
// uint8 scales[8]} per 256 elements: entry l of group ib is 8 elements, iq2s_grid[qs[4ib + l] | 2 bits of qh[ib] << 8]
// signed by signs[4ib + l]; scales as in IQ2_XS. Work unit: 64 elements, groups 2j and 2j + 1.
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
        uint2 qi[NR], qs[NR];
        uint qh[NR], sc[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 82u;
            d[r0] = wload_half_b(Wsrc, base);
            qi[r0] = wload8_ub(Wsrc, base + 2u + 8u * j);
            qs[r0] = wload8_ub(Wsrc, base + 34u + 8u * j);
            qh[r0] = wload_u16_b(Wsrc, base + 66u + 2u * j);
            sc[r0] = wload_u16_b(Wsrc, base + 74u + 2u * j);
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
            uint iw[2] = { qi[r].x, qi[r].y };
            uint sw[2] = { qs[r].x, qs[r].y };
            float sum = 0;
            [unroll]
            for (uint t = 0; t < 2; t++)
            {
                uint h = (qh[r] >> (8u * t)) & 0xFFu;
                float s[2] = { 0, 0 };
                [unroll]
                for (uint l = 0; l < 4; l++)
                {
                    uint2 g = iq2s_grid[((iw[t] >> (8u * l)) & 0xFFu) | ((h << (8u - 2u * l)) & 0x300u)];
                    uint sg = (sw[t] >> (8u * l)) & 0xFFu;
                    s[l / 2u] += dot_signed4(g.x, sg, x[8u * t + 2u * l]) + dot_signed4(g.y, sg >> 4, x[8u * t + 2u * l + 1u]);
                }
                uint scb = (sc[r] >> (8u * t)) & 0xFFu;
                sum += (0.5 + float(scb & 0xFu)) * 0.25 * s[0] + (0.5 + float(scb >> 4)) * 0.25 * s[1];
            }
            acc[r] += d[r] * sum;
        }
    }
}
