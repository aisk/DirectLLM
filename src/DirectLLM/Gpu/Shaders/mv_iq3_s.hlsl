// IQ3_S matvec rows. Block (GGUF): 110 bytes, 2-aligned, {half d; uint8 qs[64]; uint8 qh[8]; uint8 signs[32];
// uint8 scales[4]} per 256 elements: group ib is 8 grid indices qs[8ib + k] | bit k of qh[ib] << 8 (iq3s_grid, 4
// elements each), 8 elements per pair signed by signs[4ib + l], scale d * (1 + 2 * nibble ib % 2 of scales[ib / 2]).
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
        uint2 sgn[NR];
        uint qh[NR], sc[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 110u;
            d[r0] = wload_half_b(Wsrc, base);
            q[r0] = wload16_ub(Wsrc, base + 2u + 16u * j);
            qh[r0] = wload_u16_b(Wsrc, base + 66u + 2u * j);
            sgn[r0] = wload8_ub(Wsrc, base + 74u + 8u * j);
            sc[r0] = wload_byte_b(Wsrc, base + 106u + j);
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
            uint sw[2] = { sgn[r].x, sgn[r].y };
            float sum = 0;
            [unroll]
            for (uint t = 0; t < 2; t++)
            {
                uint h = (qh[r] >> (8u * t)) & 0xFFu;
                float s = 0;
                [unroll]
                for (uint l = 0; l < 4; l++)
                {
                    uint pair = w[2u * t + l / 2u] >> (16u * (l & 1u));
                    uint sg = (sw[t] >> (8u * l)) & 0xFFu;
                    uint i1 = (pair & 0xFFu) | ((h << (8u - 2u * l)) & 256u);
                    uint i2 = ((pair >> 8) & 0xFFu) | ((h << (7u - 2u * l)) & 256u);
                    s += dot_signed4(iq3s_grid[i1], sg, x[8u * t + 2u * l]) + dot_signed4(iq3s_grid[i2], sg >> 4, x[8u * t + 2u * l + 1u]);
                }
                sum += float(1u + 2u * ((sc[r] >> (4u * t)) & 0xFu)) * s;
            }
            acc[r] += d[r] * sum;
        }
    }
}
