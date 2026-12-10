// IQ2_XXS matvec rows. Block (GGUF): 66 bytes, 2-aligned, {half d; uint8 qs[64]} per 256 elements: group ib (32
// elements) is 8 bytes {4 grid indices; uint32 aux}: 8 elements per index from iq2xxs_grid, signed by
// ksigns((aux >> 7l) & 127), scale d * (0.5 + (aux >> 28)) / 4. Work unit: 64 elements, groups 2j and 2j + 1.
#include "wload.hlsl"
#include "wload_b.hlsl"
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
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 66u;
            d[r0] = wload_half_b(Wsrc, base);
            q[r0] = wload16_ub(Wsrc, base + 2u + 16u * j);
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
                uint idx = w[2u * t];
                uint aux = w[2u * t + 1u];
                float s = 0;
                [unroll]
                for (uint l = 0; l < 4; l++)
                {
                    uint2 g = iq2xxs_grid[(idx >> (8u * l)) & 0xFFu];
                    uint sg = ksigns((aux >> (7u * l)) & 127u);
                    s += dot_signed4(g.x, sg, x[8u * t + 2u * l]) + dot_signed4(g.y, sg >> 4, x[8u * t + 2u * l + 1u]);
                }
                sum += (0.5 + float(aux >> 28)) * 0.25 * s;
            }
            acc[r] += d[r] * sum;
        }
    }
}
