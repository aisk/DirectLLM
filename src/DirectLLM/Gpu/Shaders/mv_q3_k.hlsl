// Q3_K matvec rows. Block (GGUF): 110 bytes, 2-aligned, {uint8 hmask[32]; uint8 qs[64]; uint8 scales[12]; half d}
// per 256 elements. Like Q2_K, half h uses qs[32h ..): element 32k + l of the half is (qs[32h + l] >> 2k) & 3, minus 4
// where bit 4h + k of hmask[l] is clear, times d * (scale 8h + 2k + l / 16 - 32) (16 packed 6-bit scales).
// Work unit: 64 elements, shifts 2p and 2p + 1 of half h (u & 3 = 2h + p). Reads up to 4 bytes past a block.
#include "wload.hlsl"
#include "wload_u.hlsl"
#include "quant_lowbit.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint h = (u >> 1) & 1u;
        uint p = u & 1u;
        uint4 ma[NR], mb[NR], qa[NR], qb[NR];
        uint2 s01[NR];
        uint s2[NR];
        float d[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 110u;
            ma[r0] = wload16_ub(Wsrc, base);
            mb[r0] = wload16_ub(Wsrc, base + 16u);
            qa[r0] = wload16_ub(Wsrc, base + 32u + 32u * h);
            qb[r0] = wload16_ub(Wsrc, base + 48u + 32u * h);
            s01[r0] = wload8_ub(Wsrc, base + 96u);
            s2[r0] = wload4_ub(Wsrc, base + 104u);
            d[r0] = wload_half_b(Wsrc, base + 108u);
        }
        uint xi = b * 256u + 128u * h + 64u * p;
        float4 x[16];
        [unroll]
        for (uint k = 0; k < 16; k++)
        {
            x[k] = asfloat(X.Load4(XB + (xi + 4u * k) * 4u));
        }
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            uint q[8] = { qa[r].x, qa[r].y, qa[r].z, qa[r].w, qb[r].x, qb[r].y, qb[r].z, qb[r].w };
            uint m[8] = { ma[r].x, ma[r].y, ma[r].z, ma[r].w, mb[r].x, mb[r].y, mb[r].z, mb[r].w };
            float sum = 0;
            [unroll]
            for (uint g2 = 0; g2 < 4; g2++)
            {
                uint kk = 2u * p + g2 / 2u;
                float dq = 0;
                [unroll]
                for (uint w = 0; w < 4; w++)
                {
                    uint i = 4u * (g2 & 1u) + w;
                    uint low = (q[i] >> (2u * kk)) & 0x03030303u;
                    uint clear = (~m[i] >> (4u * h + kk)) & 0x01010101u;
                    dq += dot(u8x4(low) - 4.0 * u8x4(clear), x[4u * g2 + w]);
                }
                sum += scale_q3k(8u * h + 4u * p + g2, s01[r].x, s01[r].y, s2[r]) * dq;
            }
            acc[r] += d[r] * sum;
        }
    }
}
