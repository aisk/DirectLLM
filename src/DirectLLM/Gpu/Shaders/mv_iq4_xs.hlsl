// IQ4_XS matvec rows. Block (GGUF): 136 bytes, 4-aligned, {half d; uint16 scales_h; uint8 scales_l[4]; uint8 qs[128]}
// per 256 elements: group ib (32 elements, qs[16ib ..), low nibbles first) has the 6-bit scale
// (nibble ib % 2 of scales_l[ib / 2]) | (bits 2ib, 2ib + 1 of scales_h) << 4, minus 32, and kvalues_iq4nl levels.
// Work unit: 64 elements, groups 2j and 2j + 1 (j = u & 3).
#include "wload.hlsl"
#include "quant_lowbit.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint j = u & 3u;
        uint2 hd[NR];
        uint4 qa[NR], qb[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 136u;
            hd[r0] = Wsrc.Load2(base);
            qa[r0] = Wsrc.Load4(base + 8u + 32u * j);
            qb[r0] = Wsrc.Load4(base + 24u + 32u * j);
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
            uint q[8] = { qa[r].x, qa[r].y, qa[r].z, qa[r].w, qb[r].x, qb[r].y, qb[r].z, qb[r].w };
            float sum = 0;
            [unroll]
            for (uint t = 0; t < 2; t++)
            {
                uint ls = ((hd[r].y >> (8u * j + 4u * t)) & 0xFu) | (((hd[r].x >> (16u + 4u * j + 2u * t)) & 3u) << 4);
                float s = 0;
                [unroll]
                for (uint w = 0; w < 4; w++)
                {
                    s += dot(iq4_lo(q[4u * t + w]), x[8u * t + w]) + dot(iq4_hi(q[4u * t + w]), x[8u * t + 4u + w]);
                }
                sum += float(int(ls) - 32) * s;
            }
            acc[r] += half_lo(hd[r].x) * sum;
        }
    }
}
