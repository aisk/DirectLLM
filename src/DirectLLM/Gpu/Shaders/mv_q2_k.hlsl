// Q2_K matvec rows. Block (GGUF): 84 bytes, 4-aligned, {uint8 scales[16]; uint8 qs[64]; half d; half dmin} per 256
// elements. Half h (128 elements) uses qs[32h .. 32h + 32): element 32k + l (k = 0..3, l = 0..31) is
// (qs[32h + l] >> 2k) & 3 with scale byte 8h + 2k + l / 16 (low nibble scale, high nibble min):
// y = d * sc * q - dmin * m. Work unit: 64 elements, shifts k = 2p and 2p + 1 of half h (u & 3 = 2h + p).
#include "wload.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint h = (u >> 1) & 1u;
        uint p = u & 1u;
        uint hd[NR], sc[NR];
        uint4 qa[NR], qb[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 84u;
            hd[r0] = Wsrc.Load(base + 80u);
            sc[r0] = Wsrc.Load(base + 8u * h + 4u * p);
            qa[r0] = Wsrc.Load4(base + 16u + 32u * h);
            qb[r0] = Wsrc.Load4(base + 32u + 32u * h);
        }
        uint xi = b * 256u + 128u * h + 64u * p;
        float4 x[16];
        float sx[4];
        [unroll]
        for (uint g = 0; g < 4; g++)
        {
            float4 s4 = 0;
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
                x[4u * g + k] = asfloat(X.Load4(XB + (xi + 16u * g + 4u * k) * 4u));
                s4 += x[4u * g + k];
            }
            sx[g] = s4.x + s4.y + s4.z + s4.w;
        }
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            uint q[8] = { qa[r].x, qa[r].y, qa[r].z, qa[r].w, qb[r].x, qb[r].y, qb[r].z, qb[r].w };
            float sumd = 0, summ = 0;
            [unroll]
            for (uint g2 = 0; g2 < 4; g2++)
            {
                // Group g2 of the unit: shift 2 (2p + g2 / 2), bytes 4 (g2 & 1) .. + 3 of the 8 q words.
                uint shift = 2u * (2u * p + g2 / 2u);
                float dq = 0;
                [unroll]
                for (uint w = 0; w < 4; w++)
                {
                    dq += dot(u8x4((q[4u * (g2 & 1u) + w] >> shift) & 0x03030303u), x[4u * g2 + w]);
                }
                uint s = (sc[r] >> (8u * g2)) & 0xFFu;
                sumd += float(s & 0xFu) * dq;
                summ += float(s >> 4) * sx[g2];
            }
            acc[r] += half_lo(hd[r]) * sumd - half_hi(hd[r]) * summ;
        }
    }
}
