// IQ4_NL and MXFP4 matvec rows (32-element blocks of 16 nibble bytes into a 16-level table; low nibbles are
// elements 0..15, high nibbles 16..31). IQ4_NL (MXFP4 undefined): 18 bytes, 2-aligned, {half d; uint8 qs[16]},
// kvalues_iq4nl. MXFP4 (MXFP4 defined): 17 bytes, any alignment, {uint8 e; uint8 qs[16]}, kvalues_mxfp4 times
// 2^(e - 128). Work unit: one block.
#include "wload.hlsl"
#include "wload_u.hlsl"
#include "quant_lowbit.hlsl"

#ifdef MXFP4
#define KV_LO fp4_lo
#define KV_HI fp4_hi
#else
#define KV_LO iq4_lo
#define KV_HI iq4_hi
#endif

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    for (uint b = lane; b < nb; b += TPR)
    {
        float d[NR];
        uint4 q[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint row = min(row0 + r0, n_out - 1u);
#ifdef MXFP4
            uint base = WB + (row * nb + b) * 17u;
            d[r0] = e8m0_half(wload_byte_b(Wsrc, base));
            q[r0] = wload16_u1(Wsrc, base + 1u);
#else
            uint base = WB + (row * nb + b) * 18u;
            d[r0] = wload_half_b(Wsrc, base);
            q[r0] = wload16_ub(Wsrc, base + 2u);
#endif
        }
        float4 xl[4];
        float4 xh[4];
        [unroll]
        for (uint k = 0; k < 4; k++)
        {
            xl[k] = asfloat(X.Load4(XB + (b * 32u + 4u * k) * 4u));
            xh[k] = asfloat(X.Load4(XB + (b * 32u + 16u + 4u * k) * 4u));
        }
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            uint qw[4] = { q[r].x, q[r].y, q[r].z, q[r].w };
            float s = 0;
            [unroll]
            for (uint k2 = 0; k2 < 4; k2++)
            {
                s += dot(KV_LO(qw[k2]), xl[k2]) + dot(KV_HI(qw[k2]), xh[k2]);
            }
            acc[r] += d[r] * s;
        }
    }
}
