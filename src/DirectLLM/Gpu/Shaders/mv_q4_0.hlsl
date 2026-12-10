// Q4_0 matvec rows, used by matvec_expert.hlsl (the MTP layer's routed experts). Block layout (GGUF): 18 bytes,
// {half d; uint8 qs[16]}: element j < 16 is (qs[j] & 15) - 8, element j + 16 is (qs[j] >> 4) - 8, times d.
// Blocks are 2-byte aligned: branch-free loads read one extra dword (tensors carry tail padding).
#include "wload.hlsl"
#include "wload_b.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    for (uint b = lane; b < nb; b += TPR)
    {
        // All NR blocks first (rows past n_out clamped, discarded by the caller).
        float d[NR];
        uint4 q[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = WB + (min(row0 + r0, n_out - 1u) * nb + b) * 18u;
            d[r0] = wload_half_b(Wsrc, base);
            q[r0] = wload16_ub(Wsrc, base + 2u);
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
            acc[r] += d[r] * (s - 8.0 * sum);
        }
    }
}
