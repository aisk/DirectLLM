// Q4_0 matvec over the planar layout the DirectML GEMM path reads (GpuKernels.Q4PlanarBytes): the nibbles of all
// rows first, n_in / 2 bytes per row, element 2i in the low nibble of byte i (DirectML's uint4 packing); then, from
// byte align256(n_out * n_in / 2), the fp16 block scales, n_in / 32 per row. Element value (nibble - 8) * d, exactly
// Q4_0's. Work unit = one block (32 values, 16 bytes of nibbles).
#include "common.hlsl"

#ifndef NR
#define NR 1
#endif

cbuffer Constants : register(b0)
{
    uint n_in;
    uint n_out;
    uint groups_x;
    uint aux;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);

#include "matvec_cols.hlsl"
#include "wload.hlsl"

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    uint scales = ((n_out * (n_in / 2u)) + 255u) & ~255u;
    for (uint b = lane; b < nb; b += TPR)
    {
        // All NR blocks first (rows past n_out clamped, discarded by the caller).
        float d[NR];
        uint4 q[NR];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint idx = min(row0 + r0, n_out - 1u) * nb + b;
            q[r0] = Wsrc.Load4(WB + idx * 16u);
            uint sw = Wsrc.Load(WB + scales + ((idx * 2u) & ~3u));
            d[r0] = (idx & 1u) ? half_hi(sw) : half_lo(sw);
        }
        float4 xv[8];
        float4 xs = 0;
        [unroll]
        for (uint k = 0; k < 8; k++)
        {
            xv[k] = asfloat(X.Load4(XB + (b * 32u + 4u * k) * 4u));
            xs += xv[k];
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
                // A dword holds elements 8 k2 .. 8 k2 + 7, the lowest nibble first.
                uint w = qw[k2];
                float4 lo = float4(w & 15u, (w >> 4) & 15u, (w >> 8) & 15u, (w >> 12) & 15u);
                float4 hi = float4((w >> 16) & 15u, (w >> 20) & 15u, (w >> 24) & 15u, w >> 28);
                s += dot(lo, xv[2u * k2]) + dot(hi, xv[2u * k2 + 1u]);
            }
            acc[r] += d[r] * (s - 8.0 * sum);
        }
    }
}

#include "matvec_main.hlsl"
