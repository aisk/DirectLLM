// F16 matvec: W rows of n_in fp16 values (n_in a multiple of 32, so rows are
// 64-byte aligned). Work unit = 32 elements. With BF16 = 1 (matvec_bf16.hlsl)
// the values are bf16.
#include "common.hlsl"

#ifndef BF16
#define BF16 0
#endif
#if BF16
#define W16_LO bf16_lo
#define W16_HI bf16_hi
#else
#define W16_LO half_lo
#define W16_HI half_hi
#endif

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

void rows_partial_b(ByteAddressBuffer W, uint row0, uint lane, inout float acc[NR])
{
    uint units = n_in / 32u;
    for (uint u = lane; u < units; u += TPR)
    {
        // All NR rows' loads first (rows past n_out clamped, discarded by the caller).
        uint4 w[NR][4];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            uint base = (min(row0 + r0, n_out - 1u) * n_in + u * 32u) * 2u;
            [unroll] for (uint k0 = 0; k0 < 4; k0++) w[r0][k0] = W.Load4(base + 16u * k0);
        }
        float4 xv[8];
        [unroll] for (uint k = 0; k < 8; k++) xv[k] = asfloat(X.Load4(XB + (u * 32u + 4u * k) * 4u));
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            float s = 0;
            [unroll]
            for (uint k2 = 0; k2 < 4; k2++)
            {
                uint4 h = w[r][k2];
                s += dot(float4(W16_LO(h.x), W16_HI(h.x), W16_LO(h.y), W16_HI(h.y)), xv[2 * k2]);
                s += dot(float4(W16_LO(h.z), W16_HI(h.z), W16_LO(h.w), W16_HI(h.w)), xv[2 * k2 + 1]);
            }
            acc[r] += s;
        }
    }
}

#include "matvec_main.hlsl"
