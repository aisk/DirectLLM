// F32 matvec: W rows of n_in fp32 values (n_in a multiple of 32).
// Work unit = 32 elements.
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

void rows_partial_b(ByteAddressBuffer W, uint row0, uint lane, inout float acc[NR])
{
    uint units = n_in / 32u;
    for (uint u = lane; u < units; u += TPR)
    {
        float4 xv[8];
        [unroll] for (uint k = 0; k < 8; k++) xv[k] = asfloat(X.Load4(XB + (u * 32u + 4u * k) * 4u));
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            if (row0 + r < n_out)
            {
                uint base = ((row0 + r) * n_in + u * 32u) * 4u;
                float s = 0;
                [unroll]
                for (uint k2 = 0; k2 < 8; k2++)
                {
                    s += dot(asfloat(W.Load4(base + 16u * k2)), xv[k2]);
                }
                acc[r] += s;
            }
        }
    }
}

#include "matvec_main.hlsl"
