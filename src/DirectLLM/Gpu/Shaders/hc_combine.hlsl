// Qwen4 hyper-connection combine: R[t][s][i] += Y[t][i] * 2 * sigmoid(INJ[t * inj_stride + inj_offset + s] / hc)
// (llama.cpp build_hc_combine; ds4 ds4_qwen4_cuda.cuh:1791 hc_combine). INJ holds the raw W_inject · xn rows.
// 256 threads x 4 elements per group. Grid: (ceil(n_embd / 1024), n).
// Constants: n_embd (a multiple of 4), hc, inj_stride, inj_offset, inv_hc (float bits).
// Bindings: t0 = Y fp32 [n][n_embd], t1 = INJ fp32, u0 = R fp32 [n][hc][n_embd].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint n_embd;
    uint hc;
    uint inj_stride;
    uint inj_offset;
    uint inv_hc_bits;
};

ByteAddressBuffer Y : register(t0);
ByteAddressBuffer INJ : register(t1);
RWByteAddressBuffer R : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = (gid.x * 256u + gi) * 4u;
    uint t = gid.y;
    if (i >= n_embd)
    {
        return;
    }
    float4 y = asfloat(Y.Load4((t * n_embd + i) * 4u));
    for (uint s = 0; s < hc; s++)
    {
        float v = asfloat(INJ.Load((t * inj_stride + inj_offset + s) * 4u)) * asfloat(inv_hc_bits);
        float w = 2.0 / (1.0 + exp(-v));
        uint a = ((t * hc + s) * n_embd + i) * 4u;
        R.Store4(a, asuint(asfloat(R.Load4(a)) + y * w));
    }
}
