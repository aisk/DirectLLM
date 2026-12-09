// MoE output and residual: H[t] += sum_j w[t k + j] * D[t k + j] (+ E[t]),
// pairs in selection order, skipping pairs whose slot T[p] is 0xFFFFFFFF
// (computed on the CPU; their contribution arrives in E).
// Define HC (Qwen4, > 0: the stream count): the hyper-connection combine fused in (ds4 moe_reduce,
// ds4_qwen4_cuda.cuh:648): v = Y[t] + the expert sum (+ E[t]) (Y holds the shared expert), then
// H[t][s] += v * 2 sigmoid(INJ[t * inj_stride + inj_offset + s] / hc) for every stream s; H is the residual
// [n][hc][n_embd] and Y is not written.
// Constants: n_embd (multiple of 4), k, has_extra (0/1); HC: inj_stride, inj_offset, inv_hc (float bits).
// Grid: (ceil(n_embd / 1024), n_tokens).
// Bindings: t0 = D fp32 [pairs][n_embd], t1 = weights fp32 [pairs],
// t2 = T uint [pairs], t3 = E fp32 [n][n_embd] (any buffer when has_extra = 0),
// u0 = H fp32 [n][n_embd] ([n][hc][n_embd] with HC); HC: t4 = Y fp32 [n][n_embd], t5 = INJ fp32.
#include "common.hlsl"

#ifndef HC
#define HC 0
#endif

cbuffer Constants : register(b0)
{
    uint n_embd;
    uint k;
    uint has_extra;
#if HC
    uint inj_stride;
    uint inj_offset;
    uint inv_hc_bits;
#endif
};

ByteAddressBuffer D : register(t0);
ByteAddressBuffer Wt : register(t1);
ByteAddressBuffer T : register(t2);
ByteAddressBuffer E : register(t3);
#if HC
ByteAddressBuffer Y : register(t4);
ByteAddressBuffer INJ : register(t5);
#endif
RWByteAddressBuffer H : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = (gid.x * 256u + gi) * 4u;
    uint t = gid.y;
    if (i >= n_embd)
    {
        return;
    }
    float4 acc = 0;
    bool first = true;
    for (uint j = 0; j < k; j++)
    {
        uint p = t * k + j;
        if (T.Load(p * 4u) == 0xFFFFFFFFu)
        {
            continue;
        }
        float w = asfloat(Wt.Load(p * 4u));
        float4 d = asfloat(D.Load4((p * n_embd + i) * 4u));
        acc = first ? d * w : acc + d * w;
        first = false;
    }
    if (has_extra != 0)
    {
        acc += asfloat(E.Load4((t * n_embd + i) * 4u));
    }
#if HC
    // As moe_combine then hc_combine would: Y + acc, then the per-stream weights.
    float4 v = asfloat(Y.Load4((t * n_embd + i) * 4u)) + acc;
    [unroll]
    for (uint s = 0; s < HC; s++)
    {
        float x = asfloat(INJ.Load((t * inj_stride + inj_offset + s) * 4u)) * asfloat(inv_hc_bits);
        float w = 2.0 / (1.0 + exp(-x));
        uint a = ((t * HC + s) * n_embd + i) * 4u;
        H.Store4(a, asuint(asfloat(H.Load4(a)) + v * w));
    }
#else
    uint addr = (t * n_embd + i) * 4u;
    H.Store4(addr, asuint(asfloat(H.Load4(addr)) + acc));
#endif
}
