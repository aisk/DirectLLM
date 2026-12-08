// MoE output and residual: H[t] += sum_j w[t k + j] * D[t k + j] (+ E[t]),
// pairs in selection order, skipping pairs whose slot T[p] is 0xFFFFFFFF
// (computed on the CPU; their contribution arrives in E).
// Constants: n_embd (multiple of 4), k, has_extra (0/1).
// Grid: (ceil(n_embd / 1024), n_tokens).
// Bindings: t0 = D fp32 [pairs][n_embd], t1 = weights fp32 [pairs],
// t2 = T uint [pairs], t3 = E fp32 [n][n_embd] (any buffer when has_extra = 0),
// u0 = H fp32 [n][n_embd].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint n_embd;
    uint k;
    uint has_extra;
};

ByteAddressBuffer D : register(t0);
ByteAddressBuffer Wt : register(t1);
ByteAddressBuffer T : register(t2);
ByteAddressBuffer E : register(t3);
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
    uint addr = (t * n_embd + i) * 4u;
    H.Store4(addr, asuint(asfloat(H.Load4(addr)) + acc));
}
