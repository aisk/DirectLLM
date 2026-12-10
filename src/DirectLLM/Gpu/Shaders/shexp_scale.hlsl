// Shared-expert gate of Qwen3.5 MoE: G[t][j] *= sigmoid(dot(X[t], W)) for j < cols, where X is the FFN input
// (normalized hidden) and W the ffn_gate_inp_shexp vector. Scaling the down projection's input by the per-token
// gate equals scaling its output. One group of 256 threads per token.
// Constants: dim (a multiple of 4), cols (a multiple of 4).
// Bindings: t0 = X fp32 [n][dim], t1 = W fp32 [dim], u0 = G fp32 [n][cols].
// SWIGLU: G is written, not scaled in place: G[t][j] = silu(GU[t][j]) * GU[t][cols + j] * gate, from t2 = GU fp32
// [n][2 cols] (the stacked [gate | up] projection), with silu_mul.hlsl's arithmetic.
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint dim;
    uint cols;
};

ByteAddressBuffer X : register(t0);
ByteAddressBuffer W : register(t1);
#ifdef SWIGLU
ByteAddressBuffer GU : register(t2);
#endif
RWByteAddressBuffer G : register(u0);

groupshared float red[256];
#ifdef SWIGLU
groupshared float4 act[256];
#endif

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t = gid.x;
    float acc = 0;
    for (uint i = gi * 4u; i < dim; i += 1024u)
    {
        acc += dot(asfloat(X.Load4((t * dim + i) * 4u)), asfloat(W.Load4(i * 4u)));
    }
    red[gi] = acc;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 128u; s > 0u; s >>= 1u)
    {
        if (gi < s)
        {
            red[gi] += red[gi + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float g = 1.0 / (1.0 + exp(-red[0]));
#ifdef SWIGLU
    // silu(gate) * up goes through groupshared memory before the gate scale, so the compiler cannot fold the two
    // products into another order: the result has the bits of silu_mul.hlsl followed by the plain scale.
    for (uint base = 0; base < cols; base += 1024u)
    {
        uint j = base + gi * 4u;
        if (j < cols)
        {
            float4 a = asfloat(GU.Load4((t * 2u * cols + j) * 4u));
            float4 u = asfloat(GU.Load4((t * 2u * cols + cols + j) * 4u));
            act[gi] = a / (1.0 + exp(-a)) * u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (j < cols)
        {
            G.Store4((t * cols + j) * 4u, asuint(act[gi] * g));
        }
        GroupMemoryBarrierWithGroupSync();
    }
#else
    for (uint j = gi * 4u; j < cols; j += 1024u)
    {
        uint o = (t * cols + j) * 4u;
        G.Store4(o, asuint(asfloat(G.Load4(o)) * g));
    }
#endif
}
