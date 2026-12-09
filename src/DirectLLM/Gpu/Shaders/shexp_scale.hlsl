// Shared-expert gate of Qwen3.5 MoE: G[t][j] *= sigmoid(dot(X[t], W)) for j < cols, where X is the FFN input
// (normalized hidden) and W the ffn_gate_inp_shexp vector. Scaling the down projection's input by the per-token
// gate equals scaling its output. One group of 256 threads per token.
// Constants: dim (a multiple of 4), cols (a multiple of 4).
// Bindings: t0 = X fp32 [n][dim], t1 = W fp32 [dim], u0 = G fp32 [n][cols].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint dim;
    uint cols;
};

ByteAddressBuffer X : register(t0);
ByteAddressBuffer W : register(t1);
RWByteAddressBuffer G : register(u0);

groupshared float red[256];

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
    for (uint j = gi * 4u; j < cols; j += 1024u)
    {
        uint o = (t * cols + j) * 4u;
        G.Store4(o, asuint(asfloat(G.Load4(o)) * g));
    }
}
