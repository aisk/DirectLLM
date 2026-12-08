// Merges the per-chunk partial results of attn.hlsl: with M = max_c m_c and
// w_c = exp(m_c - M), out = sum_c w_c o_c / sum_c w_c l_c.
// Define HD. Constants: n_head, n_chunks, q_dim. Grid: (n_head, n_tokens).
// Bindings: t0 = partials fp32 [n][n_head][n_chunks][HD + 2], u0 = O fp32 [n][q_dim].
#include "common.hlsl"

#ifndef HD
#define HD 128
#endif

cbuffer Constants : register(b0)
{
    uint n_head;
    uint n_chunks;
    uint q_dim;
};

ByteAddressBuffer Part : register(t0);
RWByteAddressBuffer O : register(u0);

[numthreads(HD, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint t = gid.y;
    uint stride = (HD + 2u) * 4u;
    uint base = (t * n_head + h) * n_chunks * stride;
    float big = -1e30;
    for (uint c = 0; c < n_chunks; c++)
    {
        big = max(big, asfloat(Part.Load(base + c * stride + HD * 4u)));
    }
    float sum_l = 0;
    float sum_o = 0;
    for (uint c2 = 0; c2 < n_chunks; c2++)
    {
        uint b = base + c2 * stride;
        float2 ml = asfloat(Part.Load2(b + HD * 4u));
        float w = exp(ml.x - big);
        sum_l += w * ml.y;
        sum_o += w * asfloat(Part.Load(b + gi * 4u));
    }
    O.Store((t * q_dim + h * HD + gi) * 4u, asuint(sum_o / sum_l));
}
