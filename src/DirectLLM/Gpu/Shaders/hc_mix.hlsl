// Qwen4 hyper-connection mixer, the block input: M[t][i] = (1/hc) * sum_s XN[t][s][i] * sigmoid(G[t][s][i]), where
// XN is the per-stream normalized residual and G = W_up · lo (llama.cpp ggml_dsv4_hc_pre_gated; ds4
// ds4_qwen4_cuda.cuh:1805 hc_rows). 256 threads x 4 elements per group; 2-D grid (groups_x per row).
// Constants: count (n * n_embd, a multiple of 4), n_embd, hc, inv_hc (float bits), groups_x.
// Bindings: t0 = XN fp32 [n][hc][n_embd], t1 = G fp32 [n][hc][n_embd], u0 = M fp32 [n][n_embd].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint count;
    uint n_embd;
    uint hc;
    uint inv_hc_bits;
    uint groups_x;
};

ByteAddressBuffer XN : register(t0);
ByteAddressBuffer G : register(t1);
RWByteAddressBuffer M : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (i >= count)
    {
        return;
    }
    uint t = i / n_embd;
    uint e = i % n_embd;
    float4 acc = 0;
    for (uint s = 0; s < hc; s++)
    {
        uint a = ((t * hc + s) * n_embd + e) * 4u;
        float4 x = asfloat(XN.Load4(a));
        float4 g = asfloat(G.Load4(a));
        acc += x / (1.0 + exp(-g));
    }
    M.Store4(i * 4u, asuint(acc * asfloat(inv_hc_bits)));
}
