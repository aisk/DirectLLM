// Qwen4 hyper-connection mixer, low-rank activation: LO[t][j] = silu(D[t * d_stride + j] / hc) for j < lr, where
// D holds the W_down (· xn) rows of each token (merged down_inject: lr down rows, then hc inject rows).
// 256 threads x 1 element per group; 2-D grid (groups_x per row).
// Constants: count (n * lr), lr, d_stride, inv_hc (float bits), groups_x.
// Bindings: t0 = D fp32 [n][d_stride], u0 = LO fp32 [n][lr].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint count;
    uint lr;
    uint d_stride;
    uint inv_hc_bits;
    uint groups_x;
};

ByteAddressBuffer D : register(t0);
RWByteAddressBuffer LO : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = (gid.y * groups_x + gid.x) * 256u + gi;
    if (i >= count)
    {
        return;
    }
    uint t = i / lr;
    uint j = i % lr;
    float v = asfloat(D.Load((t * d_stride + j) * 4u)) * asfloat(inv_hc_bits);
    LO.Store(i * 4u, asuint(v / (1.0 + exp(-v))));
}
