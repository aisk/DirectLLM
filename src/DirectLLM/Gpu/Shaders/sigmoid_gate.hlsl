// Output gate of Qwen3.5's gated attention: A[t][h * HD + j] *= sigmoid(QG[t][h * 2 HD + HD + j]), where QG is
// the [q | gate] projection (per head HD q floats, then HD gate floats). 256 threads x 4 elements per group.
// Constants: count (n * q_dim, a multiple of 4), q_dim, hd (a multiple of 4), groups_x.
// Bindings: t0 = QG fp32 [n][2 * q_dim], u0 = A fp32 [n][q_dim].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint count;
    uint q_dim;
    uint hd;
    uint groups_x;
};

ByteAddressBuffer QG : register(t0);
RWByteAddressBuffer A : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (i >= count)
    {
        return;
    }
    uint t = i / q_dim;
    uint w = i % q_dim;
    uint h = w / hd;
    uint j = w % hd;
    float4 g = asfloat(QG.Load4((t * 2u * q_dim + h * 2u * hd + hd + j) * 4u));
    float4 a = asfloat(A.Load4(i * 4u));
    A.Store4(i * 4u, asuint(a / (1.0 + exp(-g))));
}
