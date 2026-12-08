// A[p][i] = silu(GU[p][i]) * GU[p][nff + i]: the fused [gate | up] expert
// output of each pair, element-wise. 256 threads x 4 elements per group,
// 2-D grid (groups_x per row). Constants: nff (multiple of 4), count
// (pairs * nff), groups_x. Bindings: t0 = GU fp32 [pairs][2 nff], u0 = A fp32 [pairs][nff].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint nff;
    uint count;
    uint groups_x;
};

ByteAddressBuffer GU : register(t0);
RWByteAddressBuffer A : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (i >= count)
    {
        return;
    }
    uint p = i / nff;
    uint c = i % nff;
    uint src = (p * 2u * nff + c) * 4u;
    float4 g = asfloat(GU.Load4(src));
    float4 u = asfloat(GU.Load4(src + nff * 4u));
    A.Store4(i * 4u, asuint(g / (1.0 + exp(-g)) * u));
}
