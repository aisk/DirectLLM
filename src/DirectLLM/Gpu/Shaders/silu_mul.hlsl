// G = silu(G) * U, element-wise over `count` floats (a multiple of 4).
// 256 threads x 4 elements per group; 2-D grid (groups_x per row).
// Constants: count, groups_x. Bindings: t0 = U, u0 = G (in place).
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint count;
    uint groups_x;
};

ByteAddressBuffer U : register(t0);
RWByteAddressBuffer G : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (i >= count)
    {
        return;
    }
    float4 g = asfloat(G.Load4(i * 4u));
    float4 u = asfloat(U.Load4(i * 4u));
    G.Store4(i * 4u, asuint(g / (1.0 + exp(-g)) * u));
}
