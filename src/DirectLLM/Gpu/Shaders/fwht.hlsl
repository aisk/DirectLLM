// Rotates heads in place for attention over a rotated q8 KV cache (KvFormat.Rotation): the queries by the K rows'
// rotation before it, its outputs by the V rows' after it.
// Defines: see hadamard.hlsl. Constants: heads, norm (float bits of 1 / sqrt(ROT)). Grid: (heads, n).
// Binding: u0 = X fp32 [n][heads][HD].
#include "common.hlsl"
#include "hadamard.hlsl"

cbuffer Constants : register(b0)
{
    uint heads;
    uint norm_bits;
};

RWByteAddressBuffer X : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint base = (gid.y * heads + gid.x) * HD * 4u + gi * 16u;
    if (gi < HD / 4)
    {
        float4 v = asfloat(X.Load4(base));
        x[4 * gi] = v.x;
        x[4 * gi + 1] = v.y;
        x[4 * gi + 2] = v.z;
        x[4 * gi + 3] = v.w;
    }
    hadamard(gi, asfloat(norm_bits));
    GroupMemoryBarrierWithGroupSync();
    if (gi < HD / 4)
    {
        X.Store4(base, asuint(float4(x[4 * gi], x[4 * gi + 1], x[4 * gi + 2], x[4 * gi + 3])));
    }
}
