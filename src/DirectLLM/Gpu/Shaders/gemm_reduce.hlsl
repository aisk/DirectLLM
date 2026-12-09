// Split-K reduction: Y[i] (+)= sum over s = 0 .. S-1, in that order, of
// P[s * count + i], for `count` floats. The fixed order keeps results bitwise
// reproducible. 256 threads x 4 elements per group (the last thread of an odd
// count goes element by element); 2-D grid (groups_x per row).
// Defines: ACC (1 = add to Y). Constants: count, S, groups_x.
// Bindings: t0 = P (partials), u0 = Y.
#include "common.hlsl"

#ifndef ACC
#define ACC 0
#endif

cbuffer Constants : register(b0)
{
    uint count;
    uint S;
    uint groups_x;
};

ByteAddressBuffer P : register(t0);
RWByteAddressBuffer Y : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (i >= count)
    {
        return;
    }
    if (i + 4u <= count)
    {
        float4 v = asfloat(P.Load4(i * 4u));
        for (uint s = 1; s < S; s++)
        {
            v += asfloat(P.Load4((s * count + i) * 4u));
        }
#if ACC
        v = asfloat(Y.Load4(i * 4u)) + v;
#endif
        Y.Store4(i * 4u, asuint(v));
        return;
    }
    for (uint e = i; e < count; e++)
    {
        float v = asfloat(P.Load(e * 4u));
        for (uint s = 1; s < S; s++)
        {
            v += asfloat(P.Load((s * count + e) * 4u));
        }
#if ACC
        v = asfloat(Y.Load(e * 4u)) + v;
#endif
        Y.Store(e * 4u, asuint(v));
    }
}
