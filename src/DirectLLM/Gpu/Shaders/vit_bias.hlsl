// Y[r][c] += b[c] over `count` floats of rows of `cols` (both multiples of 4), then GELU when GELU is defined (the
// tanh form, written as x * sigmoid(2 * sqrt(2/pi) * (x + 0.044715 x^3)), which cannot overflow to NaN).
// 256 threads x 4 elements per group; 2-D grid (groups_x per row).
// Constants: count, cols, groups_x. Bindings: t0 = b fp32 [cols], u0 = Y fp32 (in place).
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint count;
    uint cols;
    uint groups_x;
};

ByteAddressBuffer B : register(t0);
RWByteAddressBuffer Y : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (i >= count)
    {
        return;
    }
    float4 y = asfloat(Y.Load4(i * 4u)) + asfloat(B.Load4((i % cols) * 4u));
#if defined(GELU) && GELU
    float4 z = 1.5957691216057308 * (y + 0.044715 * y * y * y);
    y = y / (1.0 + exp(-z));
#endif
    Y.Store4(i * 4u, asuint(y));
}
