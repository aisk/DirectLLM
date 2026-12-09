// Zero-fill of a buffer range: B[0, count * 16) = 0. 256 threads x 16 bytes per group; 2-D grid (groups_x per row
// of groups). Used for the KV cache slots a DirectML attention pass reads past its last key.
// Constants: count (16-byte words), groups_x. Bindings: u0 = B.
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint count;
    uint groups_x;
};

RWByteAddressBuffer B : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint w = (gid.y * groups_x + gid.x) * 256u + gi;
    if (w < count)
    {
        B.Store4(w * 16u, uint4(0, 0, 0, 0));
    }
}
