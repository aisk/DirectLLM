// Causal Boolean mask for DirectML MultiheadAttention: M[i, j] = (j <= pos0 + i) for i < rows, j < cols,
// int32, row-major. 256 threads x 4 elements per group; 2-D grid (groups_x per row of groups).
// Constants: rows, cols (a multiple of 4), pos0, groups_x. Bindings: u0 = M.
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint rows;
    uint cols;
    uint pos0;
    uint groups_x;
};

RWByteAddressBuffer M : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint e = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (e >= rows * cols)
    {
        return;
    }
    uint i = e / cols;
    uint j = e - i * cols;
    uint last = pos0 + i;
    uint4 v = uint4(j <= last, j + 1u <= last, j + 2u <= last, j + 3u <= last);
    M.Store4(e * 4u, v);
}
