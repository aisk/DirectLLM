// Rounds fp32 activations in place to what ggml's Q8_0 quantization of them holds (quantize_row_q8_0): per block of
// 32, d = amax / 127 kept as fp16, q = round_even(x * 127 / amax), x = q * d. A GEMM over Q8_0 weights then sees the
// activations the CPU's integer dot product (and llama.cpp's) sees, up to the order of the sums.
// One thread per block. Constants: blocks, groups_x. Grid: 2-D, 256 blocks per group.
// Bindings: u0 = X fp32 [blocks * 32] (in place).
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint blocks;
    uint groups_x;
};

RWByteAddressBuffer X : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint b = (gid.y * groups_x + gid.x) * 256u + gi;
    if (b >= blocks)
    {
        return;
    }
    uint base = b * 128u;
    float4 v[8];
    float amax = 0;
    [unroll]
    for (uint i = 0; i < 8; i++)
    {
        v[i] = asfloat(X.Load4(base + i * 16u));
        float4 a = abs(v[i]);
        amax = max(amax, max(max(a.x, a.y), max(a.z, a.w)));
    }
    float d = round_f16(amax / 127.0);
    // A block whose scale rounds to fp16 zero dequantizes to zeros. Testing d rather than amax also keeps a block of
    // denormals (GELU of large negative inputs), which the GPU may flush to zero in the division, from giving
    // 0 * inf = NaN.
    float id = d != 0 ? 127.0 / amax : 0.0;
    [unroll]
    for (uint j = 0; j < 8; j++)
    {
        X.Store4(base + j * 16u, asuint(round(v[j] * id) * d));
    }
}
