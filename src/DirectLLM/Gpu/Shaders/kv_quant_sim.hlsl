// Simulated int8 KV rows (docs/design-agent-context.md phase 0.2, debug key kv-sim): rows [pos0, pos0 + n) of an
// fp16 K or V cache are replaced in place by what an int8 cache with one fp16 scale per row and KV head would give
// back: optionally rotated by the orthonormal Walsh-Hadamard matrix over blocks of ROT values (llama.cpp #21038),
// scaled by max|x| / 127 (rounded to fp16), rounded to int8, scaled back and rotated back (H is its own inverse).
// Rotating back here is what rotating Q (for K) or the attention output (for V) would undo, so the attention kernels
// stay as they are.
// Define HD (64, 128 or 256). Constants: kv_dim, pos0, rot (block size; 0 or 1 = no rotation). Grid: (n_kv, n).
// Binding: u0 = cache fp16 [slots][kv_dim].
#include "common.hlsl"

cbuffer Constants : register(b0)
{
    uint kv_dim;
    uint pos0;
    uint rot;
};

RWByteAddressBuffer C : register(u0);

groupshared float x[HD];
groupshared float red[64];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint base = ((pos0 + gid.y) * kv_dim + gid.x * HD) * 2u;
    for (uint i = gi; i < HD / 2; i += 64)
    {
        uint w = C.Load(base + i * 4u);
        x[2 * i] = half_lo(w);
        x[2 * i + 1] = half_hi(w);
    }
    for (uint pass = 0; pass < 2; pass++)
    {
        if (pass == 1)
        {
            // Quantize: the row's max |x|, an fp16 scale, int8 steps.
            GroupMemoryBarrierWithGroupSync();
            float m = 0;
            for (uint j = gi; j < HD; j += 64)
            {
                m = max(m, abs(x[j]));
            }
            red[gi] = m;
            GroupMemoryBarrierWithGroupSync();
            for (uint s = 32; s > 0; s >>= 1)
            {
                if (gi < s)
                {
                    red[gi] = max(red[gi], red[gi + s]);
                }
                GroupMemoryBarrierWithGroupSync();
            }
            float scale = round_f16(red[0] / 127.0);
            float inv = scale > 0 ? 1.0 / scale : 0.0;
            for (uint j2 = gi; j2 < HD; j2 += 64)
            {
                x[j2] = clamp(round(x[j2] * inv), -127.0, 127.0) * scale;
            }
        }
        if (rot > 1)
        {
            // In-place FWHT over blocks of `rot` values, normalized.
            for (uint len = 1; len < rot; len *= 2)
            {
                GroupMemoryBarrierWithGroupSync();
                for (uint b = gi; b < HD / 2; b += 64)
                {
                    uint a = (b / len) * 2u * len + b % len;
                    float u = x[a], v = x[a + len];
                    x[a] = u + v;
                    x[a + len] = u - v;
                }
            }
            GroupMemoryBarrierWithGroupSync();
            float norm = rsqrt(float(rot));
            for (uint j3 = gi; j3 < HD; j3 += 64)
            {
                x[j3] *= norm;
            }
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i2 = gi; i2 < HD / 2; i2 += 64)
    {
        C.Store(base + i2 * 4u, pack_half2(x[2 * i2], x[2 * i2 + 1]));
    }
}
