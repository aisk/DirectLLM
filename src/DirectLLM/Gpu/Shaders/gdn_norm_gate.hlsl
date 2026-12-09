// Gated RMSNorm of a Gated DeltaNet layer's output, in place, one group per (value head, token):
//   o = rms_norm(o) * ssm_norm * silu(z)   (per head of D floats; ssm_norm shared by every head)
// Defines: D (head dim, a power of two from 16 to 1024); SIGMOID: Qwen4's gate, sigmoid(z) instead of silu(z).
// Constants: value_dim (floats between O rows), z_stride (floats between Z rows), z_offset (float index of token
//            0's value head 0 in Z), eps (float bits).
// Grid: (hv, n).
// Bindings: t0 = Z fp32 (the output gate), t1 = ssm_norm fp32 [D], u0 = O fp32 [n][value_dim].
#include "common.hlsl"

#ifndef D
#define D 128
#endif
#define THREADS (D / 4)
#if D < 16 || D > 1024 || (D & (D - 1)) != 0
#error D must be a power of two from 16 to 1024
#endif

cbuffer Constants : register(b0)
{
    uint value_dim;
    uint z_stride;
    uint z_offset;
    uint eps_bits;
};

ByteAddressBuffer Z : register(t0);
ByteAddressBuffer Wn : register(t1);
RWByteAddressBuffer O : register(u0);

groupshared float partial[THREADS];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint t = gid.y;
    uint e = gi * 4u;
    uint oaddr = (t * value_dim + h * D + e) * 4u;
    float4 o = asfloat(O.Load4(oaddr));
    partial[gi] = dot(o, o);
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = THREADS / 2; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            partial[gi] += partial[gi + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float scale = 1.0 / sqrt(partial[0] / float(D) + asfloat(eps_bits));
    float4 w = asfloat(Wn.Load4(e * 4u));
    float4 z = asfloat(Z.Load4((z_offset + t * z_stride + h * D + e) * 4u));
    float4 y = o * scale * w;
#if defined(SIGMOID) && SIGMOID
    y *= 1.0 / (1.0 + exp(-z));
#else
    y *= z / (1.0 + exp(-z));
#endif
    O.Store4(oaddr, asuint(y));
}
