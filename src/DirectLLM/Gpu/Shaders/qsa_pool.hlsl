// Qwen4 QSA indexer: the pooled key of each pool a batch completes (llama.cpp build_qsa_sel; ds4
// ds4_qwen4_cuda.cuh:77 block_key): pooled[p] = f16(rope(rms_norm(mean of the raw keys of cells
// [p * ratio, (p + 1) * ratio)) * k_norm, position p * ratio)). NEOX RoPE over the first ROPE dims (pairs
// (i, i + ROPE/2)), the table [slot][ROPE] holding (cos, sin) of pair i at 2i, 2i+1 (CpuOps.RopeCache).
// One group per pool, a thread per dim.
// Defines: D (indexer head dim, a power of two from 32 to 512), ROPE (even, at most D).
// Constants: pool0 (first pool), ratio, eps (float bits). Grid: (pools).
// Bindings: t0 = RAW fp16 [capacity][D], t1 = k_norm fp32 [D], t2 = rope table, u0 = POOLED fp16 [pools][D].
#include "common.hlsl"

#ifndef D
#define D 128
#endif
#ifndef ROPE
#define ROPE 64
#endif
#define RHALF (ROPE / 2)

cbuffer Constants : register(b0)
{
    uint pool0;
    uint ratio;
    uint eps_bits;
};

ByteAddressBuffer RAW : register(t0);
ByteAddressBuffer KN : register(t1);
ByteAddressBuffer Rope : register(t2);
RWByteAddressBuffer POOLED : register(u0);

groupshared float partial[D];
groupshared float ys[D];

[numthreads(D, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint p = pool0 + gid.x;
    float acc = 0;
    for (uint m = 0; m < ratio; m++)
    {
        acc += load_half_a2(RAW, ((p * ratio + m) * D + gi) * 2u);
    }
    float mean = acc * (1.0 / float(ratio));
    partial[gi] = mean * mean;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = D / 2; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            partial[gi] += partial[gi + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float scale = 1.0 / sqrt(partial[0] / float(D) + asfloat(eps_bits));
    float y = mean * scale * asfloat(KN.Load(gi * 4u));
    ys[gi] = y;
    GroupMemoryBarrierWithGroupSync();
    float o = y;
    if (gi < ROPE)
    {
        uint pos = p * ratio;
        uint q = gi % RHALF;
        float2 cs = asfloat(Rope.Load2((pos * ROPE + 2u * q) * 4u));
        o = gi < RHALF ? ys[gi] * cs.x - ys[gi + RHALF] * cs.y : ys[gi - RHALF] * cs.y + ys[gi] * cs.x;
    }
    GroupMemoryBarrierWithGroupSync();
    ys[gi] = o;
    GroupMemoryBarrierWithGroupSync();
    if ((gi & 1u) == 0)
    {
        POOLED.Store((p * D + gi) * 2u, pack_half2(ys[gi], ys[gi + 1u]));
    }
}
