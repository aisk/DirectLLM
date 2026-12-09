// Qwen4 QSA indexer queries, in place: Q[t][h] = rope(rms_norm(Q[t][h]) * q_norm, pos0 + t) per indexer head
// (NEOX over the first ROPE dims, table as qsa_pool.hlsl). One group per (head, token), a thread per dim.
// Defines: D (indexer head dim, a power of two from 32 to 512), ROPE.
// Constants: heads, pos0, eps (float bits). Grid: (heads, n).
// Bindings: t0 = q_norm fp32 [D], t1 = rope table, u0 = Q fp32 [n][heads][D].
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
    uint heads;
    uint pos0;
    uint eps_bits;
};

ByteAddressBuffer QN : register(t0);
ByteAddressBuffer Rope : register(t1);
RWByteAddressBuffer Q : register(u0);

groupshared float partial[D];
groupshared float ys[D];

[numthreads(D, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint t = gid.y;
    uint addr = ((t * heads + h) * D + gi) * 4u;
    float x = asfloat(Q.Load(addr));
    partial[gi] = x * x;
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
    float y = x * scale * asfloat(QN.Load(gi * 4u));
    ys[gi] = y;
    GroupMemoryBarrierWithGroupSync();
    float o = y;
    if (gi < ROPE)
    {
        uint pos = pos0 + t;
        uint q = gi % RHALF;
        float2 cs = asfloat(Rope.Load2((pos * ROPE + 2u * q) * 4u));
        o = gi < RHALF ? ys[gi] * cs.x - ys[gi + RHALF] * cs.y : ys[gi - RHALF] * cs.y + ys[gi] * cs.x;
    }
    Q.Store(addr, asuint(o));
}
