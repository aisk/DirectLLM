// Qwen3.5 gated attention prologue for a batch of tokens, one group per (head, token):
//   Q heads: taken from the [q | gate] projection (per head HD q floats, then HD gate floats), per-head RMSNorm
//            (q_norm), partial NEOX RoPE over the first ROPE dims (pairs (i, i + ROPE/2)), the rest passed
//            through; optionally rounded to fp16; written to Q fp32 [n][q_dim];
//   K heads: per-head RMSNorm (k_norm), the same RoPE, stored as fp16 into the K cache at slot pos0 + t;
//   V heads: stored as fp16 into the V cache at slot pos0 + t.
// RoPE uses a precomputed table [slot][ROPE]: (cos, sin) of pair i at 2i, 2i+1 (CpuOps.RopeCache).
// Thread i of HD/4 owns elements 4i .. 4i+3.
// Defines: HD (head dim, a power of two from 16 to 1024), ROPE (rotated dims, even, <= HD).
// Constants: n_head, n_kv, pos0, eps (float bits), round_q, q_dim, kv_dim.
// Grid: (n_head + 2 * n_kv, n_tokens).
// Bindings: t0 = QG fp32 [n][2 * q_dim], t1 = K fp32 [n][kv_dim], t2 = V fp32 [n][kv_dim],
//           t3 = norm weights fp32 [2][HD] (q_norm, k_norm), t4 = rope table,
//           u0 = Q fp32 [n][q_dim], u1 = K cache fp16, u2 = V cache fp16.
#include "common.hlsl"

#ifndef HD
#define HD 256
#endif
#ifndef ROPE
#define ROPE 64
#endif
#if HD < 16 || HD > 1024 || (HD & (HD - 1)) != 0
#error HD must be a power of two from 16 to 1024
#endif
#if ROPE < 2 || ROPE > HD || (ROPE % 2) != 0
#error ROPE must be even and at most HD
#endif
#define THREADS (HD / 4)
#define RHALF (ROPE / 2)

cbuffer Constants : register(b0)
{
    uint n_head;
    uint n_kv;
    uint pos0;
    uint eps_bits;
    uint round_q;
    uint q_dim;
    uint kv_dim;
};

ByteAddressBuffer QG : register(t0);
ByteAddressBuffer K : register(t1);
ByteAddressBuffer V : register(t2);
ByteAddressBuffer Norms : register(t3);
ByteAddressBuffer Rope : register(t4);
RWByteAddressBuffer Q : register(u0);
RWByteAddressBuffer KC : register(u1);
RWByteAddressBuffer VC : register(u2);

groupshared float partial[THREADS];
groupshared float ys[HD];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint t = gid.y;
    uint pos = pos0 + t;
    uint e = gi * 4u;

    if (h >= n_head + n_kv)
    {
        uint vh = h - n_head - n_kv;
        float4 v = asfloat(V.Load4((t * kv_dim + vh * HD + e) * 4u));
        uint dst = (pos * kv_dim + vh * HD + e) * 2u;
        VC.Store2(dst, uint2(pack_half2(v.x, v.y), pack_half2(v.z, v.w)));
        return;
    }

    bool is_q = h < n_head;
    uint kvh = h - n_head;
    float4 x = is_q ? asfloat(QG.Load4((t * 2u * q_dim + h * 2u * HD + e) * 4u))
                    : asfloat(K.Load4((t * kv_dim + kvh * HD + e) * 4u));
    partial[gi] = dot(x, x);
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
    float scale = 1.0 / sqrt(partial[0] / float(HD) + asfloat(eps_bits));
    float4 w = asfloat(Norms.Load4((is_q ? 0u : HD * 4u) + e * 4u));
    float4 y = x * scale * w;
    ys[e] = y.x;
    ys[e + 1u] = y.y;
    ys[e + 2u] = y.z;
    ys[e + 3u] = y.w;
    GroupMemoryBarrierWithGroupSync();

    float o[4] = { y.x, y.y, y.z, y.w };
    [unroll]
    for (uint c = 0; c < 4; c++)
    {
        uint i = e + c;
        if (i < ROPE)
        {
            uint p = i % RHALF;
            float2 cs = asfloat(Rope.Load2((pos * ROPE + 2u * p) * 4u));
            o[c] = i < RHALF ? ys[i] * cs.x - ys[i + RHALF] * cs.y : ys[i - RHALF] * cs.y + ys[i] * cs.x;
        }
    }

    if (is_q)
    {
        if (round_q != 0)
        {
            [unroll]
            for (uint c2 = 0; c2 < 4; c2++)
            {
                o[c2] = round_f16(o[c2]);
            }
        }
        Q.Store4((t * q_dim + h * HD + e) * 4u, asuint(float4(o[0], o[1], o[2], o[3])));
    }
    else
    {
        uint dst = (pos * kv_dim + kvh * HD + e) * 2u;
        KC.Store2(dst, uint2(pack_half2(o[0], o[1]), pack_half2(o[2], o[3])));
    }
}
