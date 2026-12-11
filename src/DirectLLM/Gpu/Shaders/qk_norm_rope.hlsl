// Dense attention prologue for a batch of tokens, one group per (head, token):
//   Q heads: per-head RMSNorm (q_norm), NEOX RoPE, optionally rounded to fp16,
//            written back in place (fp32);
//   K heads: per-head RMSNorm (k_norm), NEOX RoPE, stored as fp16 into the
//            K cache at slot pos0 + t;
//   V heads: stored as fp16 into the V cache at slot pos0 + t.
// RoPE uses a precomputed table [slot][HD]: (cos, sin) of pair i at 2i, 2i+1,
// computed on the CPU exactly like CpuOps.RopeCache.
//
// Thread i of HD/4 owns dims 2i, 2i+1 and their NEOX partners 2i+HD/2, 2i+1+HD/2.
// Define HD (head dim, a power of two from 8 to 512).
// Constants: n_head, n_kv, pos0, eps (float bits), round_q, q_dim, kv_dim, q_scale (float bits).
// Grid: (n_head + 2 * n_kv, n_tokens).
// Bindings: t0 = K fp32 [n][kv_dim], t1 = V fp32 [n][kv_dim],
//           t2 = norm weights fp32 [2][HD] (q_norm, k_norm), t3 = rope table,
//           u0 = Q fp32 [n][q_dim], u1 = K cache fp16, u2 = V cache fp16.
// QIN: Q is read from t4 (a stacked [q | k | v] projection) instead of in place; u0 only receives it.
// NONORM: no q/k norm (t2 is bound but not read).
// BIAS: the projection biases are added first: q bias [q_dim] and k | v bias [2][kv_dim] in the next two SRVs.
// INTERLEAVED: RoPE turns adjacent pairs (ggml's NORM mode): the thread's pairs are (2i, 2i+1) and
//              (2i+HD/2, 2i+1+HD/2), turned by pairs i and i+HD/4 of the table.
// Q is multiplied by q_scale after RoPE (1 except for a family with its own attention scale).
#include "common.hlsl"

#ifndef HD
#define HD 128
#endif
#if HD < 8 || HD > 512 || (HD & (HD - 1)) != 0
#error HD must be a power of two from 8 to 512 (the reduction runs over HD/4 threads)
#endif
#define THREADS (HD / 4)
#define HALF (HD / 2)

cbuffer Constants : register(b0)
{
    uint n_head;
    uint n_kv;
    uint pos0;
    uint eps_bits;
    uint round_q;
    uint q_dim;
    uint kv_dim;
    uint q_scale_bits;
};

ByteAddressBuffer K : register(t0);
ByteAddressBuffer V : register(t1);
ByteAddressBuffer Norms : register(t2);
ByteAddressBuffer Rope : register(t3);
#ifdef QIN
ByteAddressBuffer QI : register(t4);
#ifdef BIAS
ByteAddressBuffer QB : register(t5);
ByteAddressBuffer KVB : register(t6);
#endif
#elif defined(BIAS)
ByteAddressBuffer QB : register(t4);
ByteAddressBuffer KVB : register(t5);
#endif
RWByteAddressBuffer Q : register(u0);
RWByteAddressBuffer KC : register(u1);
RWByteAddressBuffer VC : register(u2);

groupshared float partial[THREADS];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint t = gid.y;
    uint pos = pos0 + t;
    uint a = 2u * gi;
    uint b = a + HALF;

    if (h >= n_head + n_kv)
    {
        // V head: convert and store.
        uint vh = h - n_head - n_kv;
        uint src = (t * kv_dim + vh * HD) * 4u;
        float2 va = asfloat(V.Load2(src + a * 4u));
        float2 vb = asfloat(V.Load2(src + b * 4u));
#ifdef BIAS
        uint vbias = (kv_dim + vh * HD) * 4u;
        va += asfloat(KVB.Load2(vbias + a * 4u));
        vb += asfloat(KVB.Load2(vbias + b * 4u));
#endif
        uint dst = (pos * kv_dim + vh * HD) * 2u;
        VC.Store(dst + a * 2u, pack_half2(va.x, va.y));
        VC.Store(dst + b * 2u, pack_half2(vb.x, vb.y));
        return;
    }

    bool is_q = h < n_head;
    uint kvh = h - n_head;
    float2 xa, xb;
    if (is_q)
    {
        uint src = (t * q_dim + h * HD) * 4u;
#ifdef QIN
        xa = asfloat(QI.Load2(src + a * 4u));
        xb = asfloat(QI.Load2(src + b * 4u));
#else
        xa = asfloat(Q.Load2(src + a * 4u));
        xb = asfloat(Q.Load2(src + b * 4u));
#endif
#ifdef BIAS
        xa += asfloat(QB.Load2((h * HD + a) * 4u));
        xb += asfloat(QB.Load2((h * HD + b) * 4u));
#endif
    }
    else
    {
        uint src = (t * kv_dim + kvh * HD) * 4u;
        xa = asfloat(K.Load2(src + a * 4u));
        xb = asfloat(K.Load2(src + b * 4u));
#ifdef BIAS
        xa += asfloat(KVB.Load2((kvh * HD + a) * 4u));
        xb += asfloat(KVB.Load2((kvh * HD + b) * 4u));
#endif
    }

#ifdef NONORM
    float2 ya = xa;
    float2 yb = xb;
#else
    partial[gi] = dot(xa, xa) + dot(xb, xb);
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

    uint wbase = is_q ? 0u : HD * 4u;
    float2 wa = asfloat(Norms.Load2(wbase + a * 4u));
    float2 wb = asfloat(Norms.Load2(wbase + b * 4u));
    float2 ya = xa * scale * wa;
    float2 yb = xb * scale * wb;
#endif

#ifdef INTERLEAVED
    // (cos, sin) of the pairs (a, a+1) and (b, b+1): table pairs a/2 and b/2.
    float2 ca = asfloat(Rope.Load2((pos * HD + a) * 4u));
    float2 cb = asfloat(Rope.Load2((pos * HD + b) * 4u));
    float2 oa = float2(ya.x * ca.x - ya.y * ca.y, ya.x * ca.y + ya.y * ca.x);
    float2 ob = float2(yb.x * cb.x - yb.y * cb.y, yb.x * cb.y + yb.y * cb.x);
#else
    // (cos, sin) of pairs a and a+1.
    float4 cs = asfloat(Rope.Load4((pos * HD + 2u * a) * 4u));
    float2 oa = float2(ya.x * cs.x - yb.x * cs.y, ya.y * cs.z - yb.y * cs.w);
    float2 ob = float2(ya.x * cs.y + yb.x * cs.x, ya.y * cs.w + yb.y * cs.z);
#endif

    if (is_q)
    {
        float qs = asfloat(q_scale_bits);
        oa *= qs;
        ob *= qs;
        if (round_q != 0)
        {
            oa = float2(round_f16(oa.x), round_f16(oa.y));
            ob = float2(round_f16(ob.x), round_f16(ob.y));
        }
        uint dst = (t * q_dim + h * HD) * 4u;
        Q.Store2(dst + a * 4u, asuint(oa));
        Q.Store2(dst + b * 4u, asuint(ob));
    }
    else
    {
        uint dst = (pos * kv_dim + kvh * HD) * 2u;
        KC.Store(dst + a * 2u, pack_half2(oa.x, oa.y));
        KC.Store(dst + b * 2u, pack_half2(ob.x, ob.y));
    }
}
