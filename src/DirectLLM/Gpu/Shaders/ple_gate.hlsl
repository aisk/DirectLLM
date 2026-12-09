// Qwen4 n-gram embedding (PLE) gate, one group per (stream, token) (llama.cpp build_ple; ds4
// ds4_qwen4_cuda.cuh:1902 ngram_gate):
//   sc = <rms_norm(KEY_s) * g_key_s, rms_norm(R_s) * g_query_s> / sqrt(n_embd)
//   gate = sigmoid(sign(sc) * sqrt(max(|sc|, 1e-6)))
//   GATED_s = VALUE * gate,  NORMED_s = rms_norm(GATED_s) * g_conv_s   (the conv input)
// Constants: n_embd (a multiple of 4), hc, eps (float bits). Grid: (hc, n).
// Bindings: t0 = R fp32 [n][hc][n_embd], t1 = KEY fp32 [n][hc][n_embd], t2 = VALUE fp32 [n][n_embd],
//           t3 = gammas fp32 [3][hc][n_embd] (key, query, conv),
//           u0 = GATED fp32 [n][hc][n_embd], u1 = NORMED fp32 [n][hc][n_embd].
#include "common.hlsl"

#define THREADS 256

cbuffer Constants : register(b0)
{
    uint n_embd;
    uint hc;
    uint eps_bits;
};

ByteAddressBuffer R : register(t0);
ByteAddressBuffer KEY : register(t1);
ByteAddressBuffer VALUE : register(t2);
ByteAddressBuffer GAMMA : register(t3);
RWByteAddressBuffer GATED : register(u0);
RWByteAddressBuffer NORMED : register(u1);

groupshared float red[THREADS];

float block_sum(uint gi, float v)
{
    red[gi] = v;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = THREADS / 2; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            red[gi] += red[gi + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float r = red[0];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint s = gid.x;
    uint t = gid.y;
    uint hc_dim = hc * n_embd;
    uint base = (t * hc + s) * n_embd;
    uint gk = s * n_embd, gq = hc_dim + s * n_embd, gc = 2u * hc_dim + s * n_embd;
    float eps = asfloat(eps_bits);
    float sk = 0, sq = 0;
    for (uint i = gi * 4u; i < n_embd; i += THREADS * 4u)
    {
        float4 k = asfloat(KEY.Load4((base + i) * 4u));
        float4 r = asfloat(R.Load4((base + i) * 4u));
        sk += dot(k, k);
        sq += dot(r, r);
    }
    float ik = 1.0 / sqrt(block_sum(gi, sk) / float(n_embd) + eps);
    float iq = 1.0 / sqrt(block_sum(gi, sq) / float(n_embd) + eps);
    float d = 0;
    for (uint i2 = gi * 4u; i2 < n_embd; i2 += THREADS * 4u)
    {
        float4 k = asfloat(KEY.Load4((base + i2) * 4u)) * ik * asfloat(GAMMA.Load4((gk + i2) * 4u));
        float4 r = asfloat(R.Load4((base + i2) * 4u)) * iq * asfloat(GAMMA.Load4((gq + i2) * 4u));
        d += dot(k, r);
    }
    float sc = block_sum(gi, d) / sqrt(float(n_embd));
    float mag = sqrt(max(abs(sc), 1e-6));
    float gate = 1.0 / (1.0 + exp(-(sign(sc) * mag)));
    float ss = 0;
    for (uint i3 = gi * 4u; i3 < n_embd; i3 += THREADS * 4u)
    {
        float4 g = asfloat(VALUE.Load4((t * n_embd + i3) * 4u)) * gate;
        GATED.Store4((base + i3) * 4u, asuint(g));
        ss += dot(g, g);
    }
    float ig = 1.0 / sqrt(block_sum(gi, ss) / float(n_embd) + eps);
    for (uint i4 = gi * 4u; i4 < n_embd; i4 += THREADS * 4u)
    {
        float4 g = asfloat(VALUE.Load4((t * n_embd + i4) * 4u)) * gate;
        NORMED.Store4((base + i4) * 4u, asuint(g * ig * asfloat(GAMMA.Load4((gc + i4) * 4u))));
    }
}
