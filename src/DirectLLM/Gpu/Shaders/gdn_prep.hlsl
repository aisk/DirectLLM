// Gated DeltaNet prologue after the conv, one group per (head, token):
//   groups h < 2 * hk: L2-normalize q head h (h < hk) or k head h - hk of token t in place, as llama.cpp's
//     build_gdn_l2_norm: x / sqrt(sum(x^2) + eps), computed as x * rsqrt(mean(x^2) + eps / D) / sqrt(D);
//   group h == 2 * hk: the gates of token t's hv value heads: g = softplus(alpha + dt_bias) * ssm_a (ggml
//     softplus: x > 20 ? x : log(1 + exp(x))), beta = sigmoid(b).
// Defines: D (head dim, a multiple of 4).
// Constants: n, hk, hv, channels (floats between conv rows), eps (float bits), fused (1: BA rows are
//            [beta (hv) | alpha (hv)]; 0: [n][hv] beta, then [n][hv] alpha).
// Grid: (2 * hk + 1, n).
// Bindings: t0 = BA fp32, t1 = params fp32 [2][hv] (dt_bias, ssm_a), u0 = conv output fp32 [n][channels]
//           (q heads, then k heads, then v), u1 = GB fp32 [n][hv] g, then [n][hv] beta.
#include "common.hlsl"

#ifndef D
#define D 128
#endif
#if D % 4 != 0
#error D must be a multiple of 4
#endif
#define THREADS 64

cbuffer Constants : register(b0)
{
    uint n;
    uint hk;
    uint hv;
    uint channels;
    uint eps_bits;
    uint fused;
};

ByteAddressBuffer BA : register(t0);
ByteAddressBuffer Params : register(t1);
RWByteAddressBuffer Conv : register(u0);
RWByteAddressBuffer GB : register(u1);

groupshared float partial[THREADS];

float softplus(float x)
{
    return x > 20.0 ? x : log(1.0 + exp(x));
}

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint t = gid.y;
    if (h == 2u * hk)
    {
        for (uint j = gi; j < hv; j += THREADS)
        {
            float b = fused != 0 ? asfloat(BA.Load((t * 2u * hv + j) * 4u)) : asfloat(BA.Load((t * hv + j) * 4u));
            float a = fused != 0 ? asfloat(BA.Load((t * 2u * hv + hv + j) * 4u))
                                 : asfloat(BA.Load((n * hv + t * hv + j) * 4u));
            float dt = asfloat(Params.Load(j * 4u));
            float sa = asfloat(Params.Load((hv + j) * 4u));
            GB.Store((t * hv + j) * 4u, asuint(softplus(a + dt) * sa));
            GB.Store((n * hv + t * hv + j) * 4u, asuint(1.0 / (1.0 + exp(-b))));
        }
        return;
    }
    uint base = (t * channels + h * D) * 4u;
    float sum = 0;
    for (uint i = gi * 4u; i < D; i += THREADS * 4u)
    {
        float4 v = asfloat(Conv.Load4(base + i * 4u));
        sum += dot(v, v);
    }
    partial[gi] = sum;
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
    float eps = asfloat(eps_bits);
    float scale = 1.0 / sqrt(partial[0] / float(D) + eps / float(D));
    float post = 1.0 / sqrt(float(D));
    for (uint j2 = gi * 4u; j2 < D; j2 += THREADS * 4u)
    {
        float4 v = asfloat(Conv.Load4(base + j2 * 4u));
        Conv.Store4(base + j2 * 4u, asuint(v * scale * post));
    }
}
