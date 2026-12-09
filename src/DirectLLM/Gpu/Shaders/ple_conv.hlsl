// Qwen4 n-gram embedding (PLE) conv and residual add, a thread per channel over the whole batch (llama.cpp
// build_ple; ds4 ds4_qwen4_cuda.cuh:1928 ngram_conv): the causal depthwise conv over the normalized gated rows,
// dilated by the n-gram size, then
//   R[t][c] += GATED[t][c] + silu(sum_k W[c][k] * X[c][t - (K - 1 - k) * DIL]).
// The history keeps the last HIST = (K - 1) * DIL inputs per channel, oldest first, and moves on in place.
// Defines: K (taps, 2..8), DIL (dilation), ROUND: round the inputs to fp16 (llama.cpp's mul_mat with an F16 kernel).
// Constants: channels, n, groups_x. Grid: 2-D, ceil(channels / 64) groups.
// Bindings: t0 = NORMED fp32 [n][channels], t1 = GATED fp32 [n][channels], t2 = W fp32 [channels][K],
//           u0 = R fp32 [n][channels], u1 = HISTORY fp32 [HIST][channels].
#include "common.hlsl"

#ifndef K
#define K 4
#endif
#ifndef DIL
#define DIL 3
#endif
#define HIST ((K - 1) * DIL)

cbuffer Constants : register(b0)
{
    uint channels;
    uint n;
    uint groups_x;
};

ByteAddressBuffer NORMED : register(t0);
ByteAddressBuffer GATED : register(t1);
ByteAddressBuffer W : register(t2);
RWByteAddressBuffer R : register(u0);
RWByteAddressBuffer HISTORY : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint c = (gid.y * groups_x + gid.x) * 64u + gi;
    if (c >= channels)
    {
        return;
    }
    float hist[HIST];
    [unroll]
    for (uint i = 0; i < HIST; i++)
    {
        hist[i] = asfloat(HISTORY.Load((i * channels + c) * 4u));
    }
    float w[K];
    [unroll]
    for (uint k = 0; k < K; k++)
    {
        w[k] = asfloat(W.Load((c * K + k) * 4u));
    }
    for (uint t = 0; t < n; t++)
    {
        uint a = (t * channels + c) * 4u;
        float cur = asfloat(NORMED.Load(a));
#if defined(ROUND) && ROUND
        float x = round_f16(cur);
#else
        float x = cur;
#endif
        float v = w[K - 1] * x;
        [unroll]
        for (uint k2 = 0; k2 + 1 < K; k2++)
        {
#if defined(ROUND) && ROUND
            v += w[k2] * round_f16(hist[k2 * DIL]);
#else
            v += w[k2] * hist[k2 * DIL];
#endif
        }
        [unroll]
        for (uint i2 = 0; i2 + 1 < HIST; i2++)
        {
            hist[i2] = hist[i2 + 1];
        }
        hist[HIST - 1] = cur;
        float y = v / (1.0 + exp(-v));
        R.Store(a, asuint(asfloat(R.Load(a)) + asfloat(GATED.Load(a)) + y));
    }
    [unroll]
    for (uint i3 = 0; i3 < HIST; i3++)
    {
        HISTORY.Store((i3 * channels + c) * 4u, asuint(hist[i3]));
    }
}
