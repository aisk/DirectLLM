// Gated DeltaNet causal depthwise conv1d + SiLU over a batch (ggml_ssm_conv + ggml_silu), with the rolling history
// of the previous KERNEL - 1 inputs in the session's state (Cpu/DeltaNet.cs ConvSilu + ConvShift).
// One thread per channel walks the batch in order: y[t][c] = silu(sum_i w[c][i] * in(t - KERNEL + 1 + i)[c]), where
// in(s) is X row s for s >= 0, else history row KERNEL - 1 + s; afterwards the history holds the last KERNEL - 1
// inputs. Summed in tap order like the CPU path.
// Defines: KERNEL (taps, 2..8).
// Constants: n (tokens), channels, x_stride (floats between X rows), groups_x.
// Grid: (ceil(channels / 64) spread over groups_x columns).
// Bindings: t0 = X fp32 [n][x_stride] (channel c at c), t1 = taps fp32 [channels][KERNEL] (GGUF ssm_conv1d),
//           u0 = history fp32 [KERNEL - 1][channels] (oldest first), u1 = Y fp32 [n][channels].
#include "common.hlsl"

#ifndef KERNEL
#define KERNEL 4
#endif
#if KERNEL < 2 || KERNEL > 8
#error KERNEL must be 2..8
#endif
#define HIST (KERNEL - 1)

cbuffer Constants : register(b0)
{
    uint n;
    uint channels;
    uint x_stride;
    uint groups_x;
};

ByteAddressBuffer X : register(t0);
ByteAddressBuffer Taps : register(t1);
RWByteAddressBuffer Hist : register(u0);
RWByteAddressBuffer Y : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint c = (gid.y * groups_x + gid.x) * 64u + gi;
    if (c >= channels)
    {
        return;
    }
    float w[KERNEL];
    [unroll]
    for (uint i = 0; i < KERNEL; i++)
    {
        w[i] = asfloat(Taps.Load((c * KERNEL + i) * 4u));
    }
    float h[HIST];
    [unroll]
    for (uint r = 0; r < HIST; r++)
    {
        h[r] = asfloat(Hist.Load((r * channels + c) * 4u));
    }
    for (uint t = 0; t < n; t++)
    {
        float x = asfloat(X.Load((t * x_stride + c) * 4u));
        float sum = 0;
        [unroll]
        for (uint i2 = 0; i2 < HIST; i2++)
        {
            sum += h[i2] * w[i2];
        }
        sum += x * w[HIST];
        Y.Store((t * channels + c) * 4u, asuint(sum / (1.0 + exp(-sum))));
        [unroll]
        for (uint r2 = 0; r2 + 1 < HIST; r2++)
        {
            h[r2] = h[r2 + 1];
        }
        h[HIST - 1] = x;
    }
    [unroll]
    for (uint r3 = 0; r3 < HIST; r3++)
    {
        Hist.Store((r3 * channels + c) * 4u, asuint(h[r3]));
    }
}
