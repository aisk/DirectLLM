// Qwen4 hyper-connection mixer, fused back half for decode: lo = silu(D / hc) (hc_lo.hlsl), the up projection
// G = W_up . lo and the mix (hc_mix.hlsl) in one dispatch, like ds4's hc_mix (ds4_qwen4_cuda.cuh:1752):
//   M[t][d] = (1/hc) sum_s xn[t][s][d] * sigmoid(W_up[s * n_embd + d] . lo[t]),
// where xn = R'[t][s][d] * SCALE[t][s] * gamma[s][d] with the scales of hc_pre.hlsl.
// PENDING: R' = R + Y * 2 sigmoid(INJ[s] / hc), the deferred combine hc_pre.hlsl folded into its norm, stored back
// into R here (each element by one thread). Otherwise R' = R and R is only read.
// Each up row (one stream s, one position d) is a dot of lr values split over TPR threads; a group covers
// DPG = 256 / (TPR * HC) positions. Every global load a thread needs is issued before the first barrier.
// Defines: WQ8 (see hc_w32.hlsl), HC (streams), TPR (threads per up row: lr / 32, at most 8), PENDING.
// Constants: n_embd, lr (a multiple of 32, at most 1024), d_stride (floats per D row), inv_hc (float bits),
// inj_stride, inj_offset.
// Grid: (n_embd / DPG, n). 256 threads.
// Bindings: t0 = D fp32 [n][d_stride] (lo pre-activation in [0, lr)), t1 = W_up [hc * n_embd][lr],
// t2 = gamma fp32 [hc][n_embd], t3 = SCALE fp32 [n][hc], t4 = Y fp32 [n][n_embd] and t5 = INJ fp32 (PENDING; any
// buffer otherwise), u0 = M fp32 [n][n_embd], u1 = R fp32 [n][hc][n_embd].
#include "common.hlsl"
#include "hc_w32.hlsl"

#define THREADS 256
#ifndef PENDING
#define PENDING 0
#endif
#define ROWS (THREADS / TPR)
#define DPG (ROWS / HC)
#if ROWS % HC != 0
#error 256 / TPR must be a multiple of HC
#endif

cbuffer Constants : register(b0)
{
    uint n_embd;
    uint lr;
    uint d_stride;
    uint inv_hc_bits;
    uint inj_stride;
    uint inj_offset;
};

ByteAddressBuffer D : register(t0);
ByteAddressBuffer W : register(t1);
ByteAddressBuffer Gm : register(t2);
ByteAddressBuffer SCALE : register(t3);
ByteAddressBuffer Y : register(t4);
ByteAddressBuffer INJ : register(t5);
RWByteAddressBuffer M : register(u0);
RWByteAddressBuffer R : register(u1);

groupshared float4 lo[256];
groupshared float part[THREADS];
groupshared float mixed[ROWS];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t = gid.y;
    float inv_hc = asfloat(inv_hc_bits);
    uint row = gi / TPR;
    uint lane = gi % TPR;
    uint s = row % HC;
    uint d = gid.x * DPG + row / HC;
    uint wrow = s * n_embd + d;
    uint nb = lr / 32u;

    // Loads first: the first weight block, the residual element and its scale, gamma (and the pending combine).
    W32 w0 = load_w32(W, wrow, min(lane, nb - 1u), lr);
    uint a = ((t * HC + s) * n_embd + d) * 4u;
    // Every lane of a row loads the same values (no divergence; one of them uses them).
    float r = asfloat(R.Load(a));
    float sc = asfloat(SCALE.Load((t * HC + s) * 4u));
    float gm = asfloat(Gm.Load((s * n_embd + d) * 4u));
#if PENDING
    float pw = 2.0 / (1.0 + exp(-asfloat(INJ.Load((t * inj_stride + inj_offset + s) * 4u)) * inv_hc));
    r += asfloat(Y.Load((t * n_embd + d) * 4u)) * pw;
#endif
    for (uint j = gi; j < lr / 4u; j += THREADS)
    {
        float4 v = asfloat(D.Load4((t * d_stride + 4u * j) * 4u)) * inv_hc;
        lo[j] = v / (1.0 + exp(-v));
    }
    GroupMemoryBarrierWithGroupSync();

    float acc = 0;
    if (lane < nb)
    {
        float4 x[8];
        [unroll] for (uint k = 0; k < 8; k++) x[k] = lo[lane * 8u + k];
        acc = dot_w32(w0, x);
    }
    for (uint b = lane + TPR; b < nb; b += TPR)
    {
        float4 x[8];
        [unroll] for (uint k = 0; k < 8; k++) x[k] = lo[b * 8u + k];
        acc += dot_w32(load_w32(W, wrow, b, lr), x);
    }
    part[gi] = acc;
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0)
    {
        float g = 0;
        [unroll] for (uint l = 0; l < TPR; l++) g += part[gi + l];
#if PENDING
        R.Store(a, asuint(r));
#endif
        mixed[row] = r * sc * gm / (1.0 + exp(-g));
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi < DPG)
    {
        float v = 0;
        [unroll] for (uint s2 = 0; s2 < HC; s2++) v += mixed[gi * HC + s2];
        M.Store((t * n_embd + gid.x * DPG + gi) * 4u, asuint(v * inv_hc));
    }
}
