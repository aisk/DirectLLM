// Qwen4 hyper-connection mixer, fused front half for decode: the per-stream RMSNorm of the residual and the merged
// down + inject projection in one dispatch (rmsnorm.hlsl GROUPS + the down_inject matvec), like ds4's hc_norm
// (ds4_qwen4_cuda.cuh:1691), which folds the inject dot products into its norm.
//   xn[t][s] = R'[t][s] * scale[t][s] * gamma[s],  scale = 1 / sqrt(mean(R'[t][s]^2) + eps),  D[t][row] = W[row] . xn[t]
// The scale is constant per stream, so a group computes the per-stream dots P[row][s] = W[row][s] . (gamma[s] R'[s])
// and the sums of squares in one pass over its token's residual (from L2) and its RPG weight rows, with no dependency
// between them, then D[row] = sum_s scale[s] P[row][s]. The groups of row block 0 also store the scales for
// hc_mixf.hlsl, which forms xn again from them.
// PENDING: R' = R + Y * 2 sigmoid(INJ[s] / hc), the previous block's hyper-connection combine, deferred so it runs
// fused here (ds4 hc_combine_norm); hc_mixf.hlsl stores R' back. Otherwise R' = R.
// Reductions: WaveActiveSum, then one slot per wave in groupshared memory (waves are runs of consecutive
// SV_GroupIndex, any lane count from 16).
// Defines: WQ8 (see hc_w32.hlsl), HC (streams, at most 8), BPT (32-wide blocks of the residual row per thread:
// ceil(hc * n_embd / 8192)), RPG (rows per group), PENDING.
// Constants: n_embd (a multiple of 32), rows, eps (float bits), inv_hc (float bits), inj_stride, inj_offset.
// Grid: (ceil(rows / RPG), n). 256 threads.
// Bindings: t0 = R fp32 [n][hc][n_embd], t1 = gamma fp32 [hc][n_embd], t2 = W [rows][hc * n_embd],
// t3 = Y fp32 [n][n_embd] and t4 = INJ fp32 (PENDING; any buffer otherwise), u0 = D fp32 [n][rows],
// u1 = SCALE fp32 [n][hc].
#include "common.hlsl"
#include "hc_w32.hlsl"

#define THREADS 256
#ifndef RPG
#define RPG 8
#endif
#ifndef PENDING
#define PENDING 0
#endif
#define SUMS (HC + RPG * HC)

cbuffer Constants : register(b0)
{
    uint n_embd;
    uint rows;
    uint eps_bits;
    uint inv_hc_bits;
    uint inj_stride;
    uint inj_offset;
};

ByteAddressBuffer R : register(t0);
ByteAddressBuffer Gm : register(t1);
ByteAddressBuffer W : register(t2);
ByteAddressBuffer Y : register(t3);
ByteAddressBuffer INJ : register(t4);
RWByteAddressBuffer D : register(u0);
RWByteAddressBuffer SCALE : register(u1);

// One slot per wave: lane counts down to 16.
groupshared float red[SUMS][THREADS / 16];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t = gid.y;
    uint width = HC * n_embd;
    uint nb = width / 32u;
    uint row0 = gid.x * RPG;
    float inv_hc = asfloat(inv_hc_bits);

    // sums[s]: the stream's sum of squares; sums[HC + r * HC + s]: row r's dot with stream s.
    float sums[SUMS];
    [unroll] for (uint i0 = 0; i0 < SUMS; i0++) sums[i0] = 0;
    [unroll]
    for (uint k = 0; k < BPT; k++)
    {
        uint b = gi + k * THREADS;
        if (b < nb)
        {
            uint col = b * 32u;
            uint s = col / n_embd;
            W32 wr[RPG];
            [unroll] for (uint r0 = 0; r0 < RPG; r0++) wr[r0] = load_w32(W, min(row0 + r0, rows - 1u), b, width);
#if PENDING
            float w = 2.0 / (1.0 + exp(-asfloat(INJ.Load((t * inj_stride + inj_offset + s) * 4u)) * inv_hc));
            uint e = col % n_embd;
#endif
            float4 x[8];
            float ss = 0;
            [unroll]
            for (uint j = 0; j < 8; j++)
            {
                float4 v = asfloat(R.Load4((t * width + col + 4u * j) * 4u));
#if PENDING
                v += asfloat(Y.Load4((t * n_embd + e + 4u * j) * 4u)) * w;
#endif
                ss += dot(v, v);
                x[j] = v * asfloat(Gm.Load4((col + 4u * j) * 4u));
            }
            float dots[RPG];
            [unroll] for (uint r = 0; r < RPG; r++) dots[r] = row0 + r < rows ? dot_w32(wr[r], x) : 0;
            [unroll]
            for (uint s1 = 0; s1 < HC; s1++)
            {
                bool on = s1 == s;
                sums[s1] += on ? ss : 0;
                [unroll] for (uint r1 = 0; r1 < RPG; r1++) sums[HC + r1 * HC + s1] += on ? dots[r1] : 0;
            }
        }
    }

    uint lanes = WaveGetLaneCount();
    uint wave = gi / lanes;
    [unroll]
    for (uint i1 = 0; i1 < SUMS; i1++)
    {
        float v = WaveActiveSum(sums[i1]);
        if (WaveIsFirstLane())
        {
            red[i1][wave] = v;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    uint waves = THREADS / lanes;
    if (gi < RPG || (gid.x == 0 && gi < RPG + HC))
    {
        float scale[HC];
        [unroll]
        for (uint s2 = 0; s2 < HC; s2++)
        {
            float ss = 0;
            for (uint w2 = 0; w2 < waves; w2++) ss += red[s2][w2];
            scale[s2] = 1.0 / sqrt(ss / float(n_embd) + asfloat(eps_bits));
        }
        if (gi < RPG)
        {
            if (row0 + gi < rows)
            {
                float acc = 0;
                [unroll]
                for (uint s3 = 0; s3 < HC; s3++)
                {
                    float q = 0;
                    for (uint w3 = 0; w3 < waves; w3++) q += red[HC + gi * HC + s3][w3];
                    acc += scale[s3] * q;
                }
                D.Store((t * rows + row0 + gi) * 4u, asuint(acc));
            }
        }
        else
        {
            uint s4 = gi - RPG;
            float sc = 0;
            [unroll] for (uint s5 = 0; s5 < HC; s5++) sc = s5 == s4 ? scale[s5] : sc;
            SCALE.Store((t * HC + s4) * 4u, asuint(sc));
        }
    }
}
