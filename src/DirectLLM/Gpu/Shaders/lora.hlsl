// LoRA term (llama.cpp's build_lora_mm / build_lora_mm_id): for row r of Y,
//   T[j] = sum_i A[j][i] * X[xrow][i]          (j < rank)
//   Y[r][y_off + o] (+)= scale * sum_j B[o][j] * T[j]
// for o in this group's chunk of CHUNK outputs. Each group recomputes T (rank x n_in multiply-adds, small next to
// its chunk's work), so the term is one dispatch.
// Grid: x = output chunk, y = row (a token; with EXPERT a (token, expert) pair).
// EXPERT=1: expert e = Ids[r] picks A_e (at e * rank * n_in) and B_e (at e * n_out * rank) of the stacks, the input
// row is r / x_div, and with skip != 0 a pair whose Table[r] is 0xFFFFFFFF (computed on the CPU) is left alone.
// Constants: n_in, n_out, rank (<= MAXR), ldx, ldy (row strides in floats), y_off, scale (float bits), x_div, skip,
// acc (0: Y = term, 1: Y += term).
// Reductions of T over the group (WAVE): 0 = through groupshared memory alone, BATCH ranks per pass (256 partials
// -> 16 -> 1), which assumes nothing about waves (any lane count, any mapping of lanes to SV_GroupIndex: WARP has 4
// lanes, Intel may compile 8); 32 or 64 = WaveActiveSum with the wave size pinned by [WaveSize(WAVE)] (cs_6_6), then
// one slot per wave, which assumes a wave is a run of WAVE consecutive SV_GroupIndex values (not guaranteed by HLSL;
// the GPU tests check each variant the device runs).
// Bindings: t0 = X fp32, t1 = A fp32, t2 = B fp32, t3 = Ids uint (EXPERT), t4 = Table uint (EXPERT); u0 = Y fp32.
#include "common.hlsl"

#ifndef EXPERT
#define EXPERT 0
#endif
#ifndef WAVE
#define WAVE 0
#endif
#if WAVE != 0 && WAVE != 32 && WAVE != 64
#error WAVE must be 0, 32 or 64
#endif

#define THREADS 256
#define MAXR 256
#define CHUNK 2048
#if WAVE > 0
#define MAXWAVES (THREADS / WAVE)
#else
#define BATCH 16
#define SLOTS (THREADS / BATCH)
#endif

cbuffer Constants : register(b0)
{
    uint n_in;
    uint n_out;
    uint rank;
    uint ldx;
    uint ldy;
    uint y_off;
    uint scale_bits;
    uint x_div;
    uint skip;
    uint acc;
};

ByteAddressBuffer X : register(t0);
ByteAddressBuffer A : register(t1);
ByteAddressBuffer B : register(t2);
ByteAddressBuffer Ids : register(t3);
ByteAddressBuffer Table : register(t4);
RWByteAddressBuffer Y : register(u0);

#if WAVE > 0
groupshared float part[MAXR * MAXWAVES];
#else
groupshared float stage[BATCH][THREADS];
groupshared float part[BATCH][SLOTS];
#endif
groupshared float tvec[MAXR];

#if WAVE > 0
[WaveSize(WAVE)]
#endif
[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint row = gid.y;
    uint e = 0;
    uint xrow = row;
    bool active = true;
#if EXPERT
    active = skip == 0 || Table.Load(row * 4u) != 0xFFFFFFFFu;
    e = active ? Ids.Load(row * 4u) : 0u;
    xrow = row / x_div;
#endif
    uint a0 = e * rank * n_in;
    uint b0 = e * n_out * rank;
    uint x0 = xrow * ldx;
#if WAVE == 0
    for (uint j0 = 0; j0 < rank; j0 += BATCH)
    {
        for (uint jj = 0; jj < BATCH; jj++)
        {
            uint j = j0 + jj;
            float s = 0;
            if (active && j < rank)
            {
                uint aj = a0 + j * n_in;
                for (uint i = gi; i < n_in; i += THREADS)
                {
                    s += asfloat(A.Load((aj + i) * 4u)) * asfloat(X.Load((x0 + i) * 4u));
                }
            }
            stage[jj][gi] = s;
        }
        GroupMemoryBarrierWithGroupSync();
        // THREADS = BATCH * SLOTS: thread (rank jb, slot q) adds THREADS / SLOTS partials of its rank.
        uint jb = gi / SLOTS;
        uint q = gi % SLOTS;
        float v = 0;
        [unroll] for (uint k0 = 0; k0 < THREADS / SLOTS; k0++) v += stage[jb][q + SLOTS * k0];
        part[jb][q] = v;
        GroupMemoryBarrierWithGroupSync();
        // part is written again only after the next pass's first barrier, which these threads reach after reading it.
        if (gi < BATCH && j0 + gi < rank)
        {
            float t0 = 0;
            [unroll] for (uint q1 = 0; q1 < SLOTS; q1++) t0 += part[gi][q1];
            tvec[j0 + gi] = t0;
        }
    }
#else
    uint wave = gi / WAVE;
    for (uint j = 0; j < rank; j++)
    {
        float s = 0;
        if (active)
        {
            uint aj = a0 + j * n_in;
            for (uint i = gi; i < n_in; i += THREADS)
            {
                s += asfloat(A.Load((aj + i) * 4u)) * asfloat(X.Load((x0 + i) * 4u));
            }
        }
        s = WaveActiveSum(s);
        if (WaveIsFirstLane())
        {
            part[j * MAXWAVES + wave] = s;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint k = gi; k < rank; k += THREADS)
    {
        float t = 0;
        for (uint w = 0; w < MAXWAVES; w++)
        {
            t += part[k * MAXWAVES + w];
        }
        tvec[k] = t;
    }
#endif
    GroupMemoryBarrierWithGroupSync();
    if (!active)
    {
        return;
    }
    float scale = asfloat(scale_bits);
    uint o1 = min(n_out, (gid.x + 1u) * CHUNK);
    for (uint o = gid.x * CHUNK + gi; o < o1; o += THREADS)
    {
        uint bo = b0 + o * rank;
        float sum = 0;
        for (uint j2 = 0; j2 < rank; j2++)
        {
            sum += asfloat(B.Load((bo + j2) * 4u)) * tvec[j2];
        }
        uint dst = (row * ldy + y_off + o) * 4u;
        float v = scale * sum;
        if (acc != 0)
        {
            v = asfloat(Y.Load(dst)) + v;
        }
        Y.Store(dst, asuint(v));
    }
}
