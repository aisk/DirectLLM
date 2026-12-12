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
// Bindings: t0 = X fp32, t1 = A fp32, t2 = B fp32, t3 = Ids uint (EXPERT), t4 = Table uint (EXPERT); u0 = Y fp32.
#include "common.hlsl"

#ifndef EXPERT
#define EXPERT 0
#endif

#define THREADS 256
#define MAXR 256
#define MAXWAVES (THREADS / 16)
#define CHUNK 2048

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

groupshared float part[MAXR * MAXWAVES];
groupshared float tvec[MAXR];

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
    uint lanes = WaveGetLaneCount();
    uint wave = gi / lanes;
    uint waves = THREADS / lanes;
    uint x0 = xrow * ldx;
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
        for (uint w = 0; w < waves; w++)
        {
            t += part[k * MAXWAVES + w];
        }
        tvec[k] = t;
    }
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
