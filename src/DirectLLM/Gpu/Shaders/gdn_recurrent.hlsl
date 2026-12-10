// The gated delta rule of a Gated DeltaNet layer (ggml_gated_delta_net), token by token over a batch, the state
// held in registers for the whole batch. Per value head h (key head h % hk) and token t, with the state S [D x D]
// (key index i, value index j) stored transposed (row j = S[:, j], as Cpu/DeltaNet.cs):
//   S *= exp(g_t);  delta_j = (v_t[j] - S[:, j] . k_t) * beta_t;  S[:, j] += k_t delta_j;  o_t[j] = S[:, j] . q_t / sqrt(D)
// One group per (value head, COLS columns j); LANES threads per column each own D / LANES consecutive rows i of
// it. The dots with k_t and q_t are reduced across the LANES threads through groupshared memory (two barriers per
// token; double-buffered, so a fast thread cannot overwrite a partial a slow one still reads).
// q and k are L2-normalized (gdn_prep.hlsl); g is the log-decay, beta after the sigmoid.
// Defines: D (head dim, a multiple of 4 * LANES), LANES (threads per column: 1, 2, 4, 8 or 16).
// Constants: n, hk, hv, channels (floats between conv rows), key_dim (hk * D), value_dim (hv * D), scale bits,
// beta_offset (floats from GB to the first token's beta: n * hv for a whole batch, more for a part of one).
// Grid: (hv, D / COLS).
// Bindings: t0 = conv output fp32 [n][channels] (q | k | v), t1 = GB fp32 [n][hv] g, beta at beta_offset [n][hv],
//           u0 = state fp32 [hv][D][D], u1 = O fp32 [n][value_dim].
#include "common.hlsl"

#ifndef D
#define D 128
#endif
#ifndef LANES
#define LANES 4
#endif
#define THREADS 128
#define COLS (THREADS / LANES)
#define R (D / LANES)
#define R4 (R / 4)
#if D % (4 * LANES) != 0 || D % COLS != 0
#error D must be a multiple of 4 * LANES and of THREADS / LANES
#endif

cbuffer Constants : register(b0)
{
    uint n;
    uint hk;
    uint hv;
    uint channels;
    uint key_dim;
    uint value_dim;
    uint scale_bits;
    uint beta_offset;
};

ByteAddressBuffer Conv : register(t0);
ByteAddressBuffer GB : register(t1);
RWByteAddressBuffer State : register(u0);
RWByteAddressBuffer O : register(u1);

groupshared float red_k[THREADS];
groupshared float red_q[THREADS];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint h = gid.x;
    uint kh = h % hk;
    uint cl = gi / LANES;
    uint lane = gi % LANES;
    uint j = gid.y * COLS + cl;
    uint i0 = lane * R;
    float scale = asfloat(scale_bits);

    uint sbase = ((h * D + j) * D + i0) * 4u;
    float4 s[R4];
    [unroll]
    for (uint r = 0; r < R4; r++)
    {
        s[r] = asfloat(State.Load4(sbase + r * 16u));
    }

    for (uint t = 0; t < n; t++)
    {
        uint row = t * channels;
        float g = asfloat(GB.Load((t * hv + h) * 4u));
        float beta = asfloat(GB.Load((beta_offset + t * hv + h) * 4u));
        float decay = exp(g);
        uint kaddr = (row + key_dim + kh * D + i0) * 4u;
        float4 k[R4];
        float pk = 0;
        [unroll]
        for (uint r1 = 0; r1 < R4; r1++)
        {
            k[r1] = asfloat(Conv.Load4(kaddr + r1 * 16u));
            s[r1] *= decay;
            pk += dot(s[r1], k[r1]);
        }
        red_k[gi] = pk;
        float v = asfloat(Conv.Load((row + 2u * key_dim + h * D + j) * 4u));
        GroupMemoryBarrierWithGroupSync();
        float sk = 0;
        [unroll]
        for (uint l = 0; l < LANES; l++)
        {
            sk += red_k[cl * LANES + l];
        }
        float delta = (v - sk) * beta;
        uint qaddr = (row + kh * D + i0) * 4u;
        float pq = 0;
        [unroll]
        for (uint r2 = 0; r2 < R4; r2++)
        {
            s[r2] += k[r2] * delta;
            pq += dot(s[r2], asfloat(Conv.Load4(qaddr + r2 * 16u)));
        }
        red_q[gi] = pq;
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0)
        {
            float o = 0;
            [unroll]
            for (uint l2 = 0; l2 < LANES; l2++)
            {
                o += red_q[cl * LANES + l2];
            }
            O.Store((t * value_dim + h * D + j) * 4u, asuint(o * scale));
        }
    }

    [unroll]
    for (uint r3 = 0; r3 < R4; r3++)
    {
        State.Store4(sbase + r3 * 16u, asuint(s[r3]));
    }
}
