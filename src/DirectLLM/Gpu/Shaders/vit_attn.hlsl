// Full (non-causal) multi-head attention of the vision encoder over its n patches, with the 2D RoPE applied on the
// way in. Q, K and V are the unrotated rows of the fused projection QKV [n][3 * width]: q at head * HD, k at
// width + head * HD, v at 2 * width + head * HD. ROPE [n][HD] holds (cos, sin) of pair i at 2i, 2i + 1, rotating the
// NEOX pair (i, i + HD/2), as CpuOps.RopeNeox.
//
// One group per (block of QB queries, head). Each thread owns one query: q (pre-scaled) and the output stay in
// registers while the group walks the keys in tiles of KT, rotated on the way into groupshared memory; every thread
// reads the same K / V element at a time (a broadcast), and keeps its own online softmax (max and sum per tile).
//
// Define HD (head dim, even, at most 128). Constants: n, width, scale (float bits). Grid: (ceil(n / QB), heads).
// Bindings: t0 = QKV fp32 [n][3 * width], t1 = ROPE fp32 [n][HD], u0 = O fp32 [n][width].
#include "common.hlsl"

#ifndef HD
#define HD 64
#endif
#if HD % 2 != 0 || HD > 128
#error HD must be even and at most 128
#endif
#define HALF (HD / 2)
#define QB 64
#define KT 16
#define NEG_BIG (-1e30)

cbuffer Constants : register(b0)
{
    uint n;
    uint width;
    uint scale_bits;
};

ByteAddressBuffer QKV : register(t0);
ByteAddressBuffer ROPE : register(t1);
RWByteAddressBuffer O : register(u0);

groupshared float ks[KT][HD];
groupshared float vs[KT][HD];

[numthreads(QB, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint head = gid.y;
    uint t = gid.x * QB + gi;
    bool active = t < n;
    uint row3 = 3u * width;
    float scale = asfloat(scale_bits);

    float q[HD];
    float o[HD];
    [unroll]
    for (uint i0 = 0; i0 < HALF; i0++)
    {
        float x0 = 0, x1 = 0;
        float2 cs = float2(1, 0);
        if (active)
        {
            uint qa = (t * row3 + head * HD) * 4u;
            cs = asfloat(ROPE.Load2((t * HD + 2u * i0) * 4u));
            x0 = asfloat(QKV.Load(qa + i0 * 4u));
            x1 = asfloat(QKV.Load(qa + (i0 + HALF) * 4u));
        }
        q[i0] = (x0 * cs.x - x1 * cs.y) * scale;
        q[i0 + HALF] = (x0 * cs.y + x1 * cs.x) * scale;
        o[i0] = 0;
        o[i0 + HALF] = 0;
    }
    float m = NEG_BIG;
    float l = 0;

    for (uint j0 = 0; j0 < n; j0 += KT)
    {
        GroupMemoryBarrierWithGroupSync(); // the previous tile is consumed
        for (uint e = gi; e < KT * HALF; e += QB)
        {
            uint kj = e / HALF;
            uint i = e % HALF;
            uint j = j0 + kj;
            float k0 = 0, k1 = 0, v0 = 0, v1 = 0;
            if (j < n)
            {
                uint ka = (j * row3 + width + head * HD) * 4u;
                float2 cs = asfloat(ROPE.Load2((j * HD + 2u * i) * 4u));
                float a = asfloat(QKV.Load(ka + i * 4u));
                float b = asfloat(QKV.Load(ka + (i + HALF) * 4u));
                k0 = a * cs.x - b * cs.y;
                k1 = a * cs.y + b * cs.x;
                uint va = ka + width * 4u;
                v0 = asfloat(QKV.Load(va + i * 4u));
                v1 = asfloat(QKV.Load(va + (i + HALF) * 4u));
            }
            ks[kj][i] = k0;
            ks[kj][i + HALF] = k1;
            vs[kj][i] = v0;
            vs[kj][i + HALF] = v1;
        }
        GroupMemoryBarrierWithGroupSync();

        uint count = min((uint)KT, n - j0);
        float s[KT];
        float tile_max = NEG_BIG;
        [unroll]
        for (uint kj = 0; kj < KT; kj++)
        {
            float d = 0;
            [unroll]
            for (uint i = 0; i < HD; i++)
            {
                d += q[i] * ks[kj][i];
            }
            s[kj] = kj < count ? d : NEG_BIG;
            tile_max = max(tile_max, s[kj]);
        }
        float new_m = max(m, tile_max);
        float factor = exp(m - new_m);
        l *= factor;
        [unroll]
        for (uint i2 = 0; i2 < HD; i2++)
        {
            o[i2] *= factor;
        }
        [unroll]
        for (uint kj2 = 0; kj2 < KT; kj2++)
        {
            float p = kj2 < count ? exp(s[kj2] - new_m) : 0.0;
            l += p;
            [unroll]
            for (uint i = 0; i < HD; i++)
            {
                o[i] += p * vs[kj2][i];
            }
        }
        m = new_m;
    }

    if (active)
    {
        float inv = 1.0 / l;
        uint oa = (t * width + head * HD) * 4u;
        [unroll]
        for (uint i = 0; i < HD; i++)
        {
            O.Store(oa + i * 4u, asuint(o[i] * inv));
        }
    }
}
