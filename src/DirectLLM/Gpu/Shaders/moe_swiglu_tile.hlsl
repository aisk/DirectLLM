// The SwiGLU of the rows (pairs) of expert tiles: for each tile {slot, start, count} of the table and r < count, with
// p = order[start + r]:
//   A[p][i] = silu(GU[p][i]) * GU[p][nff + i]
// moe_swiglu.hlsl computes every pair of the batch; a prefill layer runs in several passes, and this computes each
// pair once, in the pass of its expert.
// QK = 0 stores A as fp32 [pairs][nff]; QK = 32 or 256 stores it quantized for the int8 GEMMs (the bits
// quant_q8_1.hlsl would give): int8 values at p * nff, (d, d * sum) pairs per 32 from ds_off on.
// SPLIT=1: GU is [pairs][nff] gate rows followed by [pairs][nff] up rows. LORA=1: t1 = D, added to GU first.
// One thread per 32 values. Dispatch: x = groups per tile, y = tiles.
// Constants: nff (multiple of 32, of 256 with QK 256), pairs, order_off, tile0, bm (rows of the tallest tile), ds_off.
// Bindings: t0 = GU, t1 = D, t2 = T (tiles, then order), u0 = A.
#include "common.hlsl"

#ifndef SPLIT
#define SPLIT 0
#endif
#ifndef LORA
#define LORA 0
#endif
#ifndef QK
#define QK 0
#endif

cbuffer Constants : register(b0)
{
    uint nff;
    uint pairs;
    uint order_off;
    uint tile0;
    uint bm;
    uint ds_off;
};

ByteAddressBuffer GU : register(t0);
ByteAddressBuffer D : register(t1);
ByteAddressBuffer T : register(t2);
RWByteAddressBuffer A : register(u0);

#define QUANT_THREADS 64
#if QK != 0
#include "quant_q8_body.hlsl"
#endif

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint3 tile = T.Load3((tile0 + gid.y) * 12u);
    uint blocks = nff / 32u;
    uint i = gid.x * 64u + gi;
    uint r = i / blocks;
    uint b = i % blocks;
    bool live = r < tile.z;
    uint p = live ? T.Load(order_off + (tile.y + r) * 4u) : 0u;
#if SPLIT
    uint gsrc = (p * nff + b * 32u) * 4u;
    uint usrc = gsrc + pairs * nff * 4u;
#else
    uint gsrc = (p * 2u * nff + b * 32u) * 4u;
    uint usrc = gsrc + nff * 4u;
#endif
    float4 v[8];
    [unroll]
    for (uint j = 0; j < 8; j++)
    {
        v[j] = 0;
        if (live)
        {
            float4 g = asfloat(GU.Load4(gsrc + j * 16u));
            float4 u = asfloat(GU.Load4(usrc + j * 16u));
#if LORA
            g += asfloat(D.Load4(gsrc + j * 16u));
            u += asfloat(D.Load4(usrc + j * 16u));
#endif
            v[j] = g / (1.0 + exp(-g)) * u;
        }
    }
#if QK != 0
    uint q[8];
    float2 ds;
    quantize32(v, gi, q, ds);
    if (live)
    {
        uint dst = p * nff + b * 32u;
        A.Store4(dst, uint4(q[0], q[1], q[2], q[3]));
        A.Store4(dst + 16u, uint4(q[4], q[5], q[6], q[7]));
        A.Store2(ds_off + (p * blocks + b) * 8u, asuint(ds));
    }
#else
    if (live)
    {
        uint dst = (p * nff + b * 32u) * 4u;
        [unroll]
        for (uint k = 0; k < 8; k++)
        {
            A.Store4(dst + k * 16u, asuint(v[k]));
        }
    }
#endif
}
