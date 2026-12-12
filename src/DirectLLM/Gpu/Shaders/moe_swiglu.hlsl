// A[p][i] = silu(GU[p][i]) * GU[p][nff + i]: the fused [gate | up] expert
// output of each pair, element-wise. 256 threads x 4 elements per group,
// 2-D grid (groups_x per row). Constants: nff (multiple of 4), count
// (pairs * nff), groups_x. Bindings: t0 = GU fp32 [pairs][2 nff], u0 = A fp32 [pairs][nff].
// SPLIT=1: GU is [pairs][nff] gate rows followed by [pairs][nff] up rows (gate and up of different weight types
// run as two kernels).
// LORA=1: t1 = D, the LoRA adapters' gate and up terms in GU's layout, added to gate and up first (so a pass that
// runs this again over pairs of earlier passes adds them once).
#include "common.hlsl"

#ifndef SPLIT
#define SPLIT 0
#endif
#ifndef LORA
#define LORA 0
#endif

cbuffer Constants : register(b0)
{
    uint nff;
    uint count;
    uint groups_x;
};

ByteAddressBuffer GU : register(t0);
ByteAddressBuffer D : register(t1);
RWByteAddressBuffer A : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint i = ((gid.y * groups_x + gid.x) * 256u + gi) * 4u;
    if (i >= count)
    {
        return;
    }
#if SPLIT
    uint gsrc = i * 4u;
    uint usrc = (count + i) * 4u;
#else
    uint p = i / nff;
    uint c = i % nff;
    uint gsrc = (p * 2u * nff + c) * 4u;
    uint usrc = gsrc + nff * 4u;
#endif
    float4 g = asfloat(GU.Load4(gsrc));
    float4 u = asfloat(GU.Load4(usrc));
#if LORA
    g += asfloat(D.Load4(gsrc));
    u += asfloat(D.Load4(usrc));
#endif
    A.Store4(i * 4u, asuint(g / (1.0 + exp(-g)) * u));
}
