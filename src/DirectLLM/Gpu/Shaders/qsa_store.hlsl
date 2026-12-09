// Qwen4 QSA indexer: stores the raw indexer keys of a batch, rounded to fp16 like llama.cpp's f16 indexer cache:
// RAW[pos0 + t][d] = f16(K[t][d]). One group per token, a thread per pair of dims.
// Define D (indexer head dim, even, at most 512). Constants: pos0. Grid: (n).
// Bindings: t0 = K fp32 [n][D], u0 = RAW fp16 [capacity][D].
#include "common.hlsl"

#ifndef D
#define D 128
#endif

cbuffer Constants : register(b0)
{
    uint pos0;
};

ByteAddressBuffer K : register(t0);
RWByteAddressBuffer RAW : register(u0);

[numthreads(D / 2, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t = gid.x;
    float2 k = asfloat(K.Load2((t * D + 2u * gi) * 4u));
    RAW.Store(((pos0 + t) * D + 2u * gi) * 2u, pack_half2(k.x, k.y));
}
