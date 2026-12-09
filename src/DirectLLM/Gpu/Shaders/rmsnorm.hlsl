// RMSNorm of rows: Y[r] = X[row0 + r] / sqrt(mean(X^2) + eps) * w.
// One group of 256 threads per row; dim must be a multiple of 4.
// Define GROUPS (> 1): grouped norm of Qwen4's hyper-connection streams, row i uses w[(i % GROUPS) * dim ..]
// (w is [GROUPS][dim]).
// Constants: dim, eps (float bits), row0. Grid: (rows, 1, 1).
// Bindings: t0 = X fp32 [*][dim], t1 = w fp32 [dim] (or [GROUPS][dim]), u0 = Y fp32 [rows][dim].
#include "common.hlsl"

#define THREADS 256

cbuffer Constants : register(b0)
{
    uint dim;
    uint eps_bits;
    uint row0;
};

ByteAddressBuffer X : register(t0);
ByteAddressBuffer Wn : register(t1);
RWByteAddressBuffer Y : register(u0);

groupshared float partial[THREADS];

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint in_base = (row0 + gid.x) * dim * 4u;
    uint out_base = gid.x * dim * 4u;
#if defined(GROUPS) && GROUPS > 1
    uint w_base = ((row0 + gid.x) % GROUPS) * dim * 4u;
#else
    uint w_base = 0;
#endif
    float sum = 0;
    for (uint i = gi * 4u; i < dim; i += THREADS * 4u)
    {
        float4 v = asfloat(X.Load4(in_base + i * 4u));
        sum += dot(v, v);
    }
    partial[gi] = sum;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = THREADS / 2; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            partial[gi] += partial[gi + s];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    float scale = 1.0 / sqrt(partial[0] / float(dim) + asfloat(eps_bits));
    for (uint j = gi * 4u; j < dim; j += THREADS * 4u)
    {
        float4 v = asfloat(X.Load4(in_base + j * 4u));
        float4 w = asfloat(Wn.Load4(w_base + j * 4u));
        Y.Store4(out_base + j * 4u, asuint(v * scale * w));
    }
}
