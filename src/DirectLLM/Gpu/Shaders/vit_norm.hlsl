// LayerNorm of rows (ggml_norm, then weight and bias): Y[r] = (X[r] - mean) / sqrt(var + eps) * w + b, the mean and
// the variance computed in two passes over the row. One group of 256 threads per row; dim must be a multiple of 4.
// Constants: dim, eps (float bits). Grid: (rows, 1, 1).
// Bindings: t0 = X fp32 [rows][dim], t1 = w fp32 [dim], t2 = b fp32 [dim], u0 = Y fp32 [rows][dim].
#include "common.hlsl"

#define THREADS 256

cbuffer Constants : register(b0)
{
    uint dim;
    uint eps_bits;
};

ByteAddressBuffer X : register(t0);
ByteAddressBuffer Wn : register(t1);
ByteAddressBuffer Bn : register(t2);
RWByteAddressBuffer Y : register(u0);

groupshared float partial[THREADS];

float reduce_sum(uint gi, float v)
{
    partial[gi] = v;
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
    float r = partial[0];
    GroupMemoryBarrierWithGroupSync();
    return r;
}

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint base = gid.x * dim * 4u;
    float sum = 0;
    for (uint i = gi * 4u; i < dim; i += THREADS * 4u)
    {
        float4 v = asfloat(X.Load4(base + i * 4u));
        sum += v.x + v.y + v.z + v.w;
    }
    float mean = reduce_sum(gi, sum) / float(dim);
    float sq = 0;
    for (uint j = gi * 4u; j < dim; j += THREADS * 4u)
    {
        float4 v = asfloat(X.Load4(base + j * 4u)) - mean;
        sq += dot(v, v);
    }
    float scale = 1.0 / sqrt(reduce_sum(gi, sq) / float(dim) + asfloat(eps_bits));
    for (uint k = gi * 4u; k < dim; k += THREADS * 4u)
    {
        float4 v = asfloat(X.Load4(base + k * 4u));
        float4 w = asfloat(Wn.Load4(k * 4u));
        float4 b = asfloat(Bn.Load4(k * 4u));
        Y.Store4(base + k * 4u, asuint((v - mean) * scale * w + b));
    }
}
