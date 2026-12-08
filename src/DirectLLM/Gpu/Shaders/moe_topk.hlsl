// MoE routing for one token per thread group (like MoeRouting.Route on the
// CPU): softmax over n_exp router logits, top-k (descending probability,
// lowest expert id first on ties), weights renormalized over the selection
// (sum clamped to 2^-14).
// A NaN or infinite logit sets Status[status_word] to 1 (the host fails the
// forward) and still yields k distinct ids in range (non-finite
// probabilities rank below every finite one, ties go to the lowest id).
// Constants: n_exp (<= 256), k (<= 32), status_word.
// Bindings: t0 = logits fp32 [n][n_exp], u0 = ids uint [n][k], u1 = weights fp32 [n][k],
// u2 = status uint words.
#include "common.hlsl"

#define THREADS 256

cbuffer Constants : register(b0)
{
    uint n_exp;
    uint k;
    uint status_word;
};

ByteAddressBuffer L : register(t0);
RWByteAddressBuffer Ids : register(u0);
RWByteAddressBuffer Wts : register(u1);
RWByteAddressBuffer Status : register(u2);

groupshared float s_val[THREADS];
groupshared uint s_idx[THREADS];
groupshared float s_sel[32];
groupshared uint s_bad;

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t = gid.x;
    bool valid = gi < n_exp;
    float x = valid ? asfloat(L.Load((t * n_exp + gi) * 4u)) : -1e38;
    if (gi == 0) s_bad = 0;
    GroupMemoryBarrierWithGroupSync();
    if (valid && !isfinite(x)) InterlockedOr(s_bad, 1u);

    // max
    s_val[gi] = x;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s = THREADS / 2; s > 0; s >>= 1)
    {
        if (gi < s) s_val[gi] = max(s_val[gi], s_val[gi + s]);
        GroupMemoryBarrierWithGroupSync();
    }
    float mx = s_val[0];
    GroupMemoryBarrierWithGroupSync();

    float e = valid ? exp(x - mx) : 0;
    s_val[gi] = e;
    GroupMemoryBarrierWithGroupSync();
    [unroll] for (uint s2 = THREADS / 2; s2 > 0; s2 >>= 1)
    {
        if (gi < s2) s_val[gi] += s_val[gi + s2];
        GroupMemoryBarrierWithGroupSync();
    }
    float prob = e * (1.0 / s_val[0]);
    GroupMemoryBarrierWithGroupSync();

    float mine = valid && isfinite(prob) ? prob : -1.0;
    for (uint j = 0; j < k; j++)
    {
        s_val[gi] = mine;
        s_idx[gi] = gi;
        GroupMemoryBarrierWithGroupSync();
        [unroll] for (uint s3 = THREADS / 2; s3 > 0; s3 >>= 1)
        {
            if (gi < s3)
            {
                float ov = s_val[gi + s3];
                uint oi = s_idx[gi + s3];
                if (ov > s_val[gi] || (ov == s_val[gi] && oi < s_idx[gi]))
                {
                    s_val[gi] = ov;
                    s_idx[gi] = oi;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
        uint best = s_idx[0];
        if (gi == 0)
        {
            s_sel[j] = s_val[0];
            Ids.Store((t * k + j) * 4u, best);
        }
        if (gi == best)
        {
            mine = -2.0; // taken
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (gi == 0 && s_bad != 0)
    {
        uint ignored;
        Status.InterlockedOr(status_word * 4u, 1u, ignored);
    }
    if (gi == 0)
    {
        float sum = 0;
        for (uint j2 = 0; j2 < k; j2++) sum += s_sel[j2];
        sum = max(sum, 6.103515625e-5);
        for (uint j3 = 0; j3 < k; j3++) Wts.Store((t * k + j3) * 4u, asuint(s_sel[j3] / sum));
    }
}
