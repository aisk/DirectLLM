// Stores fp16 K or V rows as q8 cache rows (KvFormat.Q8Head; the CPU's is KvRows.PackScalar), one group per (KV head,
// token): the head is rotated (hadamard.hlsl), scale = fp16(max |x| / 127), q = round(x / scale), half to even, in
// [-127, 127]; a scale of 0 stores zeros. A stored head is the scale (fp16, then 2 zero bytes) and HD int8.
// Defines: see hadamard.hlsl. Constants: n_kv, pos0, norm (float bits of 1 / sqrt(ROT)). Grid: (n_kv, n).
// Bindings: t0 = rows fp16 [n][n_kv][HD], u0 = cache [slots][n_kv][HD + 4 bytes]; row t goes to slot pos0 + t.
#include "common.hlsl"
#include "hadamard.hlsl"

cbuffer Constants : register(b0)
{
    uint n_kv;
    uint pos0;
    uint norm_bits;
};

ByteAddressBuffer R : register(t0);
RWByteAddressBuffer C : register(u0);

groupshared float peak[64];

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint src = (gid.y * n_kv + gid.x) * HD * 2u;
    uint dst = ((pos0 + gid.y) * n_kv + gid.x) * (HD + 4u);
    for (uint i = gi; i < HD / 2; i += 64)
    {
        uint w = R.Load(src + i * 4u);
        x[2 * i] = half_lo(w);
        x[2 * i + 1] = half_hi(w);
    }
    hadamard(gi, asfloat(norm_bits));
    GroupMemoryBarrierWithGroupSync();

    float m = 0;
    for (uint j = gi; j < HD; j += 64)
    {
        m = max(m, abs(x[j]));
    }
    peak[gi] = m;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint s = 32; s > 0; s >>= 1)
    {
        if (gi < s)
        {
            peak[gi] = max(peak[gi], peak[gi + s]);
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint stored = f32_to_f16(peak[0] / 127.0);
    float scale = f16tof32(stored);
    if (gi == 0)
    {
        C.Store(dst, stored);
    }
    if (gi < HD / 4)
    {
        uint4 q = 0;
        if (scale > 0)
        {
            float4 v = float4(x[4 * gi], x[4 * gi + 1], x[4 * gi + 2], x[4 * gi + 3]);
            q = asuint(int4(clamp(round(v / scale), -127.0, 127.0))) & 0xFFu;
        }
        C.Store(dst + 4u + gi * 4u, q.x | (q.y << 8) | (q.z << 16) | (q.w << 24));
    }
}
