// Activation quantization shared by quant_q8_1.hlsl (a whole matrix) and moe_swiglu_tile.hlsl (the rows of expert
// tiles): see quant_q8_1.hlsl for the formats. The includer defines QK and has 8 consecutive threads (gi & ~7) hold
// the 8 blocks of a super-block with QK 256.
uint pack_q(float4 v, float id, inout int sum)
{
    int4 q = int4(round(v * id));
#if QK == 256
    q = min(q, 127);
#endif
    sum += (q.x + q.y) + (q.z + q.w);
    return (uint(q.x) & 0xFFu) | ((uint(q.y) & 0xFFu) << 8) | ((uint(q.z) & 0xFFu) << 16) | (uint(q.w) << 24);
}

#if QK == 256
groupshared float Peak[QUANT_THREADS];
#endif

// The 32 values v as int8 (q) with their scale and scaled sum (ds). Has a group barrier with QK 256: every thread of
// the group calls it.
void quantize32(float4 v[8], uint gi, out uint q[8], out float2 ds)
{
    float amax = 0;
    float peak = 0; // the value of largest magnitude (first one on ties, as ggml)
    [unroll]
    for (uint i = 0; i < 8; i++)
    {
        [unroll]
        for (uint c = 0; c < 4; c++)
        {
            float x = v[i][c];
            if (abs(x) > amax)
            {
                amax = abs(x);
                peak = x;
            }
        }
    }
#if QK == 256
    // Super-blocks of 8 threads: the first block's peak wins ties.
    Peak[gi] = peak;
    GroupMemoryBarrierWithGroupSync();
    uint first = gi & ~7u;
    peak = Peak[first];
    [unroll]
    for (uint t = 1; t < 8; t++)
    {
        float p = Peak[first + t];
        if (abs(p) > abs(peak))
        {
            peak = p;
        }
    }
    float id = peak != 0 ? -127.0 / peak : 0;
    float d = peak != 0 ? 1.0 / id : 0;
#else
    float d = round_f16(amax / 127.0); // f32tof16 may truncate; F16C rounds to nearest even
    float id = amax > 0 ? 127.0 / amax : 0;
#endif
    int sum = 0;
    [unroll]
    for (uint j = 0; j < 8; j++)
    {
        q[j] = pack_q(v[j], id, sum);
    }
    ds = float2(d, d * float(sum));
}
