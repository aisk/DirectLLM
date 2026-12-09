// Qwen4 QSA selection, one group per token: the cells the token attends to, ascending, into SEL[t][0, CNT[t]).
//  - A token that sees at most `top` complete pools ((pos + 1) / ratio <= top) keeps every cell [0, pos]: dense.
//  - Otherwise the `top` pools with the highest scores (ties keep the lower pool, as ds4 and the CPU path), each
//    expanded to its `ratio` cells, then the token's incomplete pool (the (pos + 1) % ratio newest cells).
// The k-th score is found exactly by a radix select on the float bits (scores are >= 0, so the bits order like the
// values), a byte per pass from the top, as ds4's idx_select (ds4_qwen4_index.cuh:26-70). The kept pools are then
// gathered in index order: each thread owns a contiguous run of pools, and prefix sums over the threads give each
// run its output offset and its share of the tied pools.
// Selection is per token, so it does not depend on how the batch is split (unlike llama.cpp's per-ubatch top-k,
// #33751).
// Constants: pos0, ratio, top, stride (floats per score row), sel_stride (uints per SEL row).
// Grid: (n). Bindings: t0 = S fp32 [n][stride] (qsa_score.hlsl), u0 = SEL uint [n][sel_stride], u1 = CNT uint [n].
#include "common.hlsl"

#define THREADS 256

cbuffer Constants : register(b0)
{
    uint pos0;
    uint ratio;
    uint top;
    uint stride;
    uint sel_stride;
};

ByteAddressBuffer S : register(t0);
RWByteAddressBuffer SEL : register(u0);
RWByteAddressBuffer CNT : register(u1);

groupshared uint hist[THREADS];
groupshared uint scan[THREADS];
groupshared uint s_threshold;
groupshared uint s_need;

// Exclusive prefix sum over the group (in thread order); `total` gets the sum of all values.
uint exclusive_scan(uint gi, uint v, out uint total)
{
    scan[gi] = v;
    GroupMemoryBarrierWithGroupSync();
    [unroll]
    for (uint off = 1; off < THREADS; off <<= 1)
    {
        uint a = gi >= off ? scan[gi - off] : 0u;
        GroupMemoryBarrierWithGroupSync();
        scan[gi] += a;
        GroupMemoryBarrierWithGroupSync();
    }
    uint inclusive = scan[gi];
    total = scan[THREADS - 1];
    GroupMemoryBarrierWithGroupSync();
    return inclusive - v;
}

uint key_of(uint t, uint p)
{
    float s = asfloat(S.Load((t * stride + p) * 4u));
    return s > 0.0 ? asuint(s) : 0u;
}

[numthreads(THREADS, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint t = gid.x;
    uint pos = pos0 + t;
    uint visible = (pos + 1u) / ratio;
    uint tail = (pos + 1u) % ratio;
    uint row = t * sel_stride;
    if (visible <= top)
    {
        for (uint i = gi; i <= pos; i += THREADS)
        {
            SEL.Store((row + i) * 4u, i);
        }
        if (gi == 0)
        {
            CNT.Store(t * 4u, pos + 1u);
        }
        return;
    }

    if (gi == 0)
    {
        s_threshold = 0;
        s_need = top;
    }
    GroupMemoryBarrierWithGroupSync();
    uint total;
    [loop]
    for (uint pass = 0; pass < 4u; pass++)
    {
        uint shift = 24u - 8u * pass;
        uint mask = pass == 0 ? 0u : (0xFFFFFFFFu << (shift + 8u));
        uint prefix = s_threshold;
        uint rank = s_need;
        hist[gi] = 0;
        GroupMemoryBarrierWithGroupSync();
        for (uint i = gi; i < visible; i += THREADS)
        {
            uint key = key_of(t, i);
            if ((key & mask) == prefix)
            {
                InterlockedAdd(hist[(key >> shift) & 255u], 1u);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        uint digit = 255u - gi; // thread order = descending digits
        uint count = hist[digit];
        uint before = exclusive_scan(gi, count, total);
        if (before < rank && rank <= before + count)
        {
            s_threshold = prefix | (digit << shift);
            s_need = rank - before;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint cutoff = s_threshold;
    uint ties = s_need; // pools equal to the cutoff that are kept: the lowest ones

    uint chunk = (visible + THREADS - 1u) / THREADS;
    uint begin = min(visible, gi * chunk);
    uint end = min(visible, begin + chunk);
    uint ng = 0, ne = 0;
    for (uint i2 = begin; i2 < end; i2++)
    {
        uint key = key_of(t, i2);
        ng += key > cutoff ? 1u : 0u;
        ne += key == cutoff ? 1u : 0u;
    }
    uint g_before = exclusive_scan(gi, ng, total);
    uint e_before = exclusive_scan(gi, ne, total);
    uint o = g_before + min(e_before, ties);
    uint e = e_before;
    for (uint i3 = begin; i3 < end; i3++)
    {
        uint key = key_of(t, i3);
        bool keep = key > cutoff;
        if (!keep && key == cutoff && e < ties)
        {
            keep = true;
            e++;
        }
        if (keep)
        {
            for (uint m = 0; m < ratio; m++)
            {
                SEL.Store((row + o * ratio + m) * 4u, i3 * ratio + m);
            }
            o++;
        }
    }
    uint base = visible * ratio;
    for (uint m2 = gi; m2 < tail; m2 += THREADS)
    {
        SEL.Store((row + top * ratio + m2) * 4u, base + m2);
    }
    if (gi == 0)
    {
        CNT.Store(t * 4u, top * ratio + tail);
    }
}
