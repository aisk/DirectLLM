// Qwen4 QSA selection, one group per token: the cells the token attends to, ascending, into SEL[t][0, CNT[t]).
//  - A token that sees at most `top` complete pools ((pos + 1) / ratio <= top) keeps every cell [0, pos]: dense.
//  - Otherwise the `top` pools with the highest scores (ties keep the lower pool, as ds4 and the CPU path), each
//    expanded to its `ratio` cells, then the token's incomplete pool (the (pos + 1) % ratio newest cells).
// The k-th score is found exactly by a radix select on the float bits (scores are >= 0, so the bits order like the
// values), as ds4's idx_select (ds4_qwen4_index.cuh:26-70), reading the scores twice:
//  1. a histogram of the top 12 bits (bits 30..19; the sign is clear) gives the bin of the k-th score;
//  2. the pools in that bin and above (at most CAP; more, and the later passes read the scores again) go to a
//     groupshared list, whose radix passes over bits 18..0 give the k-th score: the cutoff;
//  3. the kept pools are marked in groupshared bitmaps (above the cutoff, and at it) a segment of pools at a time,
//     and written in index order: prefix sums of the threads' bit counts give each thread's output offset and its
//     share of the tied pools (the lowest ones are kept).
// Every pass reads the scores in index order across the threads. The cutoff and the tie rule do not depend on how the
// passes split the bits, so the selection equals a full sort's. Selection is per token, so it does not depend on how
// the batch is split (unlike llama.cpp's per-ubatch top-k, #33751).
// Constants: pos0, ratio, top, stride (floats per score row), sel_stride (uints per SEL row).
// Grid: (n). Bindings: t0 = S fp32 [n][stride] (qsa_score.hlsl), u0 = SEL uint [n][sel_stride], u1 = CNT uint [n].
#include "common.hlsl"

#define THREADS 256
#define BIN_SHIFT 19u                // first pass: bits 30..19
#define BINS 4096u
#define BINS_PER_THREAD (BINS / THREADS)
#define CAP (BINS / 2u)              // listed pools: keys in buf[0, CAP), pools in buf[CAP, 2 CAP)
#define WORDS 1024u                  // bitmap words per segment: 32768 pools
#define WORDS_PER_THREAD (WORDS / THREADS)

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

groupshared uint buf[BINS];          // the first pass's histogram, then the list
groupshared uint above[WORDS];       // bitmaps of a segment: pools above the cutoff ...
groupshared uint at[WORDS];          // ... and at it
groupshared uint hist[256];
groupshared uint scan[THREADS];
groupshared uint s_threshold;
groupshared uint s_need;
groupshared uint s_count;
groupshared uint s_listed;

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

    // 1. Histogram of the top bits, and the bin of the top-th score (bins in descending order).
    [unroll]
    for (uint b0 = 0; b0 < BINS_PER_THREAD; b0++)
    {
        buf[gi * BINS_PER_THREAD + b0] = 0;
    }
    if (gi == 0)
    {
        s_listed = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint i1 = gi; i1 < visible; i1 += THREADS)
    {
        InterlockedAdd(buf[key_of(t, i1) >> BIN_SHIFT], 1u);
    }
    GroupMemoryBarrierWithGroupSync();
    uint high = BINS - 1u - gi * BINS_PER_THREAD; // this thread's bins: high, high - 1, ...
    uint sum = 0;
    [unroll]
    for (uint b1 = 0; b1 < BINS_PER_THREAD; b1++)
    {
        sum += buf[high - b1];
    }
    uint total;
    uint before = exclusive_scan(gi, sum, total);
    if (before < top && top <= before + sum)
    {
        for (uint b2 = 0; b2 < BINS_PER_THREAD; b2++)
        {
            uint c = buf[high - b2];
            if (top <= before + c)
            {
                s_threshold = (high - b2) << BIN_SHIFT;
                s_need = top - before;
                s_count = before + c; // pools in the bin and above
                break;
            }
            before += c;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // 2. The list: pools in the cutoff's bin and above, when they fit.
    uint bin = s_threshold >> BIN_SHIFT;
    bool listed = s_count <= CAP;
    for (uint i2 = gi; i2 < (listed ? visible : 0u); i2 += THREADS)
    {
        uint key = key_of(t, i2);
        if ((key >> BIN_SHIFT) >= bin)
        {
            uint slot;
            InterlockedAdd(s_listed, 1u, slot);
            buf[slot] = key;
            buf[CAP + slot] = i2;
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Radix passes over bits 18..11, 10..3 and 2..0, on the list or (past CAP) on every score.
    uint count = listed ? s_count : visible;
    [unroll]
    for (uint pass = 0; pass < 3u; pass++)
    {
        uint shift = pass == 0 ? 11u : pass == 1 ? 3u : 0u;
        uint digits = pass == 2 ? 7u : 255u;
        uint mask = 0xFFFFFFFFu << (pass == 0 ? BIN_SHIFT : pass == 1 ? 11u : 3u);
        uint prefix = s_threshold;
        uint rank = s_need;
        hist[gi] = 0;
        GroupMemoryBarrierWithGroupSync();
        for (uint j = gi; j < count; j += THREADS)
        {
            uint key = listed ? buf[j] : key_of(t, j);
            if ((key & mask) == prefix)
            {
                InterlockedAdd(hist[(key >> shift) & digits], 1u);
            }
        }
        GroupMemoryBarrierWithGroupSync();
        uint digit = 255u - gi; // thread order = descending digits
        uint n_digit = hist[digit];
        uint below = exclusive_scan(gi, n_digit, total);
        if (below < rank && rank <= below + n_digit)
        {
            s_threshold = prefix | (digit << shift);
            s_need = rank - below;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    uint cutoff = s_threshold;
    uint ties = s_need; // pools at the cutoff that are kept: the lowest ones

    // 3. Per segment of 32 x WORDS pools: mark the kept pools, then write them in index order.
    uint o_base = 0, e_base = 0; // pools kept and pools at the cutoff in earlier segments
    for (uint seg = 0; seg < visible; seg += 32u * WORDS)
    {
        [unroll]
        for (uint w0 = 0; w0 < WORDS_PER_THREAD; w0++)
        {
            above[gi * WORDS_PER_THREAD + w0] = 0;
            at[gi * WORDS_PER_THREAD + w0] = 0;
        }
        GroupMemoryBarrierWithGroupSync();
        uint seg_end = min(visible, seg + 32u * WORDS);
        for (uint j2 = gi; j2 < (listed ? count : seg_end - seg); j2 += THREADS)
        {
            uint p = listed ? buf[CAP + j2] : seg + j2;
            uint key = listed ? buf[j2] : key_of(t, p);
            if (p >= seg && p < seg_end && key >= cutoff)
            {
                uint bit = 1u << (p & 31u);
                uint word = (p - seg) >> 5;
                if (key > cutoff)
                {
                    InterlockedOr(above[word], bit);
                }
                else
                {
                    InterlockedOr(at[word], bit);
                }
            }
        }
        GroupMemoryBarrierWithGroupSync();
        uint ng = 0, ne = 0;
        [unroll]
        for (uint w1 = 0; w1 < WORDS_PER_THREAD; w1++)
        {
            ng += countbits(above[gi * WORDS_PER_THREAD + w1]);
            ne += countbits(at[gi * WORDS_PER_THREAD + w1]);
        }
        // Both counts fit in 16 bits (at most 32 x WORDS pools a segment).
        uint packed = exclusive_scan(gi, ng | (ne << 16), total);
        uint e = e_base + (packed >> 16);
        uint o = o_base + (packed & 0xFFFFu) + min(e, ties) - min(e_base, ties);
        [unroll]
        for (uint w2 = 0; w2 < WORDS_PER_THREAD; w2++)
        {
            uint word = gi * WORDS_PER_THREAD + w2;
            uint g = above[word], q = at[word];
            uint bits = g | q;
            while (bits != 0)
            {
                uint b = firstbitlow(bits);
                uint m = 1u << b;
                bits &= ~m;
                bool keep = (g & m) != 0;
                if (!keep && e < ties)
                {
                    keep = true;
                }
                e += (q & m) != 0 ? 1u : 0u;
                if (keep)
                {
                    uint p = seg + word * 32u + b;
                    for (uint m2 = 0; m2 < ratio; m2++)
                    {
                        SEL.Store((row + o * ratio + m2) * 4u, p * ratio + m2);
                    }
                    o++;
                }
            }
        }
        uint e_seg = total >> 16;
        o_base += (total & 0xFFFFu) + min(e_base + e_seg, ties) - min(e_base, ties);
        e_base += e_seg;
        GroupMemoryBarrierWithGroupSync();
    }
    uint base = visible * ratio;
    for (uint m3 = gi; m3 < tail; m3 += THREADS)
    {
        SEL.Store((row + top * ratio + m3) * 4u, base + m3);
    }
    if (gi == 0)
    {
        CNT.Store(t * 4u, top * ratio + tail);
    }
}
