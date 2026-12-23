// Kernels of the GpuBench "readback" spike (ReadbackChain.cs), beside the engine's moe_topk.hlsl and moe_map.hlsl.
// MODE picks one. Hash is the C# side's ReadbackPattern.
//   0 BURN      GPU time before the routing: one integer update per word of State and `iterations` more, whose result
//               `mask` (0, which the compiler cannot know) throws away.
//   1 EXPERT    the same after the routing; binds the slot table and the normalized input, as the expert kernels do.
//   2 RESIDUAL  Hidden[i] = pattern of the tag. Also fills the buffers of the "forms" and "read" checks.
//   3 NORM      Norm[i] from Hidden[i].
//   4 LOGITS    router logits with a known order; a stale Norm changes it. poison = 1: one NaN.
//   5 MAP       moe_map.hlsl with the ids bound as a UAV: ids and table are ranges of one buffer.
//   6 PACK      MAP that also writes the normalized input and the residual into that buffer.
//   7 DIRECT    moe_map.hlsl that also writes ids, weights, status, table, normalized input and residual into a
//               CPU-visible buffer.
//   8 COMBINE   the previous layer's combine: reads weights, slot table and the CPU's experts, writes Hidden, and
//               adds what it read to a running checksum.

uint Hash(uint t, uint i)
{
    uint v = (t * 0x9E3779B1u) ^ (i * 0x85EBCA6Bu);
    return v ^ (v >> 15);
}

uint NormOf(uint hidden, uint i)
{
    return hidden * 0x2545F491u + i;
}

#if MODE == 0 || MODE == 1

cbuffer Constants : register(b0)
{
    uint iterations;
    uint mask;
};

#if MODE == 1
ByteAddressBuffer Table : register(t0);
ByteAddressBuffer Norm : register(t1);
#endif
RWByteAddressBuffer State : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    uint s = State.Load(i * 4u);
    uint burn = s ^ i;
#if MODE == 1
    burn += Table.Load((i & 7u) * 4u) + Norm.Load((i & 1023u) * 4u);
#endif
    for (uint n = 0; n < iterations; n++)
    {
        burn = burn * 1664525u + 1013904223u;
        burn ^= burn >> 15;
    }
    State.Store(i * 4u, s + 1u + (burn & mask));
}

#elif MODE == 2

cbuffer Constants : register(b0)
{
    uint tag;
    uint words;
};

RWByteAddressBuffer Hidden : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < words)
    {
        Hidden.Store(tid.x * 4u, Hash(tag, tid.x));
    }
}

#elif MODE == 3

cbuffer Constants : register(b0)
{
    uint words;
};

ByteAddressBuffer Hidden : register(t0);
RWByteAddressBuffer Norm : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < words)
    {
        Norm.Store(tid.x * 4u, NormOf(Hidden.Load(tid.x * 4u), tid.x));
    }
}

#elif MODE == 4

cbuffer Constants : register(b0)
{
    uint tag;
    uint n_exp;
    uint poison;
};

ByteAddressBuffer Norm : register(t0);
RWByteAddressBuffer Logits : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint e = tid.x;
    if (e < n_exp)
    {
        // An odd factor and a power of two: every rank once.
        uint h = Hash(tag, 0x10001u);
        uint rank = (e * (h | 1u) + (h >> 8)) & (n_exp - 1u);
        if (Norm.Load(0) != NormOf(Hash(tag, 0), 0))
        {
            rank ^= 1u;
        }
        float scale = 0.125 + 0.03125 * (float)((h >> 20) & 7u);
        Logits.Store(e * 4u, poison != 0 && e == 3 ? 0x7FC00000u : asuint((float)rank * scale));
    }
}

#elif MODE == 5

cbuffer Constants : register(b0)
{
    uint pairs;
    uint map_base;
};

ByteAddressBuffer Map : register(t0);
RWByteAddressBuffer T : register(u0);
RWByteAddressBuffer Ids : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint p = tid.x;
    if (p < pairs)
    {
        T.Store(p * 4u, Map.Load((map_base + Ids.Load(p * 4u)) * 4u));
    }
}

#elif MODE == 6

// *_at: byte offsets in Pack; the ids are at 0.
cbuffer Constants : register(b0)
{
    uint pairs;
    uint map_base;
    uint table_at;
    uint norm_at;
    uint norm_words;
    uint hidden_at;
    uint hidden_words;
};

ByteAddressBuffer Map : register(t0);
ByteAddressBuffer Norm : register(t1);
ByteAddressBuffer Hidden : register(t2);
RWByteAddressBuffer Pack : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint p = tid.x;
    if (p < pairs)
    {
        Pack.Store(table_at + p * 4u, Map.Load((map_base + Pack.Load(p * 4u)) * 4u));
    }
    uint w = p * 4u;
    if (w < norm_words)
    {
        Pack.Store4(norm_at + w * 4u, Norm.Load4(w * 4u));
    }
    if (w < hidden_words)
    {
        Pack.Store4(hidden_at + w * 4u, Hidden.Load4(w * 4u));
    }
}

#elif MODE == 7

// *_at: byte offsets in Host (status_at: of this layer's word); the ids are at 0.
cbuffer Constants : register(b0)
{
    uint pairs;
    uint map_base;
    uint weights_at;
    uint status_at;
    uint table_at;
    uint norm_at;
    uint norm_words;
    uint hidden_at;
    uint hidden_words;
    uint layer;
};

ByteAddressBuffer Ids : register(t0);
ByteAddressBuffer Weights : register(t1);
ByteAddressBuffer Status : register(t2);
ByteAddressBuffer Map : register(t3);
ByteAddressBuffer Norm : register(t4);
ByteAddressBuffer Hidden : register(t5);
RWByteAddressBuffer T : register(u0);
RWByteAddressBuffer Host : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint p = tid.x;
    if (p < pairs)
    {
        uint e = Ids.Load(p * 4u);
        uint slot = Map.Load((map_base + e) * 4u);
        T.Store(p * 4u, slot);
        Host.Store(p * 4u, e);
        Host.Store(weights_at + p * 4u, Weights.Load(p * 4u));
        Host.Store(table_at + p * 4u, slot);
    }
    if (p == 0)
    {
        Host.Store(status_at, Status.Load(layer * 4u));
    }
    uint w = p * 4u;
    if (w < norm_words)
    {
        Host.Store4(norm_at + w * 4u, Norm.Load4(w * 4u));
    }
    if (w < hidden_words)
    {
        Host.Store4(hidden_at + w * 4u, Hidden.Load4(w * 4u));
    }
}

#else

cbuffer Constants : register(b0)
{
    uint pairs;
    uint words;
    uint extra_on;
};

ByteAddressBuffer Weights : register(t0);
ByteAddressBuffer Table : register(t1);
ByteAddressBuffer Extra : register(t2);
RWByteAddressBuffer Hidden : register(u0);
RWByteAddressBuffer Acc : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    uint extra = extra_on != 0 ? Extra.Load((i & 2047u) * 4u) : 0u;
    if (i < words)
    {
        Hidden.Store(i * 4u, Hidden.Load(i * 4u) + extra + 1u);
    }
    if (i == 0)
    {
        float sum = 0;
        uint a = Acc.Load(0);
        a = ((a << 5) | (a >> 27)) * 0x85EBCA6Bu + extra;
        for (uint p = 0; p < pairs; p++)
        {
            sum += asfloat(Weights.Load(p * 4u));
            a += (Table.Load(p * 4u) + p) * (2u * p + 1u);
        }
        // The CPU's checksum has no such term, so weights that do not add up to 1 show.
        Acc.Store(0, a + (abs(sum - 1.0) < 1e-3 ? 0u : 0x5555u));
    }
}

#endif
