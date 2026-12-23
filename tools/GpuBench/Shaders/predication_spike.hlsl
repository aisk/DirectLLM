// Kernels of the GpuBench "predication" spike (PredicationBench.cs). MODE picks one; every mode takes the same 8 root
// constants.
//   0 WORK     k0 = id, k1 = burn iterations, k2 = 0 (the mask that throws the burn's result away; the compiler cannot
//              know it), k3 = 1: mix Extra in. t0 = Extra, u0 = State. One order-sensitive integer update per word, so
//              a dispatch that is skipped, repeated or out of order changes the final state.
//   1 MAP      k0 = tag, k1 = layer, k2 = words per row. t0 = Pattern (1: this layer misses), u0 = Flags
//              (missed lo, missed hi, go), u1 = Rows. Writes the layer's readback row and, on a miss, the flags.
//   2 COUNT    k0 = word. u0 = Acc: adds 1 to it.
//   3 SET      k0 = byte offset, k1..k3 = values. u0 = Flags.
//   4 PAYLOAD  k0 = tag, k1 = words. u0 = Rows: a tagged pattern.

cbuffer Constants : register(b0)
{
    uint k0;
    uint k1;
    uint k2;
    uint k3;
    uint k4;
    uint k5;
    uint k6;
    uint k7;
};

#if MODE == 0

ByteAddressBuffer Extra : register(t0);
RWByteAddressBuffer State : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    uint s = State.Load(i * 4u);
    uint burn = s ^ i;
    for (uint n = 0; n < k1; n++)
    {
        burn = burn * 1664525u + 1013904223u;
        burn ^= burn >> 15;
    }
    s ^= k0 * 0x9E3779B1u;
    if (k3 != 0)
    {
        s ^= Extra.Load((i & 2047u) * 4u);
    }
    s = ((s << 13) | (s >> 19)) * 0x85EBCA6Bu + i;
    State.Store(i * 4u, s + (burn & k2));
}

#elif MODE == 1

ByteAddressBuffer Pattern : register(t0);
RWByteAddressBuffer Flags : register(u0);
RWByteAddressBuffer Rows : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    uint i = tid.x;
    uint miss = Pattern.Load(k1 * 4u);
    if (i == 0 && miss != 0)
    {
        Flags.Store3(0, uint3(1, 0, 0));
    }
    if (i < k2)
    {
        // Words 0 and 1: the status tag and the miss flag; the rest stands for the ids, the weights and the norm.
        uint v = i == 0 ? k0 : i == 1 ? miss : (k0 * 0x9E3779B1u) ^ i;
        Rows.Store((k1 * k2 + i) * 4u, v);
    }
}

#elif MODE == 2

RWByteAddressBuffer Acc : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    uint old;
    Acc.InterlockedAdd(k0 * 4u, 1u, old);
}

#elif MODE == 3

RWByteAddressBuffer Flags : register(u0);

[numthreads(1, 1, 1)]
void main()
{
    Flags.Store3(k0, uint3(k1, k2, k3));
}

#else

RWByteAddressBuffer Rows : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x < k1)
    {
        Rows.Store(tid.x * 4u, (k0 * 0x9E3779B1u) ^ tid.x);
    }
}

#endif
