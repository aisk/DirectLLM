// Read probe of the memory governor: reads two windows of a buffer (count 16-byte words each) and folds them into
// one word, so the GPU time of the dispatch is the time to read 2 x count x 16 bytes from wherever the buffer lives
// (VRAM, or system memory over PCIe when Windows demoted it). The store happens only for an impossible sum, so
// nothing is written and the loads cannot be optimized away.
// Constants: count (16-byte words per window), threads (total threads of the dispatch).
// Bindings: t0 = window A, t1 = window B (count * 16 bytes each), u0 = R (4 bytes).

cbuffer Constants : register(b0)
{
    uint count;
    uint threads;
};

ByteAddressBuffer A : register(t0);
ByteAddressBuffer B : register(t1);
RWByteAddressBuffer R : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint4 acc = uint4(0, 0, 0, 0);
    for (uint w = gid.x * 256u + gi; w < count; w += threads)
    {
        acc ^= A.Load4(w * 16u);
        acc += B.Load4(w * 16u);
    }
    uint s = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (s == 0x9E3779B9u && threads == 0u)
    {
        R.Store(0, s);
    }
}
