// Compares two buffers bit for bit (GpuBench gpu-upload): R[0] counts the 32-bit words of [0, count * 16) that differ,
// R[1] is the index of the first one (the caller starts it at 0xFFFFFFFF). Equal buffers write nothing.
// Constants: count (16-byte words). Bindings: t0 = A, t1 = B, u0 = R (8 bytes).

cbuffer Constants : register(b0)
{
    uint count;
};

ByteAddressBuffer A : register(t0);
ByteAddressBuffer B : register(t1);
RWByteAddressBuffer R : register(u0);

[numthreads(256, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= count)
    {
        return;
    }
    bool4 differs = A.Load4(id.x * 16u) != B.Load4(id.x * 16u);
    if (any(differs))
    {
        uint words = dot(uint4(differs), uint4(1, 1, 1, 1));
        uint first = id.x * 4u + (differs.x ? 0u : differs.y ? 1u : differs.z ? 2u : 3u);
        uint previous;
        R.InterlockedAdd(0, words, previous);
        R.InterlockedMin(4, first, previous);
    }
}
