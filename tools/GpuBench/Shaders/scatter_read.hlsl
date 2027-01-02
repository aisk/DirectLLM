// Reads `block` bytes (a multiple of 4096) at each of the byte offsets in LIST (GpuBench scatter). One group per 4 KiB:
// 256 threads of 16 bytes. COPY=1 stores them packed into DST (a gather), COPY=0 only their sum per group (what an
// attention kernel that reads the rows in place would load).
// Constants: block (bytes). Grid: (blocks x block / 4096). Bindings: t0 = SRC, t1 = LIST uint[blocks], u0 = DST.
cbuffer Constants : register(b0)
{
    uint block;
};

ByteAddressBuffer SRC : register(t0);
ByteAddressBuffer LIST : register(t1);
RWByteAddressBuffer DST : register(u0);

groupshared uint total;

[numthreads(256, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint parts = block / 4096u;
    uint at = LIST.Load(gid.x / parts * 4u) + (gid.x % parts) * 4096u + gi * 16u;
    uint4 v = SRC.Load4(at);
#if COPY
    DST.Store4(gid.x * 4096u + gi * 16u, v);
#else
    if (gi == 0)
    {
        total = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    InterlockedAdd(total, v.x + v.y + v.z + v.w);
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0)
    {
        DST.Store(gid.x * 4u, total);
    }
#endif
}
