// Slot table from the routed ids on the GPU: T[p] = Map[map_base + Ids[p]]
// for p < pairs. Map holds the expert cache slot of every (layer, expert), or
// 0xFFFFFFFF when the expert is not cached (the expert kernels then skip the
// pair and the CPU computes it). Lets decode record the expert kernels before
// the host has seen the routing.
// Constants: pairs, map_base. Bindings: t0 = Ids (uint), t1 = Map (uint), u0 = T (uint).

cbuffer Constants : register(b0)
{
    uint pairs;
    uint map_base;
};

ByteAddressBuffer Ids : register(t0);
ByteAddressBuffer Map : register(t1);
RWByteAddressBuffer T : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint p = gid.x * 64u + gi;
    if (p < pairs)
    {
        T.Store(p * 4u, Map.Load((map_base + Ids.Load(p * 4u)) * 4u));
    }
}
