// Slot table from the routed ids on the GPU: T[p] = Map[map_base + Ids[p]]
// for p < pairs. Map holds the expert cache slot of every (layer, expert), or
// 0xFFFFFFFF when the expert is not cached (the expert kernels then skip the
// pair and the CPU computes it). Lets decode record the expert kernels before
// the host has seen the routing.
// Constants: pairs, map_base. Bindings: t0 = Ids (uint), t1 = Map (uint), u0 = T (uint).
//
// READBACK: also writes what the CPU reads of the layer into Host, a buffer in
// write-back system memory: ids, weights and table [pairs], the status word
// status_word, and rows of 4 floats of the normalized input and the residual.
// The *_at constants are byte offsets in Host (MoeReadbackLayout; norm_at and
// hidden_at need only the 4-byte alignment of raw buffers). One thread per
// pair and per row of 4 floats. Nothing here reads Host.
// The first and the last thread also store sequence, at byte 0 and at tail_at,
// the two ends of Host: the CPU compares them to notice a readback that did not
// arrive (MoeReadback.Arrived).
// Bindings: t2 = Weights (fp32), t3 = Status (uint), t4 = Norm (fp32), t5 = Hidden (fp32), u1 = Host.

#ifdef READBACK
cbuffer Constants : register(b0)
{
    uint pairs;
    uint map_base;
    uint ids_at;
    uint weights_at;
    uint table_at;
    uint status_at;
    uint status_word;
    uint norm_at;
    uint norm_rows;
    uint hidden_at;
    uint hidden_rows;
    uint sequence;
    uint tail_at;
};
#else
cbuffer Constants : register(b0)
{
    uint pairs;
    uint map_base;
};
#endif

ByteAddressBuffer Ids : register(t0);
ByteAddressBuffer Map : register(t1);
RWByteAddressBuffer T : register(u0);
#ifdef READBACK
ByteAddressBuffer Weights : register(t2);
ByteAddressBuffer Status : register(t3);
ByteAddressBuffer Norm : register(t4);
ByteAddressBuffer Hidden : register(t5);
RWByteAddressBuffer Host : register(u1);
#endif

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    uint p = gid.x * 64u + gi;
    if (p < pairs)
    {
        uint id = Ids.Load(p * 4u);
        uint slot = Map.Load((map_base + id) * 4u);
        T.Store(p * 4u, slot);
#ifdef READBACK
        Host.Store(ids_at + p * 4u, id);
        Host.Store(weights_at + p * 4u, Weights.Load(p * 4u));
        Host.Store(table_at + p * 4u, slot);
#endif
    }
#ifdef READBACK
    if (p == 0u)
    {
        Host.Store(status_at, Status.Load(status_word * 4u));
        Host.Store(0u, sequence);
    }
    if (p == max(pairs, max(norm_rows, hidden_rows)) - 1u)
    {
        Host.Store(tail_at, sequence);
    }
    if (p < norm_rows)
    {
        Host.Store4(norm_at + p * 16u, Norm.Load4(p * 16u));
    }
    if (p < hidden_rows)
    {
        Host.Store4(hidden_at + p * 16u, Hidden.Load4(p * 16u));
    }
#endif
}
