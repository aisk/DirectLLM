// Q8_0 matvec rows (layout: see matvec_q8_0.hlsl), shared with matvec_expert.hlsl.
#include "wload.hlsl"
#include "wload_b.hlsl"

// Scale and quants of block `idx` (row-major block index). Branch-free: the
// GGUF layout always reads a ninth dword (2 bytes past the block at most; the
// tensors carry tail padding) and shifts by 0 or 16 bits.
void load_block(ByteAddressBuffer Wsrc, uint idx, out float d, out uint q[8])
{
#if LAYOUT == 0
    uint base = WB + idx * 34u;
    uint w0 = Wsrc.Load(base & ~3u);
    d = (base & 2u) ? half_hi(w0) : half_lo(w0);
    uint qbase = base + 2u;
    uint qa = qbase & ~3u;
    uint sh = (qbase & 2u) * 8u;
    uint4 r0 = Wsrc.Load4(qa);
    uint4 r1 = Wsrc.Load4(qa + 16u);
    uint r2 = Wsrc.Load(qa + 32u);
    q[0] = funnel_any(r0.x, r0.y, sh); q[1] = funnel_any(r0.y, r0.z, sh);
    q[2] = funnel_any(r0.z, r0.w, sh); q[3] = funnel_any(r0.w, r1.x, sh);
    q[4] = funnel_any(r1.x, r1.y, sh); q[5] = funnel_any(r1.y, r1.z, sh);
    q[6] = funnel_any(r1.z, r1.w, sh); q[7] = funnel_any(r1.w, r2, sh);
#else
    uint4 r0 = Wsrc.Load4(WB + idx * 32u);
    uint4 r1 = Wsrc.Load4(WB + idx * 32u + 16u);
    q[0] = r0.x; q[1] = r0.y; q[2] = r0.z; q[3] = r0.w;
    q[4] = r1.x; q[5] = r1.y; q[6] = r1.z; q[7] = r1.w;
    uint sw = Wsrc.Load(WB + aux + ((idx * 2u) & ~3u));
    d = (idx & 1u) ? half_hi(sw) : half_lo(sw);
#endif
}

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    for (uint b = lane; b < nb; b += TPR)
    {
        // All NR blocks first (rows past n_out clamped, discarded by the caller).
        float d[NR];
        uint q[NR][8];
        [unroll]
        for (uint r0 = 0; r0 < NR; r0++)
        {
            load_block(Wsrc, min(row0 + r0, n_out - 1u) * nb + b, d[r0], q[r0]);
        }
        float4 xv[8];
        [unroll] for (uint k = 0; k < 8; k++) xv[k] = asfloat(X.Load4(XB + (b * 32u + 4u * k) * 4u));
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            float s = 0;
            [unroll] for (uint k2 = 0; k2 < 8; k2++) s += dot(s8x4(q[r][k2]), xv[k2]);
            acc[r] += d[r] * s;
        }
    }
}
