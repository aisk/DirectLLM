// Q8_0 matvec. W rows are n_in/32 blocks. Work unit = one block (32 values).
// LAYOUT 0: GGUF blocks, 34 bytes each {half d; int8 qs[32]} (2-byte aligned,
//           read with aligned dword loads + funnel shifts).
// LAYOUT 1: repacked, 4-byte aligned: all qs first (32 bytes per block, row-major
//           over blocks), then all d as fp16 starting at byte `aux`.
#include "common.hlsl"

#ifndef LAYOUT
#define LAYOUT 0
#endif
#ifndef NR
#define NR 1
#endif

cbuffer Constants : register(b0)
{
    uint n_in;
    uint n_out;
    uint groups_x;
    uint aux;
};

ByteAddressBuffer W : register(t0);
ByteAddressBuffer X : register(t1);
RWByteAddressBuffer Y : register(u0);

// Scale and quants of block `idx` (row-major block index).
void load_block(uint idx, out float d, out uint q[8])
{
#if LAYOUT == 0
    uint base = idx * 34u;
    uint w0 = W.Load(base & ~3u);
    d = (base & 2u) ? half_hi(w0) : half_lo(w0);
    uint qbase = base + 2u;
    uint qa = qbase & ~3u;
    uint sh = (qbase & 2u) * 8u;
    uint4 r0 = W.Load4(qa);
    uint4 r1 = W.Load4(qa + 16u);
    // The ninth dword is only needed when the quants are misaligned;
    // reading it otherwise could run past the end of the tensor.
    uint r2 = sh != 0 ? W.Load(qa + 32u) : 0u;
    q[0] = funnel(r0.x, r0.y, sh); q[1] = funnel(r0.y, r0.z, sh);
    q[2] = funnel(r0.z, r0.w, sh); q[3] = funnel(r0.w, r1.x, sh);
    q[4] = funnel(r1.x, r1.y, sh); q[5] = funnel(r1.y, r1.z, sh);
    q[6] = funnel(r1.z, r1.w, sh); q[7] = funnel(r1.w, r2, sh);
#else
    uint4 r0 = W.Load4(idx * 32u);
    uint4 r1 = W.Load4(idx * 32u + 16u);
    q[0] = r0.x; q[1] = r0.y; q[2] = r0.z; q[3] = r0.w;
    q[4] = r1.x; q[5] = r1.y; q[6] = r1.z; q[7] = r1.w;
    uint sw = W.Load(aux + ((idx * 2u) & ~3u));
    d = (idx & 1u) ? half_hi(sw) : half_lo(sw);
#endif
}

void rows_partial(uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    for (uint b = lane; b < nb; b += TPR)
    {
        float4 xv[8];
        [unroll] for (uint k = 0; k < 8; k++) xv[k] = asfloat(X.Load4((b * 32u + 4u * k) * 4u));
        [unroll]
        for (uint r = 0; r < NR; r++)
        {
            if (row0 + r < n_out)
            {
                float d;
                uint q[8];
                load_block((row0 + r) * nb + b, d, q);
                float s = 0;
                [unroll] for (uint k2 = 0; k2 < 8; k2++) s += dot(s8x4(q[k2]), xv[k2]);
                acc[r] += d * s;
            }
        }
    }
}

#include "matvec_main.hlsl"
