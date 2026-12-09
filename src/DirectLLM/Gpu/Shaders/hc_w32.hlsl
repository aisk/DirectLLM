// Weight blocks of the fused hyper-connection kernels (hc_pre.hlsl, hc_mixf.hlsl). Define WQ8: 1 = Q8_0 GGUF blocks
// (34 bytes: fp16 scale, 32 int8, 2-byte aligned), 0 = F32.
// Q8_0 blocks are read branch-free as mv_q8_0.hlsl does: aligned dwords, always one extra (up to 2 bytes past the
// block, covered by the weight tail padding), shifted by 0 or 16 bits after the loads, so lanes of either alignment
// do not diverge and every load is in flight before the first use.

// The 32 weights of block `b` of row `row` (a matrix of `n_in` columns) as loaded: load first, use after other
// work.
struct W32
{
#if WQ8
    uint dw;
    uint sh;
    uint4 r0;
    uint4 r1;
    uint r2;
#else
    float4 w[8];
#endif
};

W32 load_w32(ByteAddressBuffer Wb, uint row, uint b, uint n_in)
{
    W32 o;
#if WQ8
    uint base = (row * (n_in / 32u) + b) * 34u;
    // The scale is in the low half when the block is 4-byte aligned, else in the high half; the quants start 2 bytes
    // later, so they are shifted by 16 bits exactly when the scale is not.
    o.dw = Wb.Load(base & ~3u);
    o.sh = 16u - (base & 2u) * 8u;
    uint qa = (base + 2u) & ~3u;
    o.r0 = Wb.Load4(qa);
    o.r1 = Wb.Load4(qa + 16u);
    o.r2 = Wb.Load(qa + 32u);
#else
    uint base = (row * n_in + b * 32u) * 4u;
    [unroll] for (uint k = 0; k < 8; k++) o.w[k] = asfloat(Wb.Load4(base + 16u * k));
#endif
    return o;
}

#if WQ8
uint hc_funnel(uint lo, uint hi, uint sh)
{
    // (hi << 1) << (31 - sh) is hi << (32 - sh) without the undefined shift by 32.
    return (lo >> sh) | ((hi << 1u) << (31u - sh));
}
#endif

// Dot of a loaded block with eight float4 of activations. Q8_0 sums the int8 products first and scales once, as the
// matvec kernels do.
float dot_w32(W32 w, float4 x[8])
{
#if WQ8
    float d = w.sh == 16u ? half_lo(w.dw) : half_hi(w.dw);
    uint sh = w.sh;
    float s = dot(s8x4(hc_funnel(w.r0.x, w.r0.y, sh)), x[0]) + dot(s8x4(hc_funnel(w.r0.y, w.r0.z, sh)), x[1])
            + dot(s8x4(hc_funnel(w.r0.z, w.r0.w, sh)), x[2]) + dot(s8x4(hc_funnel(w.r0.w, w.r1.x, sh)), x[3])
            + dot(s8x4(hc_funnel(w.r1.x, w.r1.y, sh)), x[4]) + dot(s8x4(hc_funnel(w.r1.y, w.r1.z, sh)), x[5])
            + dot(s8x4(hc_funnel(w.r1.z, w.r1.w, sh)), x[6]) + dot(s8x4(hc_funnel(w.r1.w, w.r2, sh)), x[7]);
    return d * s;
#else
    float s = 0;
    [unroll] for (uint k = 0; k < 8; k++) s += dot(w.w[k], x[k]);
    return s;
#endif
}
