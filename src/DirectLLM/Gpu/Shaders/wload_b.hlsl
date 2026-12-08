// Weight loads from a buffer passed as a parameter (matvec rows, see
// mv_q4_k.hlsl): the expert kernels select their slot page once and call the
// row code with it. Kept out of wload.hlsl: merely declaring these helpers in
// the GEMM kernels made DXC's output ~20% slower (RX 6800).
#ifndef WLOAD_B_HLSL
#define WLOAD_B_HLSL

// Branch-free loads of 2-byte aligned data from buffer B: always read one extra dword
// and shift by 0 or 16 bits, so lanes with different alignment do not
// diverge and the loads of several rows can be issued together. Read up to 4
// bytes past the value (tensors carry tail padding).
uint funnel_any(uint lo, uint hi, uint sh)
{
    // (hi << 1) << (31 - sh) is hi << (32 - sh) without the undefined shift by 32.
    return (lo >> sh) | ((hi << 1u) << (31u - sh));
}

uint4 wload16_ub(ByteAddressBuffer B, uint addr)
{
    uint a = addr & ~3u;
    uint sh = (addr & 2u) * 8u;
    uint4 r = B.Load4(a);
    uint e = B.Load(a + 16u);
    return uint4(funnel_any(r.x, r.y, sh), funnel_any(r.y, r.z, sh), funnel_any(r.z, r.w, sh), funnel_any(r.w, e, sh));
}

uint2 wload8_ub(ByteAddressBuffer B, uint addr)
{
    uint a = addr & ~3u;
    uint sh = (addr & 2u) * 8u;
    uint3 r = B.Load3(a);
    return uint2(funnel_any(r.x, r.y, sh), funnel_any(r.y, r.z, sh));
}

float wload_half_b(ByteAddressBuffer B, uint addr)
{
    uint w = B.Load(addr & ~3u);
    return (addr & 2u) ? half_hi(w) : half_lo(w);
}

#endif
