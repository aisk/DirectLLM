// Byte-granular weight loads from a buffer passed as a parameter (the low-bit matvec rows, like wload_b.hlsl):
// MXFP4 blocks are 17 bytes, so its data has any alignment. Branch-free: one extra dword is read and shifted by
// 0, 8, 16 or 24 bits; reads up to 4 bytes past the value (tensors carry tail padding).
#ifndef WLOAD_U_HLSL
#define WLOAD_U_HLSL
#include "wload_b.hlsl"

uint4 wload16_u1(ByteAddressBuffer B, uint addr)
{
    uint a = addr & ~3u;
    uint sh = (addr & 3u) * 8u;
    uint4 r = B.Load4(a);
    uint e = B.Load(a + 16u);
    return uint4(funnel_any(r.x, r.y, sh), funnel_any(r.y, r.z, sh), funnel_any(r.z, r.w, sh), funnel_any(r.w, e, sh));
}

// 4 bytes at a 2-byte aligned address.
uint wload4_ub(ByteAddressBuffer B, uint addr)
{
    uint2 r = B.Load2(addr & ~3u);
    return funnel_any(r.x, r.y, (addr & 2u) * 8u);
}

uint wload_byte_b(ByteAddressBuffer B, uint addr)
{
    return (B.Load(addr & ~3u) >> ((addr & 3u) * 8u)) & 0xFFu;
}

// The 16-bit value at a 2-byte aligned address.
uint wload_u16_b(ByteAddressBuffer B, uint addr)
{
    return (B.Load(addr & ~3u) >> ((addr & 2u) * 8u)) & 0xFFFFu;
}

#endif
