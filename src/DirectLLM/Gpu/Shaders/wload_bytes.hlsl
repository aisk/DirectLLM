// Byte-granular weight loads through wld/wld3 (wload.hlsl) for the GEMM dequantization of the low-bit types:
// single bytes and 16-bit values of the IQ block fields, and 8 bytes at any alignment (MXFP4's 17-byte blocks).
// Reads up to 4 bytes past the value (tensors carry tail padding).
#ifndef WLOAD_BYTES_HLSL
#define WLOAD_BYTES_HLSL

uint wld_byte(uint a)
{
    return (wld(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu;
}

// The 16-bit value at a 2-byte aligned address.
uint wld_u16(uint a)
{
    return (wld(a & ~3u) >> ((a & 2u) * 8u)) & 0xFFFFu;
}

uint2 wload8_a1(uint addr)
{
    uint sh = (addr & 3u) * 8u;
    uint3 r = wld3(addr & ~3u);
    return uint2(funnel(r.x, r.y, sh), funnel(r.y, r.z, sh));
}

#endif
