// Weight loads through wld/wld2/wld3/wld4(addr). Plain kernels read their
// single W buffer (the defaults below); expert kernels define WPAGED and their
// own wld* that select one of several slot pages. The unaligned helpers mirror
// load8_a2/load16_a2/load_half_a2 in common.hlsl.

#ifndef WPAGED
uint wld(uint a) { return W.Load(a); }
uint2 wld2(uint a) { return W.Load2(a); }
uint3 wld3(uint a) { return W.Load3(a); }
uint4 wld4(uint a) { return W.Load4(a); }
#endif

// Byte offset added to every weight address (an expert slot) and to every
// activation address (the input row of an expert pair). 0 for plain kernels.
#ifndef WB
#define WB 0u
#endif
#ifndef XB
#define XB 0u
#endif

uint2 wload8_a2(uint addr)
{
    uint a = addr & ~3u;
    if ((addr & 2u) == 0)
    {
        return wld2(a);
    }
    uint3 r = wld3(a);
    return uint2(funnel(r.x, r.y, 16u), funnel(r.y, r.z, 16u));
}

uint4 wload16_a2(uint addr)
{
    uint a = addr & ~3u;
    uint4 r = wld4(a);
    if ((addr & 2u) == 0)
    {
        return r;
    }
    uint e = wld(a + 16u);
    return uint4(funnel(r.x, r.y, 16u), funnel(r.y, r.z, 16u), funnel(r.z, r.w, 16u), funnel(r.w, e, 16u));
}

float wload_half_a2(uint addr)
{
    uint w = wld(addr & ~3u);
    return (addr & 2u) ? half_hi(w) : half_lo(w);
}
