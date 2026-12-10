// Q6_K matvec, GGUF block layout (210 bytes, 2-byte aligned):
// {u8 ql[128]; u8 qh[64]; i8 scales[16]; half d} per 256 elements.
// Work unit = 64 elements: half n (0/1) of the block and 16 values l0..l0+15
// (l0 = 0 or 16) of each of its four 32-element quarters, which share one
// scale each (scales lh, lh+2, lh+4, lh+6 of that half). Reads up to 2 bytes
// past a block (dword loads of 2-aligned data): tensors need tail padding.
// The row code is in mv_q6_k.hlsl (shared with matvec_expert.hlsl).
#include "common.hlsl"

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

#include "matvec_cols.hlsl"

#include "mv_q6_k.hlsl"
#include "matvec_main.hlsl"
