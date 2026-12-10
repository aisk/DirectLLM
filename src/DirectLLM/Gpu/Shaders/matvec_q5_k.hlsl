// Q5_K matvec, GGUF block layout (176 bytes, 4-byte aligned):
// {half d; half dmin; u8 scales[12]; u8 qh[32]; u8 qs[128]} per 256 elements.
// Work unit = one 64-element group j of a block (32 qs bytes; low nibbles are
// elements 64j..64j+31 with scale 2j and bit 2j of qh, high nibbles 64j+32..
// with scale 2j+1 and bit 2j+1). The row code is in mv_q5_k.hlsl.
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

#include "mv_q5_k.hlsl"
#include "matvec_main.hlsl"
