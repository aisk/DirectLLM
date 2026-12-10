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

#include "matvec_cols.hlsl"

#include "mv_q8_0.hlsl"
#include "matvec_main.hlsl"
