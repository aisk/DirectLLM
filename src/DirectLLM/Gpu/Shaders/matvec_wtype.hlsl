// Matvec of the weight types without their own matvec_<type>.hlsl: WTYPE (the ggml type id) picks the row code
// (mv_<type>.hlsl, shared with matvec_expert.hlsl; block layouts are described there).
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
#include "mv_wtype.hlsl"
#include "matvec_main.hlsl"
