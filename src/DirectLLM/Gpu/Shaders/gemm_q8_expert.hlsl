// Int8 grouped routed-expert GEMM for prefill: gemm_expert.hlsl's tile table and slot pages over activations
// quantized by quant_q8_1.hlsl, with gemm_q8_body.hlsl's integer dot products (cs_6_4).
//   Y[order[s + r]][n] = sum_k W_slot[n, k] * X[order[s + r] / x_div][k]
//
// Defines: WTYPE (2 Q4_0, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, 20 IQ4_NL), BM, BN as in gemm_expert.hlsl.
// Constants: those of gemm_expert.hlsl, then ds_off (byte offset of the block scales in XQ).
// Bindings: t0..t15 = W pages, t16 = XQ, t17 = T, u0 = Y fp32 [pairs][N].
#include "common.hlsl"

#ifndef WTYPE
#define WTYPE 12
#endif
#ifndef BM
#define BM 32
#endif
#ifndef BN
#define BN 64
#endif
#define ACC 0

cbuffer Constants : register(b0)
{
    uint M;
    uint N;
    uint K;
    uint slot_stride;
    uint w_off;
    uint slots_per_page;
    uint x_div;
    uint order_off;
    uint tile0;
    uint ds_off;
};

ByteAddressBuffer W0 : register(t0);
ByteAddressBuffer W1 : register(t1);
ByteAddressBuffer W2 : register(t2);
ByteAddressBuffer W3 : register(t3);
ByteAddressBuffer W4 : register(t4);
ByteAddressBuffer W5 : register(t5);
ByteAddressBuffer W6 : register(t6);
ByteAddressBuffer W7 : register(t7);
ByteAddressBuffer W8 : register(t8);
ByteAddressBuffer W9 : register(t9);
ByteAddressBuffer W10 : register(t10);
ByteAddressBuffer W11 : register(t11);
ByteAddressBuffer W12 : register(t12);
ByteAddressBuffer W13 : register(t13);
ByteAddressBuffer W14 : register(t14);
ByteAddressBuffer W15 : register(t15);
ByteAddressBuffer XQ : register(t16);
ByteAddressBuffer T : register(t17);
RWByteAddressBuffer Y : register(u0);

#include "expert_pages.hlsl"

groupshared uint gs_x[BM];
groupshared uint gs_y[BM];
static uint g_count;

void tile_setup(uint3 gid, uint gi)
{
    uint3 tile = T.Load3((tile0 + gid.y) * 12u);
    select_slot(tile.x, w_off);
    g_count = tile.z;
    if (gi < BM)
    {
        uint p = gi < tile.z ? T.Load(order_off + (tile.y + gi) * 4u) : 0u;
        gs_x[gi] = p / x_div;
        gs_y[gi] = p;
    }
    GroupMemoryBarrierWithGroupSync();
}

#define GEMM_PROLOGUE(gid, gi) tile_setup(gid, gi)
#define GEMM_ROW_VALID(m0, r) ((r) < g_count)
#define GEMM_X_ROW(m0, r) gs_x[r]
#define GEMM_Y_ROW(m0, r) gs_y[r]

#include "gemm_q8_body.hlsl"
