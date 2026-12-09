// Grouped routed-expert GEMM for prefill: each thread-group row tile is one
// (expert slot, up to BM pairs) entry of a tile table, so an expert's weights
// are read once per BM pairs that use it.
//   Y[order[s + r]][n] = sum_k W_slot[n, k] * X[order[s + r] / x_div][k]
// Tile i (SV_GroupID.y + tile0) = T[i * 12 ..]: {slot, start, count} with
// count <= BM; order[] (pair ids, uint) starts at byte order_off of T. Slot
// addressing as in matvec_expert.hlsl (pages t0..t3).
//
// Defines: WTYPE (8, 12, 13, 14), BM, BN, ACC as in gemm.hlsl.
// Bindings: t0..t3 = W pages, t4 = X fp32 [rows][K], t5 = T, u0 = Y fp32 [pairs][N].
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
#ifndef ACC
#define ACC 0
#endif
#define BK 32
#define TM (BM / 16)
#define TN (BN / 16)

#if WTYPE != 8 && WTYPE != 12 && WTYPE != 13 && WTYPE != 14
#error unsupported WTYPE
#endif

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
};

ByteAddressBuffer W0 : register(t0);
ByteAddressBuffer W1 : register(t1);
ByteAddressBuffer W2 : register(t2);
ByteAddressBuffer W3 : register(t3);
ByteAddressBuffer X : register(t4);
ByteAddressBuffer T : register(t5);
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

#include "gemm_body.hlsl"
