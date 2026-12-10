// Routed-expert matvec: one matvec per (token, expert) pair, all pairs of a
// batch in one dispatch (SV_GroupID.z = pair - pair0).
//   Y[p][row] = sum_i W_slot(p)[row, i] * X[p / x_div][i]
// The slot of pair p is T[p] (uint): resident experts use the expert id (the
// layer's [expert][gate|up|down] buffer), the slot cache writes its slot
// index; 0xFFFFFFFF = skip the pair (computed elsewhere), its row is zeroed.
// Slot s lives in page s / slots_per_page at byte
// (s % slots_per_page) * slot_stride + w_off. Pages are separate buffers
// (1 GiB each) bound at t0..t15.
//
// Defines: WTYPE (the ggml type id: 2 Q4_0, 8 Q8_0, 12 Q4_K, 13 Q5_K, 14 Q6_K, the others through mv_wtype.hlsl),
// TPR, NR, RPG, ACC as in matvec_main.hlsl.
// Bindings: t0..t15 = W pages, t16 = X fp32 [rows][n_in], t17 = T, u0 = Y fp32 [pairs][n_out].
#include "common.hlsl"

#ifndef NR
#define NR 1
#endif
#ifndef WTYPE
#define WTYPE 12
#endif

cbuffer Constants : register(b0)
{
    uint n_in;
    uint n_out;
    uint groups_x;
    uint aux;
    uint slot_stride;
    uint w_off;
    uint slots_per_page;
    uint x_div;
    uint pair0;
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
ByteAddressBuffer X : register(t16);
ByteAddressBuffer T : register(t17);
RWByteAddressBuffer Y : register(u0);

#include "expert_pages.hlsl"

static uint g_yb;
static bool g_active;

void expert_setup(uint3 gid)
{
    uint p = pair0 + gid.z;
    uint slot = T.Load(p * 4u);
    g_active = slot != 0xFFFFFFFFu;
    select_slot(g_active ? slot : 0u, w_off);
    g_xb = (p / x_div) * n_in * 4u;
    g_yb = p * n_out * 4u;
}

#define MATVEC_PROLOGUE(gid) expert_setup(gid)
#define MATVEC_ACTIVE g_active
#define YB g_yb

// Before the type switch: the include expansion is once per file, textual.
#include "wload.hlsl"
// Also before the switch: otherwise its one textual copy lands inside the Q6_K
// branch and the Q8_0 kernel does not compile.
#include "wload_b.hlsl"

#if WTYPE == 12
#include "mv_q4_k.hlsl"
#elif WTYPE == 13
#include "mv_q5_k.hlsl"
#elif WTYPE == 14
#include "mv_q6_k.hlsl"
#elif WTYPE == 8
#include "mv_q8_0.hlsl"
#elif WTYPE == 2
#include "mv_q4_0.hlsl"
#else
#include "mv_wtype.hlsl"
#endif

// Pick the slot page once per thread (uniform per group) rather than per load:
// a branch around every load keeps the weight loads of several rows from
// being in flight together.
void expert_rows(uint row0, uint lane, inout float acc[NR])
{
    [branch] switch (g_page)
    {
        case 0: rows_partial_b(W0, row0, lane, acc); break;
        case 1: rows_partial_b(W1, row0, lane, acc); break;
        case 2: rows_partial_b(W2, row0, lane, acc); break;
        case 3: rows_partial_b(W3, row0, lane, acc); break;
        case 4: rows_partial_b(W4, row0, lane, acc); break;
        case 5: rows_partial_b(W5, row0, lane, acc); break;
        case 6: rows_partial_b(W6, row0, lane, acc); break;
        case 7: rows_partial_b(W7, row0, lane, acc); break;
        case 8: rows_partial_b(W8, row0, lane, acc); break;
        case 9: rows_partial_b(W9, row0, lane, acc); break;
        case 10: rows_partial_b(W10, row0, lane, acc); break;
        case 11: rows_partial_b(W11, row0, lane, acc); break;
        case 12: rows_partial_b(W12, row0, lane, acc); break;
        case 13: rows_partial_b(W13, row0, lane, acc); break;
        case 14: rows_partial_b(W14, row0, lane, acc); break;
        default: rows_partial_b(W15, row0, lane, acc); break;
    }
}
#define MATVEC_ROWS(row0, lane, acc) expert_rows(row0, lane, acc)

#include "matvec_main.hlsl"
