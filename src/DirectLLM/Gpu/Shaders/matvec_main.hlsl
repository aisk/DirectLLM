// Shared driver for matvec kernels: y[row] = sum_i W[row, i] * x[i].
//
// The including file defines
//   void rows_partial_b(ByteAddressBuffer W, uint row0, uint lane, inout float acc[NR])
// which adds lane's share of the dot products of rows row0 .. row0+NR-1
// (lane strides over the rows' work units by TPR). Rows past n_out must be
// skipped by the caller-provided function (check row0 + r < n_out). Each
// thread handles NR rows so that every activation it loads is reused NR
// times from registers.
//
// Defines:
//   TPR       threads per row group (power of two). 1 = one thread per row group.
//   NR        rows per thread (row group size).
//   RPG       row groups per thread group. Group size = TPR * RPG, rows per
//             thread group = RPG * NR.
//   USE_WAVE  1 = reduce with WaveActiveSum. EXPERIMENTAL, spike only: it
//             assumes wave lanes map to contiguous SV_GroupIndex ranges and
//             TPR is a multiple of the wave size. 0 = groupshared tree (default).
//   ACC       1 = accumulate: y[row] += result (fused residual add).
//   MC        1 = aux activation rows, column-interleaved (matvec_cols.hlsl).
//   WAVE      0 = the driver picks the wave size (default); 8, 16, 32 or 64 = [WaveSize(WAVE)] under cs_6_6. A pin
//             for speed only: without USE_WAVE nothing here depends on the wave size.
//
// Constants: n_in, n_out, groups_x (rows are spread over a 2-D grid because a
// dimension is limited to 65535 groups), aux (kernel specific).
// Bindings: t0 = W, t1 = x (fp32), u0 = y (fp32).

#ifndef TPR
#define TPR 64
#endif
#ifndef NR
#define NR 1
#endif
#ifndef RPG
#define RPG 1
#endif
#ifndef USE_WAVE
#define USE_WAVE 0
#endif
#ifndef ACC
#define ACC 0
#endif
#ifndef WAVE
#define WAVE 0
#endif
#if WAVE != 0 && WAVE != 8 && WAVE != 16 && WAVE != 32 && WAVE != 64
#error WAVE must be 0, 8, 16, 32 or 64
#endif
#define GROUP_SIZE (TPR * RPG)
// Hooks for matvec_expert.hlsl: YB = byte offset of the output row block,
// MATVEC_PROLOGUE(gid) runs first in main (selects the expert slot).
#ifndef YB
#define YB 0u
#endif
#ifndef MATVEC_ACTIVE
#define MATVEC_ACTIVE true
#endif
// MATVEC_ROWS(row0, lane, acc): the row code (rows_partial_b(W, ...) unless the
// includer picks the weight buffer itself).
#ifndef MATVEC_ROWS
#define MATVEC_ROWS(row0, lane, acc) rows_partial_b(W, row0, lane, acc)
#endif
#ifndef MATVEC_PROLOGUE
#define MATVEC_PROLOGUE(gid)
#endif

#if NR > TPR && TPR > 1
#error NR must not exceed TPR (the final store uses one lane per row)
#endif
#if (TPR & (TPR - 1)) != 0
#error TPR must be a power of two
#endif

void store_row(uint row, float v)
{
#if ACC
    v += asfloat(Y.Load(YB + row * 4u));
#endif
    Y.Store(YB + row * 4u, asuint(v));
}

#if TPR > 1
// Tree: one slot per thread. Wave: one slot per wave (sized for the worst case).
groupshared float partial[NR][GROUP_SIZE];
// First-stage partial sums per row (see the reduction in main).
#define RSPLIT ((TPR / NR) < 8 ? (TPR / NR) : 8)
#if (TPR % RSPLIT) != 0
#error TPR must be divisible by RSPLIT (min(TPR / NR, 8)): the first reduction stage splits each row's lanes evenly
#endif
groupshared float stage[NR][RPG * RSPLIT];
#endif

#if WAVE > 0
[WaveSize(WAVE)]
#endif
[numthreads(GROUP_SIZE, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex)
{
    MATVEC_PROLOGUE(gid);
    uint local_group = gi / TPR;
    uint lane = gi % TPR;
    uint g = gid.y * groups_x + gid.x;
#if MC
    // Column-interleaved groups (matvec_cols.hlsl): column g % aux, row group g / aux.
    uint col = g % aux;
    g /= aux;
    g_xb = col * n_in * 4u;
    g_yb = col * n_out * 4u;
#endif
    uint row0 = (g * RPG + local_group) * NR;
    float acc[NR];
    [unroll] for (uint r = 0; r < NR; r++) acc[r] = 0;
    if (row0 < n_out && MATVEC_ACTIVE)
    {
        MATVEC_ROWS(row0, lane, acc);
    }

#if TPR == 1
    [unroll] for (uint r1 = 0; r1 < NR; r1++)
    {
        if (row0 + r1 < n_out)
        {
            store_row(row0 + r1, acc[r1]);
        }
    }
#elif USE_WAVE
    uint lanes = WaveGetLaneCount();
    [unroll] for (uint r2 = 0; r2 < NR; r2++)
    {
        float s = WaveActiveSum(acc[r2]);
        if (WaveIsFirstLane())
        {
            partial[r2][gi / lanes] = s;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < NR && row0 + lane < n_out)
    {
        uint first = (local_group * TPR) / lanes;
        uint count = TPR / lanes;
        float total = 0;
        for (uint w = 0; w < count; w++)
        {
            total += partial[lane][first + w];
        }
        store_row(row0 + lane, total);
    }
#else
    // Two-stage reduction (2 barriers instead of log2(TPR)): RSPLIT lanes per
    // row each add TPR / RSPLIT partials (interleaved, so neighbouring lanes
    // read neighbouring words), then one lane per row adds those.
    [unroll] for (uint r3 = 0; r3 < NR; r3++) partial[r3][gi] = acc[r3];
    GroupMemoryBarrierWithGroupSync();
    uint gbase = local_group * TPR;
    if (lane < NR * RSPLIT)
    {
        uint rr = lane / RSPLIT;
        uint ss = lane % RSPLIT;
        float t = 0;
        [unroll]
        for (uint i = 0; i < TPR / RSPLIT; i++)
        {
            t += partial[rr][gbase + i * RSPLIT + ss];
        }
        stage[rr][local_group * RSPLIT + ss] = t;
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane < NR && row0 + lane < n_out)
    {
        float total = 0;
        [unroll]
        for (uint s2 = 0; s2 < RSPLIT; s2++)
        {
            total += stage[lane][local_group * RSPLIT + s2];
        }
        store_row(row0 + lane, total);
    }
#endif
}
