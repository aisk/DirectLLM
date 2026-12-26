// Dense matvec rows with few live registers, for GPUs whose threads have a small register file (MatVecBench.cs).
// The engine's rows (mv_q4_k.hlsl, mv_q8_0.hlsl) load a whole unit of weights and activations before the first dot
// product: about 112 dwords a lane for Q4_K at NR = 4, where an Intel Gen9 thread at SIMD16 has 64. These load 16
// bytes of weights a row and the activations they meet, use them, and go on.
//
// Defines: TPR, NR, RPG as in matvec_main.hlsl; QT = 12 (Q4_K), 14 (Q6_K) or 8 (Q8_0);
//   MODE 0 = the matvec; the others find what costs time and give no product:
//        1 = weight loads only, 2 = weight loads and decoding, 3 = weight and activation loads.
//   HALF 1 = activations stored as fp16, the products of 4 values added in fp16, the rest in fp32
//        (needs SHADER_NATIVE16, profile cs_6_2).
#include "common.hlsl"

#ifndef MODE
#define MODE 0
#endif
#ifndef HALF
#define HALF 0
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

#if HALF
#define VT half4
VT load_x(uint i) { return X.Load<half4>(i * 2u); }
#else
#define VT float4
VT load_x(uint i) { return asfloat(X.Load4(i * 4u)); }
#endif

VT lo4(uint v) { return VT(v & 0xFu, (v >> 8) & 0xFu, (v >> 16) & 0xFu, (v >> 24) & 0xFu); }
VT hi4(uint v) { return VT((v >> 4) & 0xFu, (v >> 12) & 0xFu, (v >> 20) & 0xFu, v >> 28); }
VT s8(uint v) { return VT(int(v << 24) >> 24, int(v << 16) >> 24, int(v << 8) >> 24, int(v) >> 24); }
float sum4(VT v) { return float(v.x + v.y + v.z + v.w); }
uint fold(uint4 v) { return v.x ^ v.y ^ v.z ^ v.w; }

#if QT == 12
void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint j = u & 3u;
        uint xi = b * 256u + 64u * j;
        float slo = 0, shi = 0;
        float dlo[NR], dhi[NR];
        uint r;
        [unroll] for (r = 0; r < NR; r++) { dlo[r] = 0; dhi[r] = 0; }
        [unroll]
        for (uint h = 0; h < 2; h++)
        {
            uint4 q[NR];
            [unroll] for (r = 0; r < NR; r++)
            {
                q[r] = Wsrc.Load4((min(row0 + r, n_out - 1u) * nb + b) * 144u + 16u + 32u * j + 16u * h);
            }
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
#if MODE == 0 || MODE == 3
                VT xl = load_x(xi + 16u * h + 4u * k);
                VT xh = load_x(xi + 32u + 16u * h + 4u * k);
                slo += sum4(xl);
                shi += sum4(xh);
#endif
#if MODE == 0
                [unroll] for (r = 0; r < NR; r++)
                {
                    dlo[r] += float(dot(lo4(q[r][k]), xl));
                    dhi[r] += float(dot(hi4(q[r][k]), xh));
                }
#elif MODE == 2
                [unroll] for (r = 0; r < NR; r++)
                {
                    dlo[r] += sum4(lo4(q[r][k]));
                    dhi[r] += sum4(hi4(q[r][k]));
                }
#endif
            }
#if MODE == 1 || MODE == 3
            [unroll] for (r = 0; r < NR; r++) dlo[r] += float(fold(q[r]) & 0xFFu);
#endif
        }
        [unroll]
        for (r = 0; r < NR; r++)
        {
            uint4 hd = Wsrc.Load4((min(row0 + r, n_out - 1u) * nb + b) * 144u);
#if MODE == 1 || MODE == 3
            acc[r] += dlo[r] + float(fold(hd) & 0xFFu) + slo + shi;
#else
            float sc0, m0, sc1, m1;
            scale_min_k4(2u * j, hd.yzw, sc0, m0);
            scale_min_k4(2u * j + 1u, hd.yzw, sc1, m1);
            acc[r] += half_lo(hd.x) * (sc0 * dlo[r] + sc1 * dhi[r]) - half_hi(hd.x) * (m0 * slo + m1 * shi);
#endif
        }
    }
#if MODE == 1 || MODE == 2
    acc[0] += float(X.Load(0) & 1u); // keeps the binding
#endif
}
#elif QT == 8
void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 32u;
    for (uint b = lane; b < nb; b += TPR)
    {
        float s[NR], d[NR];
        uint r;
        [unroll] for (r = 0; r < NR; r++) s[r] = 0;
        [unroll]
        for (uint h = 0; h < 2; h++)
        {
            uint4 q[NR];
            [unroll] for (r = 0; r < NR; r++)
            {
                // Blocks of 34 bytes: the scale, then 32 values, read in dwords and shifted by 0 or 16 bits.
                uint base = (min(row0 + r, n_out - 1u) * nb + b) * 34u;
                uint a = ((base + 2u) & ~3u) + 16u * h;
                uint sh = (~base & 2u) * 8u;
                uint4 v = Wsrc.Load4(a);
                uint e = Wsrc.Load(a + 16u);
                q[r] = uint4((v.x >> sh) | ((v.y << 1u) << (31u - sh)), (v.y >> sh) | ((v.z << 1u) << (31u - sh)),
                             (v.z >> sh) | ((v.w << 1u) << (31u - sh)), (v.w >> sh) | ((e << 1u) << (31u - sh)));
            }
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
#if MODE == 0 || MODE == 3
                VT xv = load_x(b * 32u + 16u * h + 4u * k);
#endif
                [unroll] for (r = 0; r < NR; r++)
                {
#if MODE == 0
                    s[r] += float(dot(s8(q[r][k]), xv));
#elif MODE == 1
                    s[r] += float(q[r][k] & 0xFFu);
#elif MODE == 2
                    s[r] += sum4(s8(q[r][k]));
#else
                    s[r] += float(q[r][k] & 0xFFu) + sum4(xv);
#endif
                }
            }
        }
        [unroll]
        for (r = 0; r < NR; r++)
        {
            uint base2 = (min(row0 + r, n_out - 1u) * nb + b) * 34u;
            uint w = Wsrc.Load(base2 & ~3u);
            d[r] = (base2 & 2u) ? half_hi(w) : half_lo(w);
            acc[r] += d[r] * s[r];
        }
    }
#if MODE == 1 || MODE == 2
    acc[0] += float(X.Load(0) & 1u); // keeps the binding
#endif
}
#elif QT == 14
// 16 bytes at a 2-byte aligned address.
uint4 load16u(ByteAddressBuffer B, uint addr)
{
    uint a = addr & ~3u;
    uint sh = (addr & 2u) * 8u;
    uint4 v = B.Load4(a);
    uint e = B.Load(a + 16u);
    return uint4((v.x >> sh) | ((v.y << 1u) << (31u - sh)), (v.y >> sh) | ((v.z << 1u) << (31u - sh)),
                 (v.z >> sh) | ((v.w << 1u) << (31u - sh)), (v.w >> sh) | ((e << 1u) << (31u - sh)));
}

void rows_partial_b(ByteAddressBuffer Wsrc, uint row0, uint lane, inout float acc[NR])
{
    uint nb = n_in / 256u;
    uint units = nb * 4u;
    for (uint u = lane; u < units; u += TPR)
    {
        uint b = u >> 2;
        uint n = (u >> 1) & 1u;
        uint lh = u & 1u;
        uint xi = b * 256u + 128u * n + 16u * lh;
        uint r;
        // Part 0: the low 4 bits of values 0..15 and 64..79 (one dword's two nibbles), part 1: 32..47 and 96..111. The
        // high 2 bits of all four share 16 bytes, loaded for each part.
        [unroll]
        for (uint part = 0; part < 2; part++)
        {
            uint4 q[NR], hb[NR];
            float dl[NR], dh[NR];
            [unroll] for (r = 0; r < NR; r++)
            {
                uint base = (min(row0 + r, n_out - 1u) * nb + b) * 210u;
                q[r] = load16u(Wsrc, base + 64u * n + 32u * part + 16u * lh);
                hb[r] = load16u(Wsrc, base + 128u + 32u * n + 16u * lh) >> (2u * part);
                dl[r] = 0;
                dh[r] = 0;
            }
            [unroll]
            for (uint k = 0; k < 4; k++)
            {
#if MODE == 0 || MODE == 3
                VT xl = load_x(xi + 32u * part + 4u * k);
                VT xh = load_x(xi + 64u + 32u * part + 4u * k);
#endif
                [unroll] for (r = 0; r < NR; r++)
                {
#if MODE == 1
                    dl[r] += float((q[r][k] ^ hb[r][k]) & 0xFFu);
#elif MODE == 3
                    dl[r] += float((q[r][k] ^ hb[r][k]) & 0xFFu) + sum4(xl);
                    dh[r] += sum4(xh);
#else
                    uint ql = (q[r][k] & 0x0F0F0F0Fu) | ((hb[r][k] & 0x03030303u) << 4);
                    uint qh = ((q[r][k] >> 4) & 0x0F0F0F0Fu) | (((hb[r][k] >> 4) & 0x03030303u) << 4);
                    VT vl = VT(ql & 0xFFu, (ql >> 8) & 0xFFu, (ql >> 16) & 0xFFu, ql >> 24) - (VT)32;
                    VT vh = VT(qh & 0xFFu, (qh >> 8) & 0xFFu, (qh >> 16) & 0xFFu, qh >> 24) - (VT)32;
#if MODE == 0
                    dl[r] += float(dot(vl, xl));
                    dh[r] += float(dot(vh, xh));
#else
                    dl[r] += sum4(vl);
                    dh[r] += sum4(vh);
#endif
#endif
                }
            }
            [unroll]
            for (r = 0; r < NR; r++)
            {
                uint base2 = (min(row0 + r, n_out - 1u) * nb + b) * 210u;
                // Scale bytes lh + 2 * part (values 32 * part) and lh + 2 * part + 4 of the 8 of this half; the scale d.
                uint sa = base2 + 192u + 8u * n + 2u * part;
                uint w0 = Wsrc.Load(sa & ~3u) >> ((sa & 2u) * 8u + 8u * lh);
                uint w1 = Wsrc.Load((sa + 4u) & ~3u) >> ((sa & 2u) * 8u + 8u * lh);
                uint wd = Wsrc.Load((base2 + 208u) & ~3u);
                float d = (base2 & 2u) ? half_hi(wd) : half_lo(wd);
                acc[r] += d * (float(int(w0 << 24) >> 24) * dl[r] + float(int(w1 << 24) >> 24) * dh[r]);
            }
        }
    }
#if MODE == 1 || MODE == 2
    acc[0] += float(X.Load(0) & 1u); // keeps the binding
#endif
}
#else
#error QT must be 12 (Q4_K), 14 (Q6_K) or 8 (Q8_0)
#endif

#include "matvec_main.hlsl"
