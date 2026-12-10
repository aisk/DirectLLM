// Helpers of the low-bit weight types (Q2_K, Q3_K, IQ*, MXFP4), shared by their matvec rows (mv_*.hlsl) and the
// GEMM dequantization (gemm_body.hlsl). Kept out of common.hlsl: the other kernels do not declare them.
#ifndef QUANT_LOWBIT_HLSL
#define QUANT_LOWBIT_HLSL

// kvalues_iq4nl (IQ4_NL, IQ4_XS) and kvalues_mxfp4 (E2M1 doubled).
static const float kvalues_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };
static const float kvalues_mxfp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

// Table values of the 4 low or high nibbles of a dword.
float4 iq4_lo(uint v) { return float4(kvalues_iq4nl[v & 0xFu], kvalues_iq4nl[(v >> 8) & 0xFu], kvalues_iq4nl[(v >> 16) & 0xFu], kvalues_iq4nl[(v >> 24) & 0xFu]); }
float4 iq4_hi(uint v) { return iq4_lo(v >> 4); }
float4 fp4_lo(uint v) { return float4(kvalues_mxfp4[v & 0xFu], kvalues_mxfp4[(v >> 8) & 0xFu], kvalues_mxfp4[(v >> 16) & 0xFu], kvalues_mxfp4[(v >> 24) & 0xFu]); }
float4 fp4_hi(uint v) { return fp4_lo(v >> 4); }

// ggml_e8m0_to_fp32_half: 2^(e - 128).
float e8m0_half(uint e) { return asfloat(e < 2u ? 0x00200000u << e : (e - 1u) << 23); }

// ksigns_iq2xs: 7 stored sign bits, bit 7 makes the parity even.
uint ksigns(uint i) { return i | ((countbits(i) & 1u) << 7); }

// Bits shift .. shift+3 of v as 0/1 floats.
float4 bits4(uint v, uint shift) { return float4((v >> shift) & 1u, (v >> (shift + 1u)) & 1u, (v >> (shift + 2u)) & 1u, (v >> (shift + 3u)) & 1u); }

// 4 unsigned magnitudes (bytes of g) times x, element i negated where bit i of s is set.
float dot_signed4(uint g, uint s, float4 x)
{
    uint4 m = (uint4(s, s >> 1, s >> 2, s >> 3) & 1u) << 31;
    return dot(u8x4(g), asfloat(asuint(x) ^ m));
}

// The same as values: 4 magnitudes, negated where bit i of s is set.
float4 signed4(uint g, uint s)
{
    uint4 m = (uint4(s, s >> 1, s >> 2, s >> 3) & 1u) << 31;
    return asfloat(asuint(u8x4(g)) ^ m);
}

// Q3_K's 6-bit scale j (0..15) minus 32 from the 12 packed bytes (a0, a1, tmp).
float scale_q3k(uint j, uint a0, uint a1, uint tmp)
{
    uint i = j & 3u;
    uint w = (j & 4u) ? a1 : a0;
    uint lo = (w >> (8u * i + (j >= 8u ? 4u : 0u))) & 0xFu;
    uint hi = (tmp >> (8u * i + 2u * (j >> 2))) & 3u;
    return float(int(lo | (hi << 4)) - 32);
}

#endif
