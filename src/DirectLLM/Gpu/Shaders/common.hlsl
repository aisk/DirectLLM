// Shared helpers for DirectLLM compute kernels.
// Binding model (see ComputeBinding in GpuDevice.Dispatch.cs): root constants at b0
// (cbuffer Constants, max 16 dwords), raw ByteAddressBuffer root SRVs at
// t0..t17 and RWByteAddressBuffer root UAVs at u0..u3. No bounds checks
// happen in hardware for root descriptors: the C# side validates every
// offset and count before dispatching, and every bound range covers what
// the kernel reads, including the tail padding noted per kernel.

// fp16 halves of a dword.
float half_lo(uint v) { return f16tof32(v & 0xFFFFu); }
float half_hi(uint v) { return f16tof32(v >> 16); }

// bf16 halves of a dword: the upper 16 bits of an fp32 (exact).
float bf16_lo(uint v) { return asfloat(v << 16); }
float bf16_hi(uint v) { return asfloat(v & 0xFFFF0000u); }

// fp32 -> fp16 bits with round-to-nearest-even, like F16C/_cvtss_sh and C#'s
// (Half) cast. The intrinsic f32tof16 truncates on some drivers (measured on
// the RX 6800), which would make the KV cache differ from the CPU path.
uint f32_to_f16(float f)
{
    uint x = asuint(f);
    uint sign = (x >> 16) & 0x8000u;
    uint e = (x >> 23) & 0xFFu;
    uint m = x & 0x7FFFFFu;
    if (e == 0xFFu)
    {
        return sign | 0x7C00u | (m != 0 ? 0x200u : 0u);
    }
    int ee = int(e) - 112; // rebias 127 -> 15
    if (ee >= 31)
    {
        return sign | 0x7C00u;
    }
    if (ee <= 0)
    {
        if (ee < -10)
        {
            return sign;
        }
        uint mm = m | 0x800000u;
        uint shift = uint(14 - ee);
        uint hm = mm >> shift;
        uint rem = mm & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (hm & 1u) != 0))
        {
            hm++;
        }
        return sign | hm;
    }
    uint h = sign | (uint(ee) << 10) | (m >> 13);
    uint r = m & 0x1FFFu;
    if (r > 0x1000u || (r == 0x1000u && (h & 1u) != 0))
    {
        h++; // a carry into the exponent is the correct result
    }
    return h;
}

// Two floats packed as fp16 (round to nearest even), low first.
uint pack_half2(float a, float b) { return f32_to_f16(a) | (f32_to_f16(b) << 16); }

// Round to fp16 (nearest even) and back.
float round_f16(float v) { return f16tof32(f32_to_f16(v)); }

// Signed bytes of a dword, low byte first.
float4 s8x4(uint v)
{
    return float4(int(v << 24) >> 24, int(v << 16) >> 24, int(v << 8) >> 24, int(v) >> 24);
}

// Unsigned nibbles: low nibble of each byte, or high nibble of each byte.
float4 lo_nibbles(uint v) { return float4(v & 0xFu, (v >> 8) & 0xFu, (v >> 16) & 0xFu, (v >> 24) & 0xFu); }
float4 hi_nibbles(uint v) { return float4((v >> 4) & 0xFu, (v >> 12) & 0xFu, (v >> 20) & 0xFu, (v >> 28) & 0xFu); }

// Unsigned bytes of a dword.
float4 u8x4(uint v) { return float4(v & 0xFFu, (v >> 8) & 0xFFu, (v >> 16) & 0xFFu, v >> 24); }

// Byte i (0..11) of a 12-byte array held in three dwords.
uint byte_of3(uint3 s, uint i)
{
    uint w = i < 4 ? s.x : (i < 8 ? s.y : s.z);
    return (w >> ((i & 3u) * 8u)) & 0xFFu;
}

// llama.cpp get_scale_min_k4 over the 12 packed scale bytes of a K-quant block.
void scale_min_k4(uint j, uint3 q, out float sc, out float m)
{
    if (j < 4)
    {
        sc = float(byte_of3(q, j) & 63u);
        m = float(byte_of3(q, j + 4) & 63u);
    }
    else
    {
        sc = float((byte_of3(q, j + 4) & 0xFu) | ((byte_of3(q, j - 4) >> 6) << 4));
        m = float((byte_of3(q, j + 4) >> 4) | ((byte_of3(q, j) >> 6) << 4));
    }
}

// The dword that starts `shift` bits into `lo` (shift is 0 or 16 here:
// 2-byte aligned data such as Q8_0 / Q6_K blocks).
uint funnel(uint lo, uint hi, uint shift)
{
    return shift == 0 ? lo : ((lo >> shift) | (hi << (32u - shift)));
}

// 8 bytes at a 2-byte aligned address (reads up to 2 bytes past them).
uint2 load8_a2(ByteAddressBuffer b, uint addr)
{
    uint a = addr & ~3u;
    if ((addr & 2u) == 0)
    {
        return b.Load2(a);
    }
    uint3 r = b.Load3(a);
    return uint2(funnel(r.x, r.y, 16u), funnel(r.y, r.z, 16u));
}

// 16 bytes at a 2-byte aligned address (reads up to 2 bytes past them).
uint4 load16_a2(ByteAddressBuffer b, uint addr)
{
    uint a = addr & ~3u;
    uint4 r = b.Load4(a);
    if ((addr & 2u) == 0)
    {
        return r;
    }
    uint e = b.Load(a + 16u);
    return uint4(funnel(r.x, r.y, 16u), funnel(r.y, r.z, 16u), funnel(r.z, r.w, 16u), funnel(r.w, e, 16u));
}

// The fp16 value at a 2-byte aligned address.
float load_half_a2(ByteAddressBuffer b, uint addr)
{
    uint w = b.Load(addr & ~3u);
    return (addr & 2u) ? half_hi(w) : half_lo(w);
}

// Dot of 4 weights with 4 consecutive fp32 activations at element index i.
float dot4x(ByteAddressBuffer x, uint i, float4 w)
{
    return dot(w, asfloat(x.Load4(i * 4u)));
}
