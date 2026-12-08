// Shared helpers for DirectLLM compute kernels.
// Binding model (see ComputeBinding in GpuDevice.cs): root constants at b0
// (cbuffer Constants, max 16 dwords), raw ByteAddressBuffer root SRVs at
// t0..t3 and RWByteAddressBuffer root UAVs at u0..u3. No bounds checks
// happen in hardware for root descriptors: the C# side validates every
// offset and count before dispatching.

// fp16 halves of a dword.
float half_lo(uint v) { return f16tof32(v & 0xFFFFu); }
float half_hi(uint v) { return f16tof32(v >> 16); }

// Signed bytes of a dword, low byte first.
float4 s8x4(uint v)
{
    return float4(int(v << 24) >> 24, int(v << 16) >> 24, int(v << 8) >> 24, int(v) >> 24);
}

// Unsigned nibbles: low nibble of each byte, or high nibble of each byte.
float4 lo_nibbles(uint v) { return float4(v & 0xFu, (v >> 8) & 0xFu, (v >> 16) & 0xFu, (v >> 24) & 0xFu); }
float4 hi_nibbles(uint v) { return float4((v >> 4) & 0xFu, (v >> 12) & 0xFu, (v >> 20) & 0xFu, (v >> 28) & 0xFu); }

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

// Dot of 4 weights with 4 consecutive fp32 activations at element index i.
float dot4x(ByteAddressBuffer x, uint i, float4 w)
{
    return dot(w, asfloat(x.Load4(i * 4u)));
}
