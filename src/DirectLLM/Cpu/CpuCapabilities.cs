using System.Runtime.Intrinsics.X86;
using DirectLLM.Runtime;

namespace DirectLLM.Cpu;

/// <summary>Instruction-set requirements of the CPU kernels. VecDot.F32, CpuAttention, Fp16.Load8 and the horizontal
/// sums use AVX2/FMA without a scalar fallback, so a CPU without them must be rejected up front instead of
/// failing with an obscure error mid-inference.</summary>
internal static class CpuCapabilities
{
    /// <summary>True when the CPU kernels can run here.</summary>
    public static bool IsSupported => Avx2.IsSupported && Fma.IsSupported && Avx.IsSupported;

    /// <summary>Throws <see cref="NotSupportedException"/> naming the missing instruction sets.</summary>
    public static void EnsureSupported()
    {
        if (IsSupported)
        {
            return;
        }
        var missing = new List<string>();
        if (!Avx.IsSupported)
        {
            missing.Add("AVX");
        }
        if (!Avx2.IsSupported)
        {
            missing.Add("AVX2");
        }
        if (!Fma.IsSupported)
        {
            missing.Add("FMA");
        }
        throw new UnsupportedModelException(UnsupportedModelReason.Cpu,
            $"The CPU backend needs an x64 CPU with AVX2 and FMA (Intel Haswell / AMD Zen or newer); missing: {string.Join(", ", missing)}");
    }
}
