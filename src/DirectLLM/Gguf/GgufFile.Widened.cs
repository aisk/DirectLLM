using System.Runtime.InteropServices;

namespace DirectLLM.Gguf;

// GgufFile: small float tensors (norms, conv taps) read as F32 whatever their float type.
internal sealed unsafe partial class GgufFile
{
    private readonly Dictionary<string, nint> _widened = [];

    /// <summary>Whether <see cref="F32Data"/> reads tensors of <paramref name="type"/>: F32, and F16 / BF16, which it
    /// widens exactly.</summary>
    public static bool IsFloatType(GgmlType type) => type is GgmlType.F32 or GgmlType.F16 or GgmlType.BF16;

    /// <summary>The values of the float tensor <paramref name="tensor"/> as F32: the mapping for an F32 tensor, else
    /// a copy widened once (exact for F16 and BF16) and kept until <see cref="Dispose"/>. For small tensors (norms,
    /// conv taps): a matrix keeps its type and its own kernels.</summary>
    public float* F32Data(GgufTensor tensor)
    {
        if (tensor.Type == GgmlType.F32)
        {
            return (float*)TensorData(tensor);
        }
        if (!IsFloatType(tensor.Type))
        {
            throw new NotSupportedException($"{tensor.Name}: type {tensor.Type} is not a float type");
        }
        lock (_widened)
        {
            if (_widened.TryGetValue(tensor.Name, out nint p))
            {
                return (float*)p;
            }
            long n = tensor.ElementCount;
            var dst = (float*)NativeMemory.AlignedAlloc((nuint)(n * sizeof(float)), 64);
            byte* src = TensorData(tensor);
            for (long i = 0; i < n; i += int.MaxValue / 2)
            {
                int count = (int)Math.Min(n - i, int.MaxValue / 2);
                Quant.Dequant.Row(tensor.Type, src + i * 2, dst + i, count);
            }
            _widened[tensor.Name] = (nint)dst;
            return dst;
        }
    }

    private void FreeWidened()
    {
        lock (_widened)
        {
            foreach (nint p in _widened.Values)
            {
                NativeMemory.AlignedFree((void*)p);
            }
            _widened.Clear();
        }
    }
}
