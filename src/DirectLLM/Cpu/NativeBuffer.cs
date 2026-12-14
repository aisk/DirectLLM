using System.Runtime.InteropServices;

namespace DirectLLM.Cpu;

/// <summary>A 64-byte aligned native buffer that can grow. Not thread-safe.</summary>
internal sealed unsafe class NativeBuffer : IDisposable
{
    private void* _ptr;

    public long Bytes { get; private set; }

    public NativeBuffer(long bytes = 0)
    {
        if (bytes > 0)
        {
            EnsureCapacity(bytes);
        }
    }

    public byte* Pointer => (byte*)_ptr;

    public float* Floats => (float*)_ptr;

    /// <summary>Ensures at least <paramref name="bytes"/>; contents are not preserved on growth.</summary>
    public byte* EnsureCapacity(long bytes)
    {
        if (bytes > Bytes)
        {
            if (_ptr != null)
            {
                NativeMemory.AlignedFree(_ptr);
            }
            _ptr = NativeMemory.AlignedAlloc((nuint)bytes, 64);
            Bytes = bytes;
        }
        return (byte*)_ptr;
    }

    public void Clear() => NativeMemory.Clear(_ptr, (nuint)Bytes);

    public void Dispose()
    {
        if (_ptr != null)
        {
            NativeMemory.AlignedFree(_ptr);
            _ptr = null;
            Bytes = 0;
        }
    }
}
