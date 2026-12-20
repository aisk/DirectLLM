using DirectLLM.Runtime.Memory;

namespace DirectLLM.Gpu;

/// <summary>The VRAM DirectML prefill attention reserves (its shared temporary and mask) as an optional reservation of
/// the memory governor: released, prefill attention runs on the own kernel; restored, a new instance takes the
/// planned reservation again and compiles its shapes on first use. A DirectML failure that disabled the instance
/// stops it for good.</summary>
internal sealed class DmlAttentionReservation(GpuKernels kernels, Func<DmlAttention> create) : IReservation
{
    private bool _released;

    public ulong ReservedBytes => _released ? 0 : kernels.DmlAttention?.AllocatedBytes ?? 0;

    public bool Released => _released;

    public ulong Release()
    {
        if (_released || kernels.DmlAttention is not { } dml)
        {
            return 0;
        }
        ulong bytes = dml.AllocatedBytes;
        if (!dml.Enabled)
        {
            // DirectML failed: the own kernel runs anyway, so its temporaries go for good and nothing is restored.
            kernels.DmlAttention = null;
            dml.Dispose();
            return bytes;
        }
        kernels.DmlAttention = null;
        // Recorded passes keep their operators and buffers until their fence (deferred release).
        dml.Dispose();
        _released = true;
        return bytes;
    }

    public string? Restore()
    {
        if (!_released)
        {
            return null;
        }
        DmlAttention dml = create();
        if (!dml.Enabled)
        {
            string why = dml.DisabledReason ?? "DirectML attention is off";
            dml.Dispose();
            return why;
        }
        kernels.DmlAttention = dml;
        _released = false;
        return null;
    }
}
