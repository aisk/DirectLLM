using SharpGen.Runtime;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace DirectLLM.Gpu;

// GpuDevice: Video memory queries and the VRAM hog (simulates a smaller card).
public sealed unsafe partial class GpuDevice
{
    // ---------------------------------------------------------------- memory

    /// <summary>Local (VRAM) usage and budget, plus non-local (shared) usage.
    /// Zero on adapters that do not report.</summary>
    public (ulong Usage, ulong Budget, ulong SharedUsage) VideoMemory()
    {
        if (_adapter3 is null)
        {
            return (0, 0, 0);
        }
        try
        {
            QueryVideoMemoryInfo local = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.Local);
            QueryVideoMemoryInfo nonLocal = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.NonLocal);
            return (local.CurrentUsage, local.Budget, nonLocal.CurrentUsage);
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception, "video memory query");
            throw;
        }
    }

    /// <summary>DXGI's view of this process's video memory: budget and usage of the local (VRAM) and non-local
    /// (system memory) segment groups. All zero on adapters that do not report. Usage is accounting: a buffer Windows
    /// demoted to system memory may still count as local (docs/research/adaptive-memory.md 2.1).</summary>
    public VideoMemoryInfo QueryVideoMemory()
    {
        if (_adapter3 is null)
        {
            return default;
        }
        try
        {
            QueryVideoMemoryInfo local = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.Local);
            QueryVideoMemoryInfo nonLocal = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.NonLocal);
            return new VideoMemoryInfo(local.Budget, local.CurrentUsage, nonLocal.Budget, nonLocal.CurrentUsage);
        }
        catch (SharpGenException exception)
        {
            CheckDeviceRemoved(exception, "video memory query");
            throw;
        }
    }

    /// <summary>Has DXGI signal <paramref name="handle"/> whenever this process's video memory budget changes (another
    /// process took or released memory). Returns the registration, to dispose before the device; null when the
    /// adapter does not report budgets.</summary>
    public IDisposable? NotifyBudgetChanges(WaitHandle handle)
    {
        if (_adapter3 is null)
        {
            return null;
        }
        try
        {
            int cookie = _adapter3.RegisterVideoMemoryBudgetChangeNotificationEvent(handle.SafeWaitHandle.DangerousGetHandle());
            return new BudgetRegistration(_adapter3, cookie);
        }
        catch (SharpGenException)
        {
            return null;
        }
    }

    private sealed class BudgetRegistration(IDXGIAdapter3 adapter, int cookie) : IDisposable
    {
        private int _disposed;

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) == 0)
            {
                adapter.UnregisterVideoMemoryBudgetChangeNotification(cookie);
            }
        }
    }

    private string DescribeBudget()
    {
        try
        {
            if (_adapter3 is null)
            {
                return "";
            }
            QueryVideoMemoryInfo local = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.Local);
            QueryVideoMemoryInfo nonLocal = _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.NonLocal);
            return local.Budget == 0 ? "" :
                $" (video memory: {local.CurrentUsage >> 20} MiB of a {local.Budget >> 20} MiB budget, " +
                $"{nonLocal.CurrentUsage >> 20} MiB shared)";
        }
        catch
        {
            return "";
        }
    }

    /// <summary>Occupy <paramref name="bytes"/> of VRAM at maximum residency
    /// priority until disposed, to simulate a smaller card.</summary>
    public HeldVideoMemory HoldVideoMemory(ulong bytes)
    {
        ThrowIfLost();
        const ulong chunk = 1UL << 30;
        var buffers = new List<ID3D12Resource>();
        try
        {
            for (ulong held = 0; held < bytes; held += chunk)
            {
                ID3D12Resource buffer = _device.CreateCommittedResource(new HeapProperties(HeapType.Default),
                    HeapFlags.None, ResourceDescription.Buffer(Math.Min(chunk, bytes - held)), ResourceStates.Common);
                buffer.Name = "vram-hog";
                buffers.Add(buffer);
            }
            if (_device1 is not null && buffers.Count > 0)
            {
                _device1.SetResidencyPriority((uint)buffers.Count, buffers.Cast<ID3D12Pageable>().ToArray(),
                    Enumerable.Repeat(ResidencyPriority.Maximum, buffers.Count).ToArray());
            }
        }
        catch (SharpGenException exception)
        {
            foreach (ID3D12Resource buffer in buffers)
            {
                buffer.Dispose();
            }
            CheckDeviceRemoved(exception, "vram hog");
            throw new OutOfVideoMemoryException($"cannot hold {bytes >> 20} MiB of video memory{DescribeBudget()}",
                exception);
        }
        return new HeldVideoMemory(this, buffers);
    }

    /// <summary>VRAM held by <see cref="HoldVideoMemory"/>.</summary>
    public sealed class HeldVideoMemory : IDisposable
    {
        private readonly GpuDevice _device;
        private readonly List<ID3D12Resource> _buffers;
        private GpuBuffer? _sink;

        internal HeldVideoMemory(GpuDevice device, List<ID3D12Resource> buffers)
        {
            _device = device;
            _buffers = buffers;
        }

        /// <summary>Copies a few bytes out of every held buffer on the GPU and waits, as a running game uses its
        /// memory: Windows makes a buffer resident when work that references it runs, so a buffer it had placed in
        /// system memory comes back into VRAM, pushing out memory of lower priority.</summary>
        public void Touch()
        {
            if (_buffers.Count == 0)
            {
                return;
            }
            _sink ??= _device.CreateBuffer(256UL * (ulong)_buffers.Count, GpuBufferKind.Device, "vram-hog-touch");
            GpuBuffer sink = _sink;
            ulong fence = _device.ExecuteIsolated(list =>
            {
                for (int i = 0; i < _buffers.Count; i++)
                {
                    list.CopyBufferRegion(sink.Resource, 256UL * (ulong)i, _buffers[i], 0, 256);
                }
            }, "vram hog touch");
            _device.Wait(fence);
        }

        public void Dispose()
        {
            _sink?.Dispose();
            _sink = null;
            foreach (ID3D12Resource buffer in _buffers)
            {
                buffer.Dispose();
            }
            _buffers.Clear();
        }
    }
}

/// <summary>DXGI budget and usage of one process (<see cref="GpuDevice.QueryVideoMemory"/>).</summary>
public readonly record struct VideoMemoryInfo(ulong LocalBudget, ulong LocalUsage, ulong NonLocalBudget,
    ulong NonLocalUsage);
