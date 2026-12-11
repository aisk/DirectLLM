using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime.Memory;

/// <summary>The VRAM the sessions' KV caches grow into: the plan sizes the expert cache for KV of
/// <see cref="KvCache.InitialPositions"/> per session and lends it the rest, so a KV cache that grows takes expert-cache
/// pages through the governor (<see cref="MemoryGovernor.Release"/>) and gives them back when a session shrinks
/// (<see cref="MemoryGovernor.GrowBack"/>). <see cref="GpuBackend.KvShareBytes"/> is the bound both sides keep to.</summary>
internal sealed class KvMemory(MemoryGovernor governor, GpuBackend gpu) : IKvReclaim
{
    public ulong Reclaim(ulong bytes, string reason)
    {
        ulong released = governor.Release(bytes, reason);
        if (released > 0)
        {
            // The pages are released once the GPU is done with them; wait for that, so the DXGI budget the next
            // allocation is checked against no longer counts them.
            gpu.Device.Flush("kv growth");
        }
        return released;
    }

    public void Returned(ulong bytes)
    {
        // The old storage goes when the copies that read it are done.
        gpu.Device.Flush("kv shrink");
        governor.GrowBack($"a KV cache gave back {bytes >> 20} MiB");
    }
}
