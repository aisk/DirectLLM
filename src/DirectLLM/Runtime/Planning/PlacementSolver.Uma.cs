namespace DirectLLM.Runtime;

/// <summary>UMA adapters: the RAM pool an integrated GPU plans with and the host view of it.</summary>
internal static partial class PlacementSolver
{
    /// <summary>The smallest RAM pool a UMA plan trusts (<see cref="UmaPool"/>): below it the free RAM says more about
    /// what else runs now than about what the GPU can hold, and the plan takes the DXGI bound instead.</summary>
    public const ulong MinUmaPoolBytes = 1UL << 30;

    /// <summary>Whether <paramref name="hw"/> is planned as a UMA adapter: an integrated GPU whose buffers are system
    /// RAM, with the free RAM known. Not a software adapter (WARP reports UMA, but plans for it are test plans of a
    /// GPU, whose layers the RAM bound would only cut).</summary>
    internal static bool PlansAsUma(HardwareInfo hw) => hw.Uma && hw.Caps?.Software != true && hw.RamAvailable > 0;

    /// <summary>RAM a UMA plan leaves to the system: <see cref="HostReserveBytes"/>, but at most a quarter of the
    /// RAM (at least 1 GiB) so an 8 GB laptop keeps a GPU pool.</summary>
    internal static ulong UmaReserveBytes(HardwareInfo hw) =>
        hw.RamTotal > 0 ? Math.Min(HostReserveBytes, Math.Max(1UL << 30, hw.RamTotal / 4)) : HostReserveBytes;

    /// <summary>On a UMA adapter (integrated GPU) the GPU's buffers are system RAM: the most the plan may put there is
    /// the free RAM minus <see cref="UmaReserveBytes"/>. Null: not planned as UMA (<see cref="PlansAsUma"/>), or the
    /// pool would be below <see cref="MinUmaPoolBytes"/> (<see cref="UmaPoolTooSmall"/>: the plan falls back to the
    /// DXGI bound, with a note). The planner takes the smaller of this and the DXGI bound
    /// (<see cref="HardwareInfo.UsableVram"/>).</summary>
    internal static ulong? UmaPool(HardwareInfo hw)
    {
        if (!PlansAsUma(hw))
        {
            return null;
        }
        ulong reserve = UmaReserveBytes(hw);
        ulong pool = hw.RamAvailable > reserve ? hw.RamAvailable - reserve : 0;
        return pool >= MinUmaPoolBytes ? pool : null;
    }

    /// <summary>A UMA adapter whose RAM pool is below <see cref="MinUmaPoolBytes"/>: planned with the DXGI bound.</summary>
    internal static bool UmaPoolTooSmall(HardwareInfo hw) => PlansAsUma(hw) && UmaPool(hw) is null;

    /// <summary>What the host side of a plan sees of <paramref name="hw"/> once the GPU holds
    /// <paramref name="gpuBytes"/>: on a UMA adapter those bytes come out of the free RAM (one pool for the GPU's
    /// buffers, the host-read weights, the page cache and the prefix cache); elsewhere <paramref name="hw"/>.</summary>
    internal static HardwareInfo HostView(HardwareInfo hw, ulong gpuBytes) =>
        PlansAsUma(hw)
            ? hw with { RamAvailable = hw.RamAvailable > gpuBytes ? hw.RamAvailable - gpuBytes : 0 }
            : hw;
}
