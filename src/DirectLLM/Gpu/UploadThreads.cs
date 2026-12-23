namespace DirectLLM.Gpu;

/// <summary>How many threads copy a prefill layer's experts into staging (the calling one included, at most the CPU
/// pool's). The two cases want opposite numbers. A page the process touches for the first time costs a page fault of
/// about 1 us of its thread, which only more threads hide. Pages already mapped are bound by DRAM, which the GPU copies
/// out of the staging buffers share, and there more threads are slower. Ryzen 7 5700X, two channels of DDR4, copy queue
/// running beside the memcpy, GB/s (GpuBench, 2026-12-23):
/// <code>
/// threads        1     2     4     6     8    12    16
/// first touch   3.1   5.2   8.5  10.3  10.7  10.8   8.6
/// mapped       11.8  11.8  11.5  11.3  11.0  10.8  10.6
/// </code></summary>
/// <param name="FirstTouch">Threads when pages are not mapped yet (<see cref="FirstTouchShare"/> of them or more).</param>
/// <param name="Mapped">Threads when the pages are mapped (the RAM arena's always are).</param>
internal readonly record struct UploadThreads(int FirstTouch, int Mapped)
{
    /// <summary>What the debug key's auto takes: the values of the table's machine. A host with more memory channels or
    /// a faster link may want more threads for mapped pages; a value measured per machine would replace this one.</summary>
    public static UploadThreads Auto { get; } = new(12, 2);

    /// <summary>From this share of pages not mapped on, a copy takes <see cref="FirstTouch"/> threads. By the table the
    /// two numbers take equally long at 6-7%; a number in between would copy 2-4% faster around there and no faster
    /// from half on.</summary>
    public const double FirstTouchShare = 0.1;

    /// <summary>The threads for a copy of whose pages the share <paramref name="untouched"/> (0 to 1) is not mapped, on a
    /// pool of <paramref name="pool"/> threads.</summary>
    public int For(double untouched, int pool) =>
        Math.Clamp(untouched >= FirstTouchShare ? FirstTouch : Mapped, 1, pool);
}
