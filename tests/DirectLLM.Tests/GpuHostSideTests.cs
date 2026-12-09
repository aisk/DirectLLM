using DirectLLM.Gpu;

namespace DirectLLM.Tests;

/// <summary>GPU host-side logic that needs no device: shader binding parsing (constant packing, comments,
/// preprocessor conditionals), attention slicing under the work budget, and the arena chunking simulation.</summary>
public class GpuHostSideTests
{
    [Fact]
    public void BindingParserPacksConstantsAndIgnoresComments()
    {
        const string source = """
            // ByteAddressBuffer Gone : register(t9);
            /* RWByteAddressBuffer Gone2 : register(u7);
               cbuffer Fake : register(b0) { uint x; }; */
            cbuffer Constants : register(b0)
            {
                uint a;      // dword 0
                float2 b;    // 1-2
                float3 c;    // would straddle: 4-6
                uint d[2];   /* arrays start a register: 8, 12 */
                uint e, f;   // 13, 14
            };
            ByteAddressBuffer A : register(t0);
            ByteAddressBuffer B : register( t2 );
            RWByteAddressBuffer C : register(u1);
            """;
        (int constants, int srvs, int uavs) = ShaderCompiler.ParseBindings(source);
        Assert.Equal(15, constants);
        Assert.Equal(3, srvs);
        Assert.Equal(2, uavs);
    }

    [Fact]
    public void BindingParserFollowsPreprocessorConditionals()
    {
        const string source = """
            cbuffer Constants : register(b0)
            {
                uint a;
            #if EXTRA
                uint4 more;
            #endif
            };
            ByteAddressBuffer A : register(t0);
            #if EXTRA
            ByteAddressBuffer E : register(t3);
            #endif
            RWByteAddressBuffer O : register(u0);
            [numthreads(1, 1, 1)] void main() { O.Store(0, A.Load(0) + a); }
            """;
        string? off = ShaderCompiler.Preprocess(source, new Dictionary<string, string> { ["EXTRA"] = "0" });
        string? on = ShaderCompiler.Preprocess(source, new Dictionary<string, string> { ["EXTRA"] = "1" });
        Assert.NotNull(off);
        Assert.NotNull(on);
        Assert.Equal((1, 1, 1), ShaderCompiler.ParseBindings(off!));
        Assert.Equal((8, 4, 1), ShaderCompiler.ParseBindings(on!));
    }

    [Fact]
    public void AttentionSlicesStayWithinBudget()
    {
        // 2048-token prefill at the end of a 32K context, 32 heads: far over one budget.
        int n = 2048, pos0 = 30720, heads = 32;
        long budget = GpuKernels.DefaultAttentionWorkBudget;
        var slices = GpuKernels.AttentionSlices(n, pos0, heads, budget).ToList();
        Assert.True(slices.Count > 1);
        int next = 0;
        foreach ((int t0, int count) in slices)
        {
            Assert.Equal(next, t0);
            long work = 0;
            for (int t = t0; t < t0 + count; t++)
            {
                work += (long)(pos0 + t + 1) * heads;
            }
            Assert.True(count == 1 || work <= budget, $"slice {t0}+{count}: {work}");
            next = t0 + count;
        }
        Assert.Equal(n, next);
        // Ordinary prefill stays one pass.
        Assert.Single(GpuKernels.AttentionSlices(256, 0, 32, budget));
        // A budget smaller than one token still makes progress.
        Assert.Equal(5, GpuKernels.AttentionSlices(5, 100, 8, 1).Count());
    }

    [Fact]
    public void ArenaSimulationCountsChunkTailsAndDedicatedBuffers()
    {
        const ulong chunk = 1UL << 20;
        // 600 KiB + 600 KiB do not share a 1 MiB chunk: the first chunk's tail is wasted.
        ulong[] requests = [600 << 10, 600 << 10, 3UL << 20, 100 << 10];
        ulong sum = requests.Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));
        ulong simulated = GpuArena.Simulate(requests, chunk);
        Assert.True(simulated > (ulong)(600 << 10) * 2 + (3UL << 20), $"{simulated}");
        // A single chunk sized for everything would have needed only the footprint sum.
        Assert.True(simulated >= sum - 4 * GpuArena.Alignment, $"{simulated} vs {sum}");
    }
}
