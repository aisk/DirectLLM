using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using DirectLLM.Tokenizer;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Qwen3.5-0.8B with every layer on the GPU: the session's handling of the recurrent state in VRAM
/// (<see cref="SessionTests"/>: checkpoints, rewinds, cancelled prefill), the plan's per-layer state, and
/// device loss.</summary>
[Collection("gpu")]
[Trait("Category", "Gpu")]
[Trait("Category", "Model")]
public class Qwen35GpuModelTests(Qwen35GpuFixture fixture, ITestOutputHelper output)
    : SessionTests(fixture, output), IClassFixture<Qwen35GpuFixture>
{
    /// <summary>The plan reserves KV only for the full-attention layers and the recurrent state with its
    /// checkpoints for the Gated DeltaNet layers.</summary>
    [SkippableFact]
    public void PlanReservesKvOnlyForAttentionLayers()
    {
        Fixture.Require();
        // Fixed memory figures: with the live probe, another process holding VRAM leaves room for fewer layers.
        using var vram = new FixedVram();
        PlacementPlan plan = Engine.Plan(TestModels.Qwen35_08B,
            new EngineOptions { Context = 4096, Device = ComputeDevice.Gpu, Log = _ => { } }).Plan;
        using var f = Gguf.GgufFile.Open(TestModels.Qwen35_08B);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        LinearAttentionConfig lc = c.Linear!;
        int recurrent = lc.RecurrentLayers.Count(r => r);
        ulong kv = (ulong)(c.LayerCount - recurrent) * 2UL * 4096 * (ulong)c.KvDim * 2;
        ulong state = (ulong)recurrent * (ulong)(lc.ConvStateFloats + lc.StateFloats) * 4 *
                      (ulong)Model.CheckpointRing<Gpu.GpuBuffer>.StateCopies; // live + checkpoints + speculation slots
        Output.WriteLine(plan.ToString());
        Assert.Equal(c.LayerCount, plan.GpuLayers);
        Assert.Equal(kv + state, plan.KvBytes);
    }

    /// <summary>A session's VRAM state is allocated whole when it is created, checkpoint buffers included: it is
    /// what the plan reserves per session (the KV budget check covers it), and it does not grow as checkpoints are
    /// taken.</summary>
    [SkippableFact]
    public void SessionStateIncludesTheCheckpointsFromTheStart()
    {
        Engine engine = Fixture.Require();
        using Session s = engine.CreateSession();
        long created = s.Kv.Bytes;
        Assert.Equal((long)engine.Placement!.KvBytes, created);
        s.Sync(engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog. ", 15))), out _);
        Assert.Equal(created, s.Kv.Bytes);
    }

    private static GpuDevice Device(Engine engine) => engine.Model.Owned.OfType<GpuBackend>().First().Device;

    /// <summary>GPU work discarded instead of submitted never ran: a discarded restore is recorded again before the
    /// next pass, a discarded snapshot is forgotten (the session goes back to an older checkpoint before its next
    /// forward pass), and both continue with the logits of a fresh run.</summary>
    [SkippableFact]
    public void DiscardedWorkRollsTheRecurrentStateBack()
    {
        Engine engine = Fixture.Require();
        List<int> tokens = engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The quick brown fox jumps over the lazy dog. ", 15)));
        Assert.True(tokens.Count > 100);
        List<int> a = tokens.Take(90).ToList(), b = tokens.Take(100).ToList();
        using Session fresh = engine.CreateSession();
        float[] expected = fresh.Sync(b, out _);
        float Diff(float[] x) => x.Zip(expected).Max(p => MathF.Abs(p.First - p.Second));
        GpuDevice device = Device(engine);
        var state = (GpuDeltaNetStateLayer)fresh.Kv[0];

        // A restore to the checkpoint at 64 (the end of the first chunk) whose copy is discarded.
        using (Session s = engine.CreateSession())
        {
            s.Sync(a, out _);
            var st = (GpuDeltaNetStateLayer)s.Kv[0];
            Assert.Contains(64, st.CheckpointPositions);
            s.Kv.Truncate(64);
            device.DiscardPendingWork();
            Assert.True(st.LiveStateLost);
            Assert.True(s.Kv.HoldsLength);
            float[] got = s.Eval(b.Skip(64).ToArray());
            Assert.False(st.LiveStateLost);
            Assert.True(Diff(got) < 1e-3f, $"max diff {Diff(got)}");
        }

        // An update of the live state and a snapshot at the session's end, both discarded: the session resumes from
        // the checkpoint before (4 tokens before the end of a's prompt).
        using (Session s = engine.CreateSession())
        {
            s.Sync(a, out _);
            var st = (GpuDeltaNetStateLayer)s.Kv[0];
            Assert.Contains(a.Count, st.CheckpointPositions);
            st.BeginUpdate();
            st.Checkpoint();
            device.DiscardPendingWork();
            Assert.True(st.LiveStateLost);
            Assert.DoesNotContain(a.Count, st.CheckpointPositions);
            Assert.False(s.Kv.HoldsLength);
            float[] got = s.Sync(b, out int reused);
            Assert.Equal(a.Count - Session.RecurrentCheckpointTail, reused);
            Assert.True(Diff(got) < 1e-3f, $"max diff {Diff(got)}");
        }
        Assert.False(state.LiveStateLost); // discards only touch the state their work wrote
    }

    /// <summary>A partial offload (GPU prefix with DeltaNet and attention layers, CPU suffix) generates like the
    /// full GPU model: the same greedy tokens for a short answer.</summary>
    [SkippableFact]
    public void PartialOffloadAgreesWithFullGpu()
    {
        Engine full = Fixture.Require();
        // Fixed memory figures: the forced 10 layers did not fit the VRAM another process's model left free.
        using var vram = new FixedVram();
        using Engine partial = Engine.Load(TestModels.Qwen35_08B,
            new EngineOptions { Context = 512, Device = ComputeDevice.Gpu, Log = _ => { }, Tuning = new TuningOptions { GpuLayers = 10, PrefillBatch = 64 } });
        Assert.Equal(10, partial.Placement!.GpuLayers);
        string Answer(Engine e)
        {
            using Session s = e.CreateSession();
            IReadOnlyList<int> prompt = s.BuildChatPrompt([ChatMessage.User("List the first five prime numbers.")], ReasoningEffort.Off);
            return string.Concat(s.Generate(prompt, SamplingOptions.Greedy,
                new GenerationOptions { MaxTokens = 16, RenderSpecial = false }).Select(p => p.Text));
        }
        string a = Answer(full), b = Answer(partial);
        Output.WriteLine($"full: {a}\npartial: {b}");
        Assert.Contains("2", b);
        Assert.Equal(a[..Math.Min(8, a.Length)], b[..Math.Min(8, b.Length)]);
    }

    /// <summary>After device loss the sessions are reset (the VRAM state is gone) and the rebuilt model gives the
    /// same logits.</summary>
    [SkippableFact]
    public void DeviceLossResetsTheRecurrentState()
    {
        Fixture.Require();
        // Fixed memory figures, so the rebuild places the layers as the first build did. With the live probe and a
        // card held by another process's model, the rebuild saw less free VRAM (the lost device's memory was not
        // all back yet) and put 10 layers on the GPU instead of 14: other numerics, logits 0.2 apart.
        using var vram = new FixedVram();
        using Engine engine = Engine.Load(TestModels.Qwen35_08B,
            new EngineOptions { Context = 256, Device = ComputeDevice.Gpu, Log = _ => { }, Tuning = new TuningOptions { PrefillBatch = 32 } });
        using Session s = engine.CreateSession();
        List<int> prompt = engine.Tokenizer.Encode(string.Concat(Enumerable.Repeat("The capital of France is Paris. ", 6)));
        float[] before = s.Sync(prompt, out _);
        string placed = engine.DeviceSummary;
        Assert.True(engine.SimulateDeviceLoss());
        Assert.Throws<DeviceRemovedException>(() => s.Sync([.. prompt, 12095], out _));
        Assert.Empty(s.Tokens);
        float[] after = s.Sync(prompt, out int reused);
        Assert.Equal(0, reused);
        Assert.Equal(ComputeDevice.Gpu, engine.Backend);
        Output.WriteLine($"before: {placed}\nafter:  {engine.DeviceSummary}");
        Assert.Equal(placed, engine.DeviceSummary);
        float diff = before.Zip(after).Max(p => MathF.Abs(p.First - p.Second));
        Output.WriteLine($"max |logit diff| before/after recovery: {diff}");
        Assert.True(diff < 1e-3f, $"{diff}");
    }
}
