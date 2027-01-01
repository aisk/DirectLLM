using System.Diagnostics;
using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Runtime;
using Xunit.Abstractions;

namespace DirectLLM.Tests;

/// <summary>Muse Glimmer on the CPU: the config, the sliding window, the logit transform, and the two synthetic models
/// (<see cref="SyntheticModels.MuseGlimmer"/>, <see cref="SyntheticModels.MuseGlimmerGrouped"/>) against llama.cpp.</summary>
public class MuseGlimmerTests(ITestOutputHelper output)
{
    private const string Arch = "muse-glimmer";

    // ------------------------------------------------------------------ config

    /// <summary>The synthetic model's config, after <paramref name="replace"/> put other metadata in place of the keys
    /// it adds.</summary>
    private static ModelConfig Config(Action<GgufBuilder>? replace = null, params string[] without)
    {
        using GgufFile source = GgufFile.Open(SyntheticModels.MuseGlimmer);
        GgufBuilder b = GgufBuilder.From(source).Without(k => without.Contains(k), _ => false);
        replace?.Invoke(b);
        string path = Path.Combine(SyntheticModels.Directory, $"muse-config-{Guid.NewGuid():N}.gguf");
        b.Write(path);
        try
        {
            using GgufFile f = GgufFile.Open(path);
            return ModelArchitectures.ReadConfig(f);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact]
    public void ReadsTheConfig()
    {
        ModelConfig c = Config();
        Assert.Equal([true, true, true, false, true, true, true, false], c.SlidingLayers!);
        Assert.Equal(c.SlidingLayers!, c.RopeLayers!);
        Assert.Equal((SyntheticModels.MuseWindow, 0), (c.WindowOf(2), c.WindowOf(3)));
        Assert.Equal((true, false), (c.HasRope(2), c.HasRope(3)));
        Assert.Equal((500_000f, 1e-5f, 1e-8f, 20f), (c.RopeFreqBase, c.RmsEps, c.PostNormEps, c.LogitSoftcap));
        Assert.NotEqual(1f, c.LogitScale);
        Assert.Equal(new AttentionStyle(QkNorm: true, Bias: false, Interleaved: true, SeparateGate: true), c.Attention);
    }

    /// <summary>The window the tests of the grouped model read from its config.</summary>
    [Fact]
    public void ReadsTheGroupedModelsWindow()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.All["muse-glimmer-grouped"]());
        Assert.Equal(48, ModelArchitectures.ReadConfig(f).SlidingWindow);
    }

    /// <summary>The sliding layers are the only ones that rotate, so rope.freq_base_swa wins over rope.freq_base.</summary>
    [Fact]
    public void TakesTheSlidingLayersRopeBase()
    {
        const string swa = Arch + ".rope.freq_base_swa";
        Assert.Equal(10_000f, Config(b => b.Add(swa, 10_000f), swa).RopeFreqBase);
        Assert.Equal(500_000f, Config(null, swa).RopeFreqBase);
    }

    /// <summary>As llama.cpp: a period in place of the array, and 4 without the key.</summary>
    [Fact]
    public void ReadsAPatternPeriod()
    {
        const string pattern = Arch + ".attention.sliding_window_pattern";
        Assert.Equal([true, true, true, false, true, true, true, false], Config(null, pattern).SlidingLayers!);
        Assert.Equal([true, false, true, false, true, false, true, false], Config(b => b.Add(pattern, 2), pattern).SlidingLayers!);
    }

    [Fact]
    public void RejectsWhatTheBlocksDoNotRun()
    {
        const string window = Arch + ".attention.sliding_window", pattern = window + "_pattern";
        Assert.Throws<InvalidDataException>(() => Config(b => b.Add(pattern, new[] { true, false }), pattern));
        Assert.Throws<InvalidDataException>(() => Config(b => b.Add(window, 0), window));
        // Neither does a multi-token-prediction layer have a window, nor its draft head transform its logits.
        const string nextn = Arch + ".nextn_predict_layers";
        Assert.Contains("window", Assert.Throws<NotSupportedException>(() => Config(b => b.Add(nextn, 1))).Message);
        ModelConfig capped = Config() with { SlidingLayers = null, NextnLayers = 1 };
        Assert.Contains("soft cap", Assert.Throws<NotSupportedException>(capped.Validated).Message);
    }

    /// <summary>The manifest has the gate, in the stack a one-token step projects at once, and the post norms after their
    /// blocks: the order the GPU blocks upload in.</summary>
    [Fact]
    public void DescribesTheGateAndThePostNorms()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.MuseGlimmer);
        (IModelArchitecture arch, ModelConfig c) = ModelArchitectures.Resolve(f);
        ModelManifest m = ModelManifest.Read(f, arch, c);
        m.CheckGpu(f, c.LayerCount, headOnGpu: true);
        Assert.Equal(
        [
            "attn_norm", "attn_q_norm", "attn_k_norm", "attn_q", "attn_k", "attn_v", "attn_gate", "attn_output", "post_attention_norm",
            "ffn_norm", "ffn_gate", "ffn_up", "ffn_down", "post_ffw_norm",
        ], m.Layers[0].Weights.SelectMany(w => w.Tensors).Select(t => t["blk.0.".Length..^".weight".Length]));
        Assert.Contains(m.Layers[0].Weights, w => w.Tensors.Count() == 4);
        // The prefill stream takes every matrix, and keeps the norms.
        StreamedLayer stream = Assert.IsType<StreamedLayer>(m.Layers[0].Stream);
        Assert.Equal(m.Layers[0].Weights.Where(w => w.Form == WeightForm.Matrix).SelectMany(w => w.Tensors),
            stream.Places.Keys.Select(t => t.Name));
        Assert.Equal(5, stream.Vectors.Count);
    }

    /// <summary>The FFN's hidden units cut into tiles: each tile once, its rows of gate and up and its columns of down, no two
    /// tiles of a part over each other, and no part above the size asked for but one larger matrix alone.</summary>
    [Fact]
    public void TheStreamCutsTheFfnIntoTiles()
    {
        using GgufFile f = GgufFile.Open(SyntheticModels.MuseGlimmer);
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        StreamedLayer whole = StreamedLayer.TryCreate(f, c, 0)!;
        Assert.Equal((c.FeedForwardLength, 0), (whole.FfnTile, whole.Places.Values.Max(p => p.Part)));
        const ulong part = 50_000;
        StreamedLayer.PartBytesForTest.Value = part;
        StreamedLayer cut = StreamedLayer.TryCreate(f, c, 0)!;
        StreamedLayer.PartBytesForTest.Value = null;
        Assert.Equal((512, 256), (c.FeedForwardLength, cut.FfnTile));
        Assert.Equal([(0, 256, 0, 256), (256, 256, 0, 256)],
            cut.Places.Keys.Where(t => t.Name == "blk.0.ffn_up.weight").Select(t => (t.Row, t.Rows, t.Col, t.Cols)));
        Assert.Equal([(0, 256, 0, 256), (0, 256, 256, 256)],
            cut.Places.Keys.Where(t => t.Name == "blk.0.ffn_down.weight").Select(t => (t.Row, t.Rows, t.Col, t.Cols)));
        Assert.True(cut.MaxPartBytes <= part, $"{cut.MaxPartBytes}");
        foreach (StreamedLayer.Place[] places in cut.Places.Values.GroupBy(p => p.Part).Select(g => g.OrderBy(p => p.Offset).ToArray()))
        {
            Assert.All(places.Zip(places.Skip(1)), p => Assert.True(p.First.Offset + p.First.Bytes <= p.Second.Offset));
        }
    }

    [Fact]
    public void DecodeReadsTheWindowOfASlidingLayer()
    {
        ModelConfig c = Config();
        double Rows(int layer, int keys) => PlacementSolver.DecodeAttentionBytes(c, layer, keys, onGpu: false) / (c.KvDim * 4);
        Assert.Equal((10, SyntheticModels.MuseWindow, 100), (Rows(0, 10), Rows(0, 100), Rows(3, 100)));
    }

    // ------------------------------------------------------------------ parts

    /// <summary>Windowed attention against a plain loop over the keys the window leaves, for batches the window starts
    /// in, crosses and has passed.</summary>
    [Theory]
    [InlineData(64, 4, 2, 0, 40)]
    [InlineData(64, 4, 2, 11, 9)]
    [InlineData(64, 4, 2, 15, 1)]
    [InlineData(64, 4, 2, 16, 1)]
    [InlineData(64, 4, 2, 50, 70)]
    [InlineData(128, 32, 2, 0, 40)]
    [InlineData(128, 32, 2, 15, 1)]
    [InlineData(128, 32, 2, 16, 1)]
    [InlineData(128, 32, 2, 90, 1)]
    [InlineData(128, 32, 2, 90, 7)]
    public unsafe void WindowedAttentionReadsOnlyTheWindow(int hd, int nHead, int nKv, int pos0, int n)
    {
        const int capacity = 128, threads = 4, window = 16;
        int kvDim = nKv * hd, qDim = nHead * hd, len = pos0 + n;
        var rng = new Random(hd + pos0);
        float[] k = QuantRandom.Floats(len * kvDim, rng), v = QuantRandom.Floats(len * kvDim, rng);
        float[] q = QuantRandom.Floats(n * qDim, rng, 3f);
        // The cache keeps fp16.
        float[] Halves(float[] x) => x.Select(e => (float)(Half)e).ToArray();
        double[] want = Runtime.Selection.Reference.Attention(q, Halves(k), Halves(v), n, pos0, nHead, nKv, hd, window: window);

        using var pool = new CpuThreadPool(threads);
        using var kv = new CpuKvLayer(capacity, KvFormats.F16, nKv, hd);
        var scores = new float[CpuAttention.ScratchFloats(threads, capacity, nHead, nKv)];
        foreach (bool grouped in new[] { true, false })
        {
            var got = new float[n * qDim];
            fixed (float* kp = k, vp = v, qp = q, gp = got, sp = scores)
            {
                CpuAttention.Store(kv, kp, vp, len, 0);
                CpuAttention.Run(pool, kv, qp, gp, n, pos0, window, nHead, nKv, hd, sp, grouped);
            }
            for (int i = 0; i < got.Length; i++)
            {
                Assert.True(Math.Abs(got[i] - want[i]) < 2e-6, $"grouped {grouped}, value {i}: {got[i]} vs {want[i]}");
            }
        }
    }

    [Theory]
    [InlineData(0.2f, 20f)]
    [InlineData(0.5f, 0f)]
    [InlineData(1f, 20f)]
    [InlineData(1f, 0f)]
    public void TransformsTheLogits(float scale, float cap)
    {
        float[] x = QuantRandom.Floats(1003, new Random(1), 300f), y = (float[])x.Clone();
        using var pool = new CpuThreadPool(4);
        LogitTransform.Apply(pool, Config() with { LogitScale = scale, LogitSoftcap = cap }, y);
        for (int i = 0; i < x.Length; i++)
        {
            double want = cap == 0f ? (double)x[i] * scale : cap * Math.Tanh((double)x[i] * scale / cap);
            Assert.True(Math.Abs(y[i] - want) <= 1e-6 * Math.Max(1, Math.Abs(want)), $"{x[i]}: {y[i]} vs {want}");
        }
    }

    // ------------------------------------------------------------------ against llama.cpp

    public static TheoryData<string, int> ModelsAndBatches
    {
        get
        {
            var data = new TheoryData<string, int>();
            foreach (string model in new[] { "muse-glimmer", "muse-glimmer-grouped", "muse-glimmer-f32", "muse-glimmer-grouped-f32" })
            {
                foreach (int batch in new[] { 1, 7, 64, 256 })
                {
                    data.Add(model, batch);
                }
            }
            return data;
        }
    }

    /// <summary>llama.cpp's log-probs for 8 chunks of 256 tokens.</summary>
    internal static LlamaLogitsFile Reference(string model) =>
        new(ParityTests.ReferenceFile(SyntheticModels.All[model](), 256, 8, byContent: true));

    /// <summary>The bounds follow llama.cpp against itself (flash attention off, batches of 1 and 7). With Q4_K weights
    /// both engines round the activations to int8, and it is at a mean KL of 6e-4 to 9e-4, a
    /// median of up to 2.9e-4 and a top-1 from 97.8%. In F32 nothing is rounded: it is at 1e-6, and 4e-3 to 5e-3 from its
    /// own Q4_K logits of the same weights.</summary>
    internal static ParityBounds Bounds(string model) => model.EndsWith("-f32", StringComparison.Ordinal)
        ? new(MinTop1: 0.999, MaxMeanKl: 2e-6, MaxMedianKl: 2e-6)
        : new(MinTop1: 0.97, MaxMeanKl: 1.5e-3, MaxMedianKl: 4e-4);

    private static Engine Load(string model, int batch) => Engine.Load(SyntheticModels.All[model](),
        new EngineOptions
        {
            Context = 256,
            Device = ComputeDevice.Cpu,
            Log = _ => { },
            Debug = new DebugOptions { PrefillBatch = batch },
        });

    /// <summary>Teacher-forced logits: 256 tokens are 16 windows (5 of the
    /// grouped model's), and the batches put the window's edge inside a
    /// batch, on a batch edge and at every position.</summary>
    [SkippableTheory]
    [MemberData(nameof(ModelsAndBatches))]
    public void TeacherForcedLogits(string model, int batch)
    {
        using Engine engine = Load(model, batch);
        ParityReport r = LogitsParity.Compare(engine, Reference(model));
        output.WriteLine($"{model}, batches of {batch}: {r}");
        Bounds(model).Check(r);
    }

    private static int[] CorpusTokens(Engine engine, int n) =>
        engine.Tokenizer.Encode(File.ReadAllText(TestModels.DataFile("parity_corpus.txt"))).Take(n).ToArray();

    /// <summary>The window is the same however the tokens are batched.</summary>
    [Theory]
    [InlineData("muse-glimmer")]
    [InlineData("muse-glimmer-grouped")]
    public void BatchSizeDoesNotChangeTheLogits(string model)
    {
        double[]? whole = null;
        float peak = 0;
        foreach (int batch in new[] { 256, 64, 7, 1 })
        {
            using Engine engine = Load(model, batch);
            int vocab = engine.Config.VocabSize;
            using Session s = engine.CreateSession();
            float[] logits = s.EvalAll(CorpusTokens(engine, 256));
            peak = logits.Max(MathF.Abs);
            var lp = new double[logits.Length];
            for (int i = 0; i < logits.Length; i += vocab)
            {
                LogitsParity.LogSoftmax(logits.AsSpan(i, vocab), lp.AsSpan(i, vocab));
            }
            whole ??= lp;
            double max = lp.Zip(whole, (a, b) => Math.Abs(a - b)).Max();
            output.WriteLine($"{model}, batches of {batch}: max abs log-prob difference {max:E2}, largest logit {peak:F2}");
            Assert.True(max < 1e-4, $"batches of {batch}: {max}");
        }
        // On the curved part of the soft cap, or the parity test does not see it.
        Assert.InRange(peak, 15f, 19.5f);
    }

    [SkippableTheory]
    [InlineData("muse-glimmer")]
    [InlineData("muse-glimmer-grouped")]
    public void GreedyMatchesLlamaSimple(string model)
    {
        const string prompt = "The capital of France is";
        var psi = new ProcessStartInfo(TestModels.RequireTool("llama-simple.exe"))
        {
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
        };
        foreach (string a in new[] { "-m", SyntheticModels.All[model](), "-n", "64", prompt })
        {
            psi.ArgumentList.Add(a);
        }
        using Process p = Process.Start(psi)!;
        Task<string> err = p.StandardError.ReadToEndAsync();
        using var stdout = new MemoryStream();
        p.StandardOutput.BaseStream.CopyTo(stdout);
        p.WaitForExit();
        Assert.True(p.ExitCode == 0, $"llama-simple failed: {err.Result}");

        using Engine engine = Load(model, 64);
        List<int> tokens = engine.Tokenizer.Encode(prompt);
        List<int> reference = ByteTokens(stdout.ToArray());
        output.WriteLine(string.Join(" ", reference));
        DenseFamilyTests.CheckGreedy(output, engine, tokens, reference, maxGap: 0.75f);
    }

    /// <summary>The synthetic vocabulary's ids of a printed text: a token per byte, or a special token's id. llama-simple
    /// prints in text mode, so a newline comes as CR LF, and it ends its output with one.</summary>
    private static List<int> ByteTokens(ReadOnlySpan<byte> text)
    {
        var ids = new List<int>();
        text = text.EndsWith("\r\n"u8) ? text[..^2] : text;
        while (!text.IsEmpty)
        {
            (int id, int length) = text.StartsWith("\r\n"u8) ? ((int)'\n', 2) : (text[0], 1);
            for (int i = 0; i < SyntheticModels.SpecialTokens.Count; i++)
            {
                byte[] special = System.Text.Encoding.ASCII.GetBytes(SyntheticModels.SpecialTokens[i]);
                if (text.StartsWith(special))
                {
                    (id, length) = (256 + i, special.Length);
                }
            }
            ids.Add(id);
            text = text[length..];
        }
        return ids;
    }
}
