using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.Gpu;

/// <summary>What a weight is for: the planner's byte classes.</summary>
internal enum WeightRole
{
    /// <summary>A token mixer's weights (attention, Gated DeltaNet, QSA indexer, the layer's n-gram embedding) and
    /// its norm or mixer.</summary>
    Attention,

    /// <summary>A dense FFN and its norm.</summary>
    DenseFfn,

    /// <summary>What every token of a MoE layer reads besides its experts: the norm or mixer, the router, the shared
    /// expert.</summary>
    Router,

    /// <summary>The routed expert stacks.</summary>
    Expert,

    /// <summary>The token embedding.</summary>
    Embedding,

    /// <summary>The output head: its norm or mixer and the output matrix.</summary>
    Head,

    /// <summary>The n-gram embedding table.</summary>
    Ngram,
}

/// <summary>How a GPU part stores a weight: its type requirements and its weight-arena bytes.</summary>
internal enum WeightForm
{
    /// <summary>A matrix for the GPU matmul kernels (F32, F16, BF16, Q8_0, the K-quants, the low-bit types); its row
    /// length a multiple of the type's block (<see cref="GpuWeight.Upload"/>).</summary>
    Matrix,

    /// <summary>F32 vectors of <see cref="WeightSpec.Length"/> elements each, packed into one arena range
    /// (<see cref="GpuBackend.UploadVectors"/>).</summary>
    Vectors,

    /// <summary>Any type the CPU dequantizes, stored as F32 (<see cref="GpuBackend.UploadAsF32"/>: conv taps).</summary>
    WidenedF32,

    /// <summary>Routed expert stacks: VRAM expert slots or the CPU, not the arena (<see cref="ExpertSlotLayout"/>
    /// decides whether the GPU kernels cover them; when not, the experts run on the CPU).</summary>
    Experts,

    /// <summary>Stays in the mmap and is read on the CPU (the token embedding, the n-gram table).</summary>
    Host,
}

/// <summary>One weight of a manifest: one arena allocation of a GPU part (one tensor, or <see cref="WeightForm.Vectors"/>
/// packed), or a tensor that stays out of the arena. <see cref="ArenaBytes"/> is the raw request
/// (<see cref="GpuArena.Simulate"/>), 0 outside the arena.</summary>
internal sealed record WeightSpec(WeightRole Role, WeightForm Form, string[] Tensors, int Length, ulong ArenaBytes)
{
    /// <summary>Whether it is uploaded to the weight arena (when its layer runs on the GPU).</summary>
    public bool InArena => Form is WeightForm.Matrix or WeightForm.Vectors or WeightForm.WidenedF32;

    public string Name => Tensors[0];

    public static WeightSpec Matrix(GgufFile f, string tensor) =>
        new(WeightRole.Attention, WeightForm.Matrix, [tensor], 0, GpuWeight.UploadBytes(f.GetTensor(tensor)));

    /// <summary>Matrices of one type stacked by rows into one arena range (<see cref="GpuWeight.UploadRows"/>).</summary>
    public static WeightSpec StackedMatrix(GgufFile f, params string[] tensors) =>
        new(WeightRole.Attention, WeightForm.Matrix, tensors, 0,
            tensors.Aggregate(0UL, (sum, t) => sum + GpuWeight.UploadBytes(f.GetTensor(t))));

    public static WeightSpec Vectors(int length, params string[] tensors) =>
        new(WeightRole.Attention, WeightForm.Vectors, tensors, length, (ulong)length * (ulong)tensors.Length * 4);

    public static WeightSpec WidenedF32(GgufFile f, string tensor) =>
        new(WeightRole.Attention, WeightForm.WidenedF32, [tensor], 0, (ulong)f.GetTensor(tensor).ElementCount * 4);

    public static WeightSpec Experts(params string[] tensors) =>
        new(WeightRole.Expert, WeightForm.Experts, tensors, 0, 0);

    public static WeightSpec Host(WeightRole role, string tensor) => new(role, WeightForm.Host, [tensor], 0, 0);

    /// <summary>Why the GPU cannot hold this weight as <see cref="Form"/> says, or null when it can (experts and
    /// <see cref="WeightForm.Host"/> weights: always null).</summary>
    public UnsupportedModelException? GpuProblem(GgufFile f)
    {
        switch (Form)
        {
            case WeightForm.Matrix:
                foreach (string n in Tensors)
                {
                    GgufTensor t = f.GetTensor(n);
                    if (GpuWeight.Unsupported(t, checked((int)t.Ne(0))) is { } problem)
                    {
                        return problem;
                    }
                }
                return null;
            case WeightForm.Vectors:
                foreach (string n in Tensors)
                {
                    GgufTensor t = f.GetTensor(n);
                    if (!GgufFile.IsFloatType(t.Type) || t.ElementCount != Length)
                    {
                        return new UnsupportedModelException(UnsupportedModelReason.Feature,
                            $"{t.Name}: expected F32[{Length}], got {t}") { Device = ComputeDevice.Gpu };
                    }
                }
                return null;
            case WeightForm.WidenedF32:
            {
                GgmlType type = f.GetTensor(Name).Type;
                return Quant.Dequant.IsSupported(type) ? null
                    : new UnsupportedModelException(UnsupportedModelReason.QuantType, $"{Name}: type {type} cannot be read");
            }
            default:
                return null;
        }
    }
}

/// <summary>What one GPU block (a wrapper around a body, or a single block) declares: its weights in upload order,
/// the dependent kernels it dispatches per decoded token (the planner's launch cost), and the checks of its shapes
/// against the GPU kernels, which throw <see cref="NotSupportedException"/>. The routed experts of a MoE block count
/// their kernels by expert mode (<see cref="GpuMoeBody.DecodeKernels"/>), not here.</summary>
internal sealed record BlockManifest(IReadOnlyList<WeightSpec> Weights, int DecodeKernels, IReadOnlyList<Action> ShapeChecks)
{
    public static BlockManifest Empty { get; } = new([], 0, []);

    public static BlockManifest Of(int decodeKernels, IEnumerable<WeightSpec> weights, Action? shapeCheck = null) =>
        new(weights.ToArray(), decodeKernels, shapeCheck is null ? [] : [shapeCheck]);

    /// <summary>This part, then <paramref name="next"/> (upload order).</summary>
    public BlockManifest Then(BlockManifest next) =>
        new([.. Weights, .. next.Weights], DecodeKernels + next.DecodeKernels, [.. ShapeChecks, .. next.ShapeChecks]);

    /// <summary>The block's weights in <paramref name="role"/> (the routed experts keep theirs).</summary>
    public BlockManifest As(WeightRole role) =>
        this with { Weights = Weights.Select(w => w.Form == WeightForm.Experts ? w : w with { Role = role }).ToArray() };

    /// <summary>The weight-arena requests in upload order.</summary>
    public IEnumerable<ulong> ArenaRequests => Weights.Where(w => w.InArena).Select(w => w.ArenaBytes);

    /// <summary>Whether the block has routed experts.</summary>
    public bool HasExperts => Weights.Any(w => w.Form == WeightForm.Experts);

    /// <summary>Throws <see cref="UnsupportedModelException"/> (for the GPU) when the GPU kernels do not cover the
    /// block.</summary>
    public void CheckGpu(GgufFile f)
    {
        foreach (Action check in ShapeChecks)
        {
            try
            {
                check();
            }
            catch (NotSupportedException e) when (e is not UnsupportedModelException)
            {
                throw new UnsupportedModelException(UnsupportedModelReason.Feature, e.Message, e) { Device = ComputeDevice.Gpu };
            }
        }
        foreach (WeightSpec w in Weights)
        {
            if (w.GpuProblem(f) is { } problem)
            {
                throw problem;
            }
        }
    }
}

/// <summary>One layer of the manifest: its attention (token mixer) block and its FFN block, the VRAM of one session's
/// state at a context (KV cache, recurrent state with checkpoints, indexer keys), and the prefill stream's buffer for
/// the layer (0: it cannot be streamed).</summary>
internal sealed record LayerManifest(int Layer, BlockManifest Attention, BlockManifest Ffn, Func<int, ulong> SessionBytes,
    ulong StreamBytes = 0)
{
    public IEnumerable<WeightSpec> Weights => Attention.Weights.Concat(Ffn.Weights);

    public IEnumerable<ulong> ArenaRequests => Attention.ArenaRequests.Concat(Ffn.ArenaRequests);

    /// <summary>Dependent kernels per decoded token besides the routed experts.</summary>
    public int DecodeKernels => Attention.DecodeKernels + Ffn.DecodeKernels;
}

/// <summary>What the GPU draft head (<see cref="GpuMtpHead"/>) takes: the MTP layer's blocks and session state
/// (<see cref="Layer"/>), the head's own weights (<see cref="Head"/>, uploaded after the layer's), and its routed
/// experts, resident in a buffer of their own (<see cref="ExpertBytes"/>; 0 for a dense layer).</summary>
internal sealed record MtpManifest(LayerManifest Layer, BlockManifest Head, ulong ExpertBytes, string? ExpertProblem)
{
    public static MtpManifest Of(GgufFile f, ModelConfig c, LayerManifest layer, BlockManifest head)
    {
        if (!layer.Ffn.HasExperts)
        {
            return new MtpManifest(layer, head, 0, null);
        }
        ExpertSlotLayout experts = ExpertSlotLayout.Of(f, layer.Layer, c);
        return new MtpManifest(layer, head, experts.SlotBytes * (ulong)c.ExpertCount, experts.GpuSupported(c)
            ? null
            : $"blk.{layer.Layer}: no GPU expert kernels for {experts.GateType}/{experts.UpType}/{experts.DownType}");
    }

    /// <summary>The weight-arena requests in upload order.</summary>
    public IEnumerable<ulong> ArenaRequests => Layer.ArenaRequests.Concat(Head.ArenaRequests);

    /// <summary>Throws <see cref="UnsupportedModelException"/> when the GPU kernels do not cover the head.</summary>
    public void CheckGpu(GgufFile f)
    {
        Layer.Attention.CheckGpu(f);
        Layer.Ffn.CheckGpu(f);
        Head.CheckGpu(f);
        if (ExpertProblem is { } problem)
        {
            throw new UnsupportedModelException(UnsupportedModelReason.QuantType, problem) { Device = ComputeDevice.Gpu };
        }
    }
}
