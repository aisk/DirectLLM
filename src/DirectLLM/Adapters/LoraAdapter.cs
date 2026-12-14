using System.Globalization;
using System.Runtime.InteropServices;
using DirectLLM.Gguf;
using DirectLLM.Quant;

namespace DirectLLM.Adapters;

/// <summary>One LoRA adapter to apply at load: a GGUF adapter file (llama.cpp's format) and the user's scale, as
/// llama.cpp's <c>--lora</c> (scale 1) and <c>--lora-scaled FILE:SCALE</c> give them.</summary>
public sealed record LoraSpec(string Path, float Scale = 1f)
{
    /// <summary>Parses <c>FILE</c> or <c>FILE:SCALE</c>. The scale is after the last colon, so a Windows path with a
    /// drive letter works (<c>D:\a.gguf:1.8</c>); a last part that is not a number is part of the path when
    /// <paramref name="scaled"/> is false, and an error when it is true.</summary>
    internal static LoraSpec Parse(string text, bool scaled)
    {
        string s = text.Trim();
        if (s.Length == 0)
        {
            throw new ArgumentException("expected a LoRA adapter file");
        }
        int colon = s.LastIndexOf(':');
        if (colon > 0 && colon < s.Length - 1 &&
            float.TryParse(s[(colon + 1)..], NumberStyles.Float, CultureInfo.InvariantCulture, out float scale))
        {
            if (!float.IsFinite(scale))
            {
                throw new ArgumentException($"LoRA scale must be a finite number, got '{s[(colon + 1)..]}'");
            }
            return new LoraSpec(s[..colon], scale);
        }
        return scaled
            ? throw new ArgumentException($"expected FILE:SCALE (such as adapter.gguf:0.5), got '{s}'")
            : new LoraSpec(s);
    }

    public override string ToString() =>
        Scale == 1f ? Path : $"{Path}:{Scale.ToString(CultureInfo.InvariantCulture)}";
}

/// <summary>Why an adapter cannot be applied (<see cref="LoraAdapterException.Reason"/>).</summary>
internal enum LoraAdapterError
{
    /// <summary>The file does not exist or is not a GGUF file the reader accepts.</summary>
    File,

    /// <summary>The file is a GGUF file but not a LoRA adapter (<c>general.type</c> is not <c>adapter</c> or
    /// <c>adapter.type</c> is not <c>lora</c>), or a kind of adapter the engine does not apply (aLoRA).</summary>
    NotLora,

    /// <summary>The adapter was made for another architecture (<c>general.architecture</c>).</summary>
    Architecture,

    /// <summary>A tensor name without the <c>.lora_a</c> / <c>.lora_b</c> suffix, or a pair missing one half.</summary>
    Tensor,

    /// <summary>The adapter targets a tensor the model does not have (another base model).</summary>
    MissingTarget,

    /// <summary>The shapes of a pair do not match its target (another base model) or each other.</summary>
    Shape,

    /// <summary>A pair's data type cannot be read, or its rank exceeds what the GPU kernels take.</summary>
    Type,
}

/// <summary>A LoRA adapter that cannot be applied to the model being loaded: <see cref="Reason"/> says why, the
/// message names the file and, for a tensor, the tensor. <see cref="Runtime.Engine.Load"/> throws it before any
/// weight is uploaded.</summary>
internal sealed class LoraAdapterException(LoraAdapterError reason, string path, string message, Exception? inner = null)
    : Exception($"LoRA adapter {System.IO.Path.GetFileName(path)}: {message}", inner)
{
    public LoraAdapterError Reason { get; } = reason;

    /// <summary>The adapter file.</summary>
    public string AdapterPath { get; } = path;
}

/// <summary>One target of one adapter, with its data in host memory as fp32: y += <see cref="Scale"/> · B (A x).
///
/// Layout (ggml's, row-major in the order the dims list them):
/// <list type="bullet">
/// <item>A matrix or expert stack: A is [experts][rank][n_in] (lora_a, ne = {n_in, rank, experts}) and B
/// [experts][n_out][rank] (lora_b, ne = {rank, n_out, experts}).</item>
/// <item>The token embedding (<see cref="Embedding"/>, llama.cpp's transposed pair): A is [n_vocab][rank] (lora_a,
/// ne = {rank, n_vocab}) and B [n_embd][rank] (lora_b, ne = {rank, n_embd}); row t of the lookup gains
/// Scale · B · A[t].</item>
/// </list></summary>
internal sealed unsafe class LoraTensor : IDisposable
{
    private float* _a, _b;

    internal LoraTensor(string target, int rank, int nIn, int nOut, int experts, bool embedding, float scale)
    {
        Target = target;
        Rank = rank;
        NIn = nIn;
        NOut = nOut;
        Experts = experts;
        Embedding = embedding;
        Scale = scale;
        _a = (float*)NativeMemory.AlignedAlloc((nuint)(ALength * 4), 64);
        _b = (float*)NativeMemory.AlignedAlloc((nuint)(BLength * 4), 64);
    }

    /// <summary>The model tensor it adapts.</summary>
    public string Target { get; }

    public int Rank { get; }

    /// <summary>Columns of the target: its input width (the vocabulary for <see cref="Embedding"/>).</summary>
    public int NIn { get; }

    /// <summary>Rows of the target: its output width (n_embd for <see cref="Embedding"/>).</summary>
    public int NOut { get; }

    /// <summary>1 for a matrix, the expert count for an expert stack.</summary>
    public int Experts { get; }

    /// <summary>The token embedding's pair, applied to the lookup (get_rows), never to a matmul.</summary>
    public bool Embedding { get; }

    /// <summary>The effective scale: llama.cpp's <c>user_scale * alpha / rank</c> when the adapter sets an alpha, else
    /// the user's scale.</summary>
    public float Scale { get; }

    public long ALength => (long)Experts * Rank * NIn;
    public long BLength => (long)Experts * NOut * Rank;

    /// <summary>Bytes of A and B as fp32.</summary>
    public ulong Bytes => (ulong)(ALength + BLength) * 4;

    /// <summary>A of expert <paramref name="e"/> ([rank][n_in]; the embedding's [n_vocab][rank]).</summary>
    public float* A(int e = 0) => _a + (long)e * Rank * NIn;

    /// <summary>B of expert <paramref name="e"/> ([n_out][rank]).</summary>
    public float* B(int e = 0) => _b + (long)e * NOut * Rank;

    public override string ToString() =>
        $"{Target}: rank {Rank}, {NIn}x{NOut}{(Experts > 1 ? $" x {Experts} experts" : "")}, scale {Scale}";

    public void Dispose()
    {
        NativeMemory.AlignedFree(_a);
        NativeMemory.AlignedFree(_b);
        _a = _b = null;
    }
}

/// <summary>One adapter file read and checked against a model: its pairs as fp32 <see cref="LoraTensor"/>s with the
/// effective scale. Follows llama.cpp (src/llama-adapter.cpp): <c>general.type</c> = adapter, <c>adapter.type</c> =
/// lora, <c>general.architecture</c> the model's; <c>adapter.lora.alpha</c> (0 or missing: none) gives the scale
/// user_scale · alpha / rank, rank = lora_b's ne[0]; tensors <c>NAME.lora_a</c> / <c>NAME.lora_b</c> pair up by
/// NAME, which must be a model tensor of matching shape; <c>*_norm.weight</c> tensors are skipped and any other name is
/// an error.</summary>
internal sealed class LoraAdapter : IDisposable
{
    /// <summary>Largest rank the GPU kernels take (lora.hlsl keeps a partial sum per rank and wave).</summary>
    public const int MaxGpuRank = 256;

    private readonly List<LoraTensor> _tensors;

    internal LoraAdapter(LoraSpec spec, string architecture, float alpha, List<LoraTensor> tensors)
    {
        Spec = spec;
        Architecture = architecture;
        Alpha = alpha;
        _tensors = tensors;
    }

    public LoraSpec Spec { get; }
    public string Architecture { get; }

    /// <summary><c>adapter.lora.alpha</c>; 0 when the file sets none (the scale is then the user's as it is).</summary>
    public float Alpha { get; }

    /// <summary>The pairs, sorted by target name.</summary>
    public IReadOnlyList<LoraTensor> Tensors => _tensors;

    /// <summary>Bytes of every pair as fp32.</summary>
    public ulong Bytes => _tensors.Aggregate(0UL, (s, t) => s + t.Bytes);

    /// <summary>Reads <paramref name="spec"/>'s file and checks it against <paramref name="model"/> (whose
    /// <c>general.architecture</c> is <paramref name="architecture"/>). Throws <see cref="LoraAdapterException"/>.</summary>
    public static unsafe LoraAdapter Load(LoraSpec spec, GgufFile model, string architecture)
    {
        string path = spec.Path;
        LoraAdapterException Fail(LoraAdapterError reason, string message, Exception? inner = null) =>
            new(reason, path, message, inner);
        if (!System.IO.File.Exists(path))
        {
            throw Fail(LoraAdapterError.File, "the file does not exist");
        }
        GgufFile file;
        try
        {
            file = GgufFile.Open(path);
        }
        catch (Exception e) when (e is InvalidDataException or IOException or UnauthorizedAccessException
                                      or NotSupportedException or KeyNotFoundException)
        {
            throw Fail(LoraAdapterError.File, $"not a GGUF file the engine can read: {e.Message}", e);
        }
        var built = new List<LoraTensor>();
        try
        {
            using (file)
            {
                string type = file.GetStringOrDefault("general.type") ?? "";
                if (type != "adapter")
                {
                    throw Fail(LoraAdapterError.NotLora, $"general.type is '{type}', not 'adapter' (is it a model?)");
                }
                string adapterType = file.GetStringOrDefault("adapter.type") ?? "";
                if (adapterType != "lora")
                {
                    throw Fail(LoraAdapterError.NotLora, $"adapter.type is '{adapterType}', not 'lora'");
                }
                if (file.Has("adapter.alora.invocation_tokens"))
                {
                    throw Fail(LoraAdapterError.NotLora,
                        "an activated LoRA (adapter.alora.invocation_tokens) is not supported");
                }
                string arch = file.GetStringOrDefault("general.architecture") ?? "";
                if (arch != architecture)
                {
                    throw Fail(LoraAdapterError.Architecture,
                        $"made for architecture '{arch}', the model is '{architecture}'");
                }
                float alpha = file.Find("adapter.lora.alpha") is { } a ? ToFloat(a) : 0f;

                // Pair NAME.lora_a with NAME.lora_b.
                var pairs = new SortedDictionary<string, (GgufTensor? A, GgufTensor? B)>(StringComparer.Ordinal);
                foreach (GgufTensor t in file.Tensors)
                {
                    if (t.Name.EndsWith(".lora_a", StringComparison.Ordinal))
                    {
                        string name = t.Name[..^7];
                        pairs[name] = (t, pairs.GetValueOrDefault(name).B);
                    }
                    else if (t.Name.EndsWith(".lora_b", StringComparison.Ordinal))
                    {
                        string name = t.Name[..^7];
                        pairs[name] = (pairs.GetValueOrDefault(name).A, t);
                    }
                    else if (!t.Name.EndsWith("_norm.weight", StringComparison.Ordinal))
                    {
                        throw Fail(LoraAdapterError.Tensor, $"tensor '{t.Name}' has an unexpected suffix");
                    }
                }
                foreach ((string name, (GgufTensor? ta, GgufTensor? tb)) in pairs)
                {
                    if (ta is null || tb is null)
                    {
                        throw Fail(LoraAdapterError.Tensor, $"the pair of '{name}' is missing lora_{(ta is null ? "a" : "b")}");
                    }
                    GgufTensor target = model.FindTensor(name)
                        ?? throw Fail(LoraAdapterError.MissingTarget,
                            $"'{name}' is not a tensor of the model (made for another base model?)");
                    built.Add(Read(file, name, target, ta, tb, alpha, spec.Scale, Fail));
                }
                return new LoraAdapter(spec, arch, alpha, built);
            }
        }
        catch
        {
            foreach (LoraTensor t in built)
            {
                t.Dispose();
            }
            throw;
        }
    }

    private static float ToFloat(GgufValue v) => v.Value switch
    {
        float f => f,
        double d => (float)d,
        IConvertible c when v.Type != GgufValueType.String && !v.IsArray => c.ToSingle(CultureInfo.InvariantCulture),
        _ => throw new InvalidDataException($"adapter.lora.alpha is a {v.Type}, not a number"),
    };

    /// <summary>One pair, checked against its target the way llama.cpp checks it, and read as fp32.</summary>
    private static unsafe LoraTensor Read(GgufFile file, string name, GgufTensor target, GgufTensor a, GgufTensor b,
        float alpha, float userScale, Func<LoraAdapterError, string, Exception?, LoraAdapterException> fail)
    {
        string Dims(GgufTensor t) => $"[{string.Join(", ", t.Dims)}]";
        string shapes = $"{name} {Dims(target)}, lora_a {Dims(a)}, lora_b {Dims(b)}";
        foreach (GgufTensor t in (ReadOnlySpan<GgufTensor>)[a, b])
        {
            if (!Dequant.IsSupported(t.Type))
            {
                throw fail(LoraAdapterError.Type, $"{t.Name}: type {t.Type} cannot be read", null);
            }
        }
        bool embedding = name.EndsWith("token_embd.weight", StringComparison.Ordinal);
        int rank;
        int nIn, nOut, experts = 1;
        if (embedding)
        {
            // llama.cpp: B not transposed, A and B flipped (A [n_vocab][rank], B [n_embd][rank]).
            if (target.Dims.Length != 2 || a.Dims.Length != 2 || b.Dims.Length != 2 ||
                target.Ne(0) != b.Ne(1) || target.Ne(1) != a.Ne(1) || a.Ne(0) != b.Ne(0))
            {
                throw fail(LoraAdapterError.Shape, $"shapes do not match: {shapes} (made for another base model?)", null);
            }
            rank = (int)b.Ne(0);
            nIn = (int)target.Ne(1);
            nOut = (int)target.Ne(0);
        }
        else
        {
            if (target.Ne(0) != a.Ne(0) || target.Ne(1) != b.Ne(1))
            {
                throw fail(LoraAdapterError.Shape, $"shapes do not match: {shapes} (made for another base model?)", null);
            }
            if (a.Ne(1) != b.Ne(0))
            {
                throw fail(LoraAdapterError.Shape,
                    $"lora_a is not transposed (adapters of the old finetune example are not supported): {shapes}", null);
            }
            if (target.Dims.Length > 3 || a.Dims.Length > target.Dims.Length || b.Dims.Length > target.Dims.Length ||
                a.Ne(2) != target.Ne(2) || b.Ne(2) != target.Ne(2) || (target.Dims.Length < 3 && target.Ne(2) != 1))
            {
                throw fail(LoraAdapterError.Shape, $"expert counts do not match: {shapes}", null);
            }
            rank = (int)b.Ne(0);
            nIn = (int)target.Ne(0);
            nOut = (int)target.Ne(1);
            experts = (int)target.Ne(2);
        }
        if (rank <= 0)
        {
            throw fail(LoraAdapterError.Shape, $"rank {rank}: {shapes}", null);
        }
        float scale = alpha != 0 ? userScale * alpha / rank : userScale;
        var tensor = new LoraTensor(name, rank, nIn, nOut, experts, embedding, scale);
        try
        {
            Widen(file, a, tensor.A(), tensor.ALength);
            Widen(file, b, tensor.B(), tensor.BLength);
        }
        catch
        {
            tensor.Dispose();
            throw;
        }
        return tensor;
    }

    /// <summary>Dequantizes <paramref name="t"/> (<paramref name="count"/> elements, row by row) into
    /// <paramref name="dst"/>.</summary>
    private static unsafe void Widen(GgufFile file, GgufTensor t, float* dst, long count)
    {
        if (t.ElementCount != count)
        {
            throw new InvalidDataException($"{t.Name}: {t.ElementCount} elements, expected {count}");
        }
        byte* src = file.TensorData(t);
        int row = checked((int)t.Ne(0));
        long rows = count / row;
        long rowBytes = t.RowBytes;
        for (long r = 0; r < rows; r++)
        {
            Dequant.Row(t.Type, src + r * rowBytes, dst + r * row, row);
        }
    }

    public void Dispose()
    {
        foreach (LoraTensor t in _tensors)
        {
            t.Dispose();
        }
        _tensors.Clear();
    }
}

/// <summary>The adapters a model is loaded with, in the order they were given (several adapters on one tensor add
/// their terms in that order, as llama.cpp adds them). <see cref="Find"/> gives a tensor's pairs. Owned by the
/// engine; the CPU and GPU backends read it.</summary>
internal sealed class LoraSet : IDisposable
{
    private readonly Dictionary<string, LoraTensor[]> _byTarget = new(StringComparer.Ordinal);
    private readonly Dictionary<string, LoraTensor[]> _matmul = new(StringComparer.Ordinal);

    private LoraSet(IReadOnlyList<LoraAdapter> adapters)
    {
        Adapters = adapters;
        foreach (LoraAdapter adapter in adapters)
        {
            foreach (LoraTensor t in adapter.Tensors)
            {
                _byTarget[t.Target] = [.. _byTarget.GetValueOrDefault(t.Target) ?? [], t];
                if (!t.Embedding)
                {
                    _matmul[t.Target] = [.. _matmul.GetValueOrDefault(t.Target) ?? [], t];
                }
            }
        }
    }

    public IReadOnlyList<LoraAdapter> Adapters { get; }

    /// <summary>Every target any adapter has.</summary>
    public IEnumerable<string> Targets => _byTarget.Keys;

    /// <summary>The pairs of <paramref name="tensor"/>, in adapter order; empty when no adapter targets it.</summary>
    public LoraTensor[] Find(string tensor) => _byTarget.GetValueOrDefault(tensor) ?? [];

    /// <summary>The pairs of a matrix or expert stack (not the embedding's lookup pairs): what a matmul over
    /// <paramref name="tensor"/> adds.</summary>
    public LoraTensor[] Matmul(string tensor) => _matmul.GetValueOrDefault(tensor) ?? [];

    /// <summary>The lookup pairs of the token embedding <paramref name="tensor"/>.</summary>
    public LoraTensor[] Lookup(string tensor) =>
        Array.FindAll(_byTarget.GetValueOrDefault(tensor) ?? [], t => t.Embedding);

    /// <summary>A set of <paramref name="tensors"/> as one adapter (the kernel tests).</summary>
    internal static LoraSet FromTensors(IReadOnlyList<LoraTensor> tensors) =>
        new([new LoraAdapter(new LoraSpec("tensors"), "", 0, [.. tensors])]);

    /// <summary>Host memory of every pair (fp32).</summary>
    public ulong HostBytes => Adapters.Aggregate(0UL, (s, a) => s + a.Bytes);

    /// <summary>Reads and checks every adapter of <paramref name="specs"/> against <paramref name="model"/>; null when
    /// there are none. Throws <see cref="LoraAdapterException"/> for the first that does not apply. An adapter at scale
    /// 0 is checked and then left out, as llama.cpp's common_set_adapter_lora leaves it out: the model then runs
    /// exactly as without it.</summary>
    public static LoraSet? Load(IReadOnlyList<LoraSpec>? specs, GgufFile model, string architecture,
        Action<string>? log = null)
    {
        if (specs is null || specs.Count == 0)
        {
            return null;
        }
        var adapters = new List<LoraAdapter>();
        try
        {
            foreach (LoraSpec spec in specs)
            {
                LoraAdapter adapter = LoraAdapter.Load(spec, model, architecture);
                if (spec.Scale == 0)
                {
                    log?.Invoke($"lora: {Path.GetFileName(spec.Path)}: scale 0, not applied");
                    adapter.Dispose();
                    continue;
                }
                adapters.Add(adapter);
                int[] ranks = adapter.Tensors.Select(t => t.Rank).Distinct().Order().ToArray();
                log?.Invoke($"lora: {Path.GetFileName(spec.Path)}: {adapter.Tensors.Count} tensors, rank " +
                            $"{string.Join("/", ranks)}, alpha {(adapter.Alpha != 0 ? adapter.Alpha.ToString(CultureInfo.InvariantCulture) : "none")}, " +
                            $"scale {spec.Scale.ToString(CultureInfo.InvariantCulture)} (effective " +
                            $"{string.Join("/", adapter.Tensors.Select(t => t.Scale).Distinct().Select(s => s.ToString("G4", CultureInfo.InvariantCulture)))}), " +
                            $"{adapter.Bytes / (1024.0 * 1024):F1} MiB");
            }
            return adapters.Count == 0 ? null : new LoraSet(adapters);
        }
        catch
        {
            foreach (LoraAdapter a in adapters)
            {
                a.Dispose();
            }
            throw;
        }
    }

    public void Dispose()
    {
        foreach (LoraAdapter a in Adapters)
        {
            a.Dispose();
        }
    }
}

/// <summary>The adapters' pairs of one layer's routed experts (gate, up and down stacks; each may be empty): every
/// (token, expert) pair gains scale · B_e (A_e x) on the matrices they target, before SwiGLU (gate, up) and before the
/// weighted combine (down), as llama.cpp's build_lora_mm_id adds them.</summary>
internal sealed record LoraExperts(LoraTensor[] Gate, LoraTensor[] Up, LoraTensor[] Down)
{
    /// <summary>Whether gate or up have pairs (they change the SwiGLU input).</summary>
    public bool GateUp => Gate.Length > 0 || Up.Length > 0;

    /// <summary>The largest rank of any pair.</summary>
    public int MaxRank => Gate.Concat(Up).Concat(Down).Max(t => t.Rank);

    /// <summary>The pairs of layer <paramref name="layer"/>'s experts; null when no adapter targets them.</summary>
    public static LoraExperts? For(LoraSet? set, int layer)
    {
        if (set is null)
        {
            return null;
        }
        string p = $"blk.{layer}.";
        var e = new LoraExperts(set.Matmul(p + "ffn_gate_exps.weight"), set.Matmul(p + "ffn_up_exps.weight"),
            set.Matmul(p + "ffn_down_exps.weight"));
        return e.GateUp || e.Down.Length > 0 ? e : null;
    }
}
