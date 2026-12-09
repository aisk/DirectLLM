using DirectLLM.Cpu;
using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;
using DirectLLM.Storage;
using DirectLLM.Tokenizer;

namespace DirectLLM.Runtime;

/// <summary>One model family (Qwen3, Qwen3.5, Qwen4): every decision that depends on the family, resolved once from
/// <c>general.architecture</c> (<see cref="ModelArchitectures"/>). It reads the family's config, builds its blocks,
/// embedding and output head on either device, and picks its chat template and sampling defaults.
/// <see cref="ModelBuilder"/> asks it instead of testing the family.</summary>
public interface IModelArchitecture
{
    /// <summary>Short family name, e.g. "Qwen3.5".</summary>
    string Name { get; }

    /// <summary>The <c>general.architecture</c> values of this family, e.g. "qwen35", "qwen35moe".</summary>
    IReadOnlyList<string> GgufNames { get; }

    /// <summary>The full config: <paramref name="common"/> (<see cref="ModelConfig.ReadCommon"/>) with this family's
    /// own fields (sub-configs, norm names, partial RoPE). Not validated yet.</summary>
    ModelConfig Configure(GgufFile f, ModelConfig common);

    /// <summary>The attention (or recurrent) block of <paramref name="layer"/>, on the GPU or the CPU.</summary>
    IAttentionBlock CreateAttention(BlockBuild b, int layer, bool onGpu);

    /// <summary>The FFN (dense or MoE) block of <paramref name="layer"/>, on the GPU or the CPU.</summary>
    IBlockExecutor CreateFfn(BlockBuild b, int layer, bool onGpu);

    /// <summary>The token embedding (always on the CPU).</summary>
    IEmbedding CreateEmbedding(BlockBuild b);

    /// <summary>The output head, on the GPU or the CPU.</summary>
    IOutputHead CreateHead(BlockBuild b, bool onGpu);

    /// <summary>The chat template flavour, given the GGUF's template source (null when it has none).</summary>
    ChatTemplateKind ChatTemplate(string? ggufTemplate);

    /// <summary>The recommended sampling settings with thinking on or off.</summary>
    SamplingOptions DefaultSampling(bool thinking);
}

/// <summary>What an architecture builds blocks from: the file and config, the CPU backend, and for GPU blocks the GPU
/// backend and the GPU MoE state. <see cref="Store"/>: the host expert arena MoE blocks read their experts through
/// (null = the mmap).</summary>
public sealed class BlockBuild
{
    public required GgufFile File { get; init; }
    public required ModelConfig Config { get; init; }
    public required CpuBackend Cpu { get; init; }
    public GpuBackend? Gpu { get; init; }
    public GpuMoeShared? Moe { get; init; }
    public ExpertStore? Store { get; init; }

    /// <summary>The GPU backend of a GPU block.</summary>
    public GpuBackend RequireGpu() => Gpu ?? throw new InvalidOperationException("GPU block requested in a CPU build");

    /// <summary>The GPU MoE state of a GPU MoE block.</summary>
    public GpuMoeShared RequireMoe() =>
        Moe ?? throw new InvalidOperationException("GPU MoE block requested without the GPU MoE state");
}

/// <summary>The supported architectures and the lookup from <c>general.architecture</c>.</summary>
public static class ModelArchitectures
{
    public static IReadOnlyList<IModelArchitecture> All { get; } =
        [new Qwen3Architecture(), new Qwen35Architecture(), new Qwen4Architecture()];

    /// <summary>Every supported <c>general.architecture</c> value.</summary>
    public static IReadOnlyList<string> SupportedNames { get; } = All.SelectMany(a => a.GgufNames).ToArray();

    /// <summary>The family of a <c>general.architecture</c> value; throws <see cref="NotSupportedException"/> for an
    /// unsupported one.</summary>
    public static IModelArchitecture For(string ggufName) =>
        All.FirstOrDefault(a => a.GgufNames.Contains(ggufName))
        ?? throw new NotSupportedException(
            $"Architecture '{ggufName}' is not supported (supported: {string.Join(", ", SupportedNames)})");

    /// <summary>The family of a config read by <see cref="ReadConfig"/>.</summary>
    public static IModelArchitecture Of(ModelConfig config) => For(config.Architecture);

    /// <summary>The family of <paramref name="f"/> and its validated config.</summary>
    public static (IModelArchitecture Architecture, ModelConfig Config) Resolve(GgufFile f)
    {
        string name = f.GetString("general.architecture");
        IModelArchitecture arch = For(name);
        return (arch, arch.Configure(f, ModelConfig.ReadCommon(f, name)).Validated());
    }

    /// <summary>The validated config of <paramref name="f"/>.</summary>
    public static ModelConfig ReadConfig(GgufFile f) => Resolve(f).Config;
}
