namespace DirectLLM.TestSupport;

/// <summary>Locations of the test models and the llama.cpp reference tools. Tests that need them skip when absent.
/// Models: DLLM_MODELS_DIR (default d:\downloads); the tiny Qwen4 models are built by tools\gen-test-models.ps1.
/// llama.cpp: DLLM_LLAMA_BIN, else <c>llama.cpp\build\bin</c> next to the repository or next to one of its parent
/// folders (which also finds it from a git worktree).</summary>
public static class TestModels
{
    public static string ModelsDir => TestEnvironment.ModelsDir ?? @"d:\downloads";

    /// <summary>The vision encoders: DLLM_MMPROJ_DIR, else the mmproj folder of <see cref="ModelsDir"/>.</summary>
    public static string MmprojDir => TestEnvironment.MmprojDir ?? Path.Combine(ModelsDir, "mmproj");

    /// <summary>The llama.cpp binaries, or null when neither DLLM_LLAMA_BIN nor a sibling checkout exists.</summary>
    public static string? LlamaBin => TestEnvironment.LlamaBin ?? s_siblingLlamaBin.Value;

    private static readonly Lazy<string?> s_siblingLlamaBin = new(FindSiblingLlamaBin);

    public static string Qwen3_06B => Path.Combine(ModelsDir, "Qwen3-0.6B-Q8_0.gguf");
    public static string Qwen3_8B => Path.Combine(ModelsDir, "Qwen3-8B-Q4_K_M.gguf");
    public static string Qwen3_30B_A3B => Path.Combine(ModelsDir, "Qwen3-30B-A3B-Q4_K_M.gguf");

    /// <summary>Qwen/Qwen2.5-0.5B-Instruct-GGUF, Q8_0 (qwen2: q/k/v biases, no QK norm; 14 heads over 2 KV heads of 64).</summary>
    public static string Qwen25_05B => Path.Combine(ModelsDir, "qwen2.5-0.5b-instruct-q8_0.gguf");

    /// <summary>bartowski/Llama-3.2-1B-Instruct-GGUF, Q8_0 (llama: interleaved RoPE with rope_freqs, tied output).</summary>
    public static string Llama32_1B => Path.Combine(ModelsDir, "Llama-3.2-1B-Instruct-Q8_0.gguf");

    /// <summary>ibm-granite/granite-4.2-3b-GGUF, Q4_K_M (granite: attention.scale 1/64, 40 heads over 8 KV heads of 64).</summary>
    public static string Granite42_3B => Path.Combine(ModelsDir, "granite-4.2-3b-Q4_K_M.gguf");

    /// <summary>ggml-org/Qwen3.5-0.8B-GGUF, Q8_0 (qwen35: Gated DeltaNet hybrid).</summary>
    public static string Qwen35_08B => Path.Combine(ModelsDir, "Qwen3.5-0.8B-Q8_0.gguf");

    /// <summary>ggml-org/Qwen3.5-0.8B-GGUF's vision encoder, Q8_0 (mmproj, qwen3vl_merger: 12 ViT blocks of 768).</summary>
    public static string Qwen35_08BMmproj => Path.Combine(MmprojDir, "mmproj-Qwen3.5-0.8B-Q8_0.gguf");

    /// <summary>unsloth/Qwen3.5-0.8B-GGUF's vision encoder, F16 (mmproj-F16.gguf).</summary>
    public static string Qwen35_08BMmprojF16 => Path.Combine(MmprojDir, "mmproj-Qwen3.5-0.8B-F16.gguf");

    /// <summary>ggml-org/Qwen4-35B-A3B-GGUF's vision encoder, Q8_0 with F16 ffn_down (27 ViT blocks of 1152, the
    /// Qwen3.5-35B-A3B tower).</summary>
    public static string Qwen4Mmproj => Path.Combine(MmprojDir, "mmproj-Qwen4-35B-A3B-Q8_0.gguf");

    /// <summary>unsloth/Qwen3.5-9B-GGUF, Q4_K_M (Q4_K/Q5_K/Q6_K/Q8_0 matrices, separate attn_qkv + attn_gate).</summary>
    public static string Qwen35_9B => Path.Combine(ModelsDir, "Qwen3.5-9B-Q4_K_M.gguf");

    /// <summary>unsloth/Qwen3.5-35B-A3B-GGUF, Q4_K_M (qwen35moe: 256 experts top-8 plus a shared expert).</summary>
    public static string Qwen35_35B_A3B => Path.Combine(ModelsDir, "Qwen3.5-35B-A3B-Q4_K_M.gguf");

    /// <summary>tiny-random/qwen4-moe (random weights, every Qwen4 feature: hyper-connections, PLE, QSA indexer)
    /// converted to F32 with llama.cpp's convert_hf_to_gguf.py, output.weight scaled by 64 so the random logits spread
    /// (Data/gen_qwen4_tiny.py).</summary>
    public static string Qwen4Tiny => Path.Combine(ModelsDir, "tiny-qwen4-moe", "tiny-qwen4-moe-x64.gguf");

    /// <summary><see cref="Qwen4Tiny"/> without its PLE layer: llama.cpp rejects the tiny PLE tensors (their n-gram
    /// embedding is wider than n_embd), so the llama.cpp parity of the tiny model runs on this one.</summary>
    public static string Qwen4TinyNoPle => Path.Combine(ModelsDir, "tiny-qwen4-moe", "tiny-qwen4-moe-x64-nople.gguf");

    /// <summary>A GPU-sized tiny Qwen4 (n_embd 256, hyper-connection low rank 32, an 8 x 32 n-gram embedding; Q8_0,
    /// BF16, F16 and Q5_0 tensors like the 35B) with random weights, from <see cref="Qwen4Tiny"/>'s metadata
    /// (Data/gen_qwen4_wide.py). llama.cpp loads it with its PLE layer.</summary>
    public static string Qwen4Wide => Path.Combine(ModelsDir, "tiny-qwen4-moe", "tiny-qwen4-wide.gguf");

    /// <summary><see cref="Qwen4Wide"/> without its PLE layer.</summary>
    public static string Qwen4WideNoPle => Path.Combine(ModelsDir, "tiny-qwen4-moe", "tiny-qwen4-wide-nople.gguf");

    /// <summary><see cref="Qwen4Wide"/> with F32 matrices (the embedding and n-gram table stay quantized): the CPU
    /// path multiplies in fp32 like the GPU, so the two compare tightly.</summary>
    public static string Qwen4WideF32 => Path.Combine(ModelsDir, "tiny-qwen4-moe", "tiny-qwen4-wide-f32.gguf");

    /// <summary><see cref="Qwen4WideF32"/> requantized by llama-quantize with MXFP4_MOE: MXFP4 routed experts, Q8_0
    /// elsewhere.</summary>
    public static string Qwen4WideMxfp4 => Path.Combine(ModelsDir, "tiny-qwen4-moe", "tiny-qwen4-wide-MXFP4_MOE.gguf");

    /// <summary>The low-bit quant mixes of Qwen3-0.6B (<see cref="Qwen3_06B"/> requantized by llama-quantize with an
    /// imatrix of Data/parity_corpus.txt), by llama-quantize's name.</summary>
    public static readonly string[] Qwen3_06BQuants =
        ["Q2_K", "Q3_K_M", "Q4_1", "Q5_1", "IQ4_NL", "IQ4_XS", "IQ3_XXS", "IQ3_M", "IQ2_XXS", "IQ2_XS", "IQ2_M"];

    /// <summary>Qwen3-0.6B in quant mix <paramref name="quant"/> (one of <see cref="Qwen3_06BQuants"/>, or Q4_K_M).</summary>
    public static string Qwen3_06BQuant(string quant) => Path.Combine(ModelsDir, "qwen3-0.6b-quants", $"Qwen3-0.6B-{quant}.gguf");

    /// <summary>bartowski/Qwen_Qwen4-35B-A3B-GGUF, Q4_K_M (qwen4exp: hyper-connections, QSA, a 14 GB n-gram table).</summary>
    public static string Qwen4_35B_A3B => Path.Combine(ModelsDir, "Qwen4-35B-A3B-Q4_K_M.gguf");

    /// <summary>An uncensored fine-tune of Qwen4-35B-A3B (AtomicChat, Q4_K_M in 2 shards; the first shard's path), with
    /// BF16 n-gram conv taps and indexer projections and Q8_0 MTP experts.</summary>
    public static string Qwen4_35B_A3BUncensored =>
        Path.Combine(ModelsDir, "AtomicChat", "Qwen4-35B-A3B-Uncensored-AD-Q4_K_M-00001-of-00002.gguf");

    /// <summary>AtomicChat's two LoRA adapters beside <see cref="Qwen4_35B_A3BUncensored"/>: the Repair LoRA
    /// (output.weight, rank 8, F16) for that model, and the uncensoring LoRA (rank 1, F32; attention and DeltaNet
    /// outputs, shared and routed experts' down, one PLE value and the embedding) for <see cref="Qwen4_35B_A3B"/> at
    /// scale 1.8. Optional: not in <see cref="All"/>.</summary>
    public static string Qwen4RepairLora => Path.Combine(ModelsDir, "AtomicChat", "Qwen4-35B-A3B-Uncensored-Repair-LoRA.gguf");

    public static string Qwen4UncensoredLora => Path.Combine(ModelsDir, "AtomicChat", "Qwen4-35B-A3B-Uncensored-LoRA.gguf");

    /// <summary>The script that builds the generated models (<see cref="Generated"/>).</summary>
    public const string GenerateScript = @"tools\gen-test-models.ps1";

    /// <summary>The models built by <see cref="GenerateScript"/> rather than downloaded.</summary>
    public static IReadOnlyList<string> Generated => [Qwen4Tiny, Qwen4TinyNoPle, Qwen4Wide, Qwen4WideNoPle, Qwen4WideF32];

    /// <summary>The small downloaded models and the generated ones (<see cref="ModelTier.Small"/>).</summary>
    public static IReadOnlyList<string> Small =>
    [
        .. Generated, Qwen3_06B, Qwen35_08B, Qwen35_08BMmproj, Qwen35_08BMmprojF16, Qwen4WideMxfp4, Qwen25_05B, Llama32_1B,
        Granite42_3B,
        .. Qwen3_06BQuants.Select(Qwen3_06BQuant), Qwen3_06BQuant("Q4_K_M"),
    ];

    /// <summary>Every test model (<see cref="ModelTier.All"/>).</summary>
    public static IReadOnlyList<string> All =>
        [.. Small, Qwen3_8B, Qwen35_9B, Qwen3_30B_A3B, Qwen35_35B_A3B, Qwen4_35B_A3B, Qwen4Mmproj];

    /// <summary>The llama.cpp tools the reference tests run.</summary>
    public static IReadOnlyList<string> Tools => ["llama-perplexity.exe", "llama-mtmd-cli.exe"];

    /// <summary>The smallest tier <paramref name="path"/> belongs to (<see cref="ModelTier.All"/> for a file not
    /// listed).</summary>
    public static ModelTier TierOf(string path) =>
        Generated.Contains(path, StringComparer.OrdinalIgnoreCase) ? ModelTier.Generated
        : Small.Contains(path, StringComparer.OrdinalIgnoreCase) ? ModelTier.Small
        : ModelTier.All;

    /// <summary>Whether DLLM_REQUIRE makes a missing <paramref name="path"/> a failure.</summary>
    public static bool IsRequired(string path) => TestEnvironment.RequiredTier is ModelTier t && TierOf(path) <= t;

    /// <summary>Why a test needing <paramref name="path"/> cannot run, or null when the file exists.</summary>
    public static string? MissingReason(string path) => File.Exists(path) ? null
        : Generated.Contains(path, StringComparer.OrdinalIgnoreCase) ? $"{path} not found: run {GenerateScript}"
        : $"{path} not found";

    /// <summary>Skips when the model is absent; fails instead when DLLM_REQUIRE names its tier (or a larger one), so a
    /// machine meant to run those tests cannot pass by skipping.</summary>
    public static string Require(string path)
    {
        if (MissingReason(path) is string reason)
        {
            Assert.False(IsRequired(path), $"{reason} (DLLM_REQUIRE={TestEnvironment.RequiredTier.ToString()!.ToLowerInvariant()})");
            Skip.If(true, reason);
        }
        return path;
    }

    /// <summary>Skips when the llama.cpp tool is absent; fails instead with DLLM_REQUIRE=all.</summary>
    public static string RequireTool(string name)
    {
        if (ToolMissingReason(name) is string reason)
        {
            Assert.False(TestEnvironment.RequiredTier == ModelTier.All, $"{reason} (DLLM_REQUIRE=all)");
            Skip.If(true, reason);
        }
        return Path.Combine(LlamaBin!, name);
    }

    /// <summary>Why the llama.cpp tool <paramref name="name"/> cannot run, or null when it exists.</summary>
    public static string? ToolMissingReason(string name) =>
        LlamaBin is not string bin ? "llama.cpp tools not found: set DLLM_LLAMA_BIN or build llama.cpp next to the repository"
        : File.Exists(Path.Combine(bin, name)) ? null
        : $"{Path.Combine(bin, name)} not found";

    public static string DataFile(string name) => Path.Combine(AppContext.BaseDirectory, "Data", name);

    public static string RepoRoot() => TryRepoRoot() ?? throw new DirectoryNotFoundException("Repository root not found");

    private static string? TryRepoRoot()
    {
        string? dir = AppContext.BaseDirectory;
        while (dir != null && !File.Exists(Path.Combine(dir, "DirectLLM.slnx")))
        {
            dir = Path.GetDirectoryName(dir);
        }
        return dir;
    }

    /// <summary>The first <c>llama.cpp\build\bin</c> beside the repository root or beside one of its parents.</summary>
    private static string? FindSiblingLlamaBin()
    {
        for (string? dir = TryRepoRoot(); dir != null; dir = Path.GetDirectoryName(dir))
        {
            string? parent = Path.GetDirectoryName(dir);
            if (parent == null)
            {
                break;
            }
            string bin = Path.Combine(parent, "llama.cpp", "build", "bin");
            if (Directory.Exists(bin))
            {
                return bin;
            }
        }
        return null;
    }
}
