using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>Bytes per tensor class, read from GGUF headers only (no weights are touched). GPU sizes include the
/// weight arena's padding (<see cref="GpuArena.Footprint"/>), so they match what the GPU blocks allocate.</summary>
internal sealed record ModelInventory
{
    public required ModelConfig Config { get; init; }

    /// <summary>Attention weights + norms per layer (GPU footprint).</summary>
    public required ulong[] AttentionBytes { get; init; }

    /// <summary>Dense FFN weights + norm per layer (GPU footprint; 0 for MoE).</summary>
    public required ulong[] FfnBytes { get; init; }

    /// <summary>MoE norm + router per layer (GPU footprint; 0 for dense).</summary>
    public required ulong[] MoeSharedBytes { get; init; }

    /// <summary>Bytes of one routed expert (gate + up + down) per layer, in the file.</summary>
    public required ulong[] ExpertBytes { get; init; }

    /// <summary>Weights each token multiplies in layer <c>i</c> outside the routed experts (the elements of
    /// its matrices), from the GGUF's tensor shapes; null for inventories without them (estimated from the bytes).</summary>
    public long[]? LayerParams { get; init; }

    /// <summary>VRAM slot stride of one expert per layer (<see cref="ExpertSlotLayout.SlotBytes"/>).</summary>
    public required ulong[] ExpertSlotBytes { get; init; }

    /// <summary>Whether the GPU expert kernels support each layer's expert types.</summary>
    public required bool[] ExpertGpuSupported { get; init; }

    /// <summary>Output head tensor (output.weight, or token_embd when tied) bytes and rows.</summary>
    public required ulong HeadTensorBytes { get; init; }

    public required int HeadRows { get; init; }

    public required ulong EmbeddingBytes { get; init; }

    public required ulong FileBytes { get; init; }

    /// <summary>Weight-arena requests (raw tensor bytes, in upload order) per layer: attention, then dense FFN or MoE
    /// norm + router. With <see cref="HeadArenaRequests"/> the solver counts the arena the
    /// build creates for them (<see cref="GpuArena.Committed"/>) instead of summing <see cref="AttentionBytes"/> etc.
    /// Null: sum the footprints.</summary>
    public ulong[][]? LayerArenaRequests { get; init; }

    /// <summary>Arena requests of the output head (output_norm, matrix), uploaded after every layer.</summary>
    public ulong[]? HeadArenaRequests { get; init; }

    /// <summary>Whether the output head's matrix type has a GPU kernel.</summary>
    public bool HeadGpuSupported { get; init; } = true;

    /// <summary>Bytes each dense layer needs of the prefill stream's buffer
    /// (<see cref="StreamedLayer.MaxPartBytes"/>; 0 = the layer cannot be streamed). Null: the attention and FFN
    /// footprints.</summary>
    public ulong[]? StreamLayerBytes { get; init; }

    /// <summary>Stream buffer bytes for layer <paramref name="i"/> (0 when it cannot be streamed).</summary>
    public ulong StreamBytes(int i) => Config.IsMoe ? 0 : StreamLayerBytes?[i] ?? AttentionBytes[i] + FfnBytes[i];

    /// <summary>VRAM the prefill stream keeps for the norms and biases of layer <paramref name="i"/>.</summary>
    public ulong StreamVectorBytes(int i) => (Manifest?.Layers[i].Stream?.Vectors ?? [])
        .Aggregate(0UL, (s, b) => s + GpuArena.Footprint(b));

    public int Layers => Config.LayerCount;

    /// <summary>The family's expert-cache hit-rate curve (<see cref="IModelArchitecture.ExpertHitCurve"/>).</summary>
    public ExpertHitCurve HitCurve { get; init; } = ExpertHitCurve.Default;

    /// <summary>VRAM of one session's state for layer <paramref name="layer"/> at a context of
    /// <paramref name="contextSize"/> (<see cref="LayerManifest.SessionBytes"/>: a KV cache, or a recurrent state
    /// with checkpoints, independent of the context). A sliding-window layer keeps the rows of its last positions
    /// (<see cref="Model.KvWindow"/>). Without a manifest (synthetic inventories): a KV cache.</summary>
    public ulong SessionBytes(int layer, int contextSize)
    {
        int rows = Model.KvWindow.RowsFor(contextSize, Config.WindowOf(layer), WindowReserve);
        return Manifest?.Layers[layer].SessionBytes(rows) ?? GpuKvLayer.BytesFor(rows, Config);
    }

    /// <summary>Positions behind the window that sliding-window layers keep.</summary>
    public int WindowReserve { get; init; } = Model.KvWindow.DefaultReserve;

    /// <summary>The weight manifest the byte classes, arena requests and kernel counts were read from (null: a
    /// synthetic inventory).</summary>
    public ModelManifest? Manifest { get; init; }

    /// <summary>Dependent GPU kernels per decoded token of each layer besides the routed experts
    /// (<see cref="LayerManifest.DecodeKernels"/>). Null: Qwen3's counts.</summary>
    public int[]? LayerKernels { get; init; }

    /// <summary>Dependent GPU kernels per decoded token of the head. Null: Qwen3's (norm, projection).</summary>
    public int? HeadKernels { get; init; }

    /// <summary>Qwen4's n-gram table (per_layer_token_embd): it stays in the mmap and only the rows a token hashes
    /// to are read (16 per token for Qwen4-35B-A3B), so it is neither VRAM nor RAM the plan reserves; 0 without
    /// one.</summary>
    public ulong PleTableBytes { get; init; }

    /// <summary>Rows of the n-gram table (<see cref="PleTableBytes"/>) a decoded token reads from the mmap: one per
    /// PLE head (<see cref="IModelArchitecture.PleRowsPerToken"/>); 0 without a table.</summary>
    public int PleRowsPerToken { get; init; }

    /// <summary>The family's decode time per CPU-path MoE layer beyond the calibrated call
    /// (<c>CpuExpertLayerSeconds</c>).</summary>
    public double CpuExpertLayerSeconds { get; init; }

    /// <summary>Host memory of the vision encoder (<see cref="Vision.VisionModel.PlanBytes"/>): the mmproj weights
    /// and the activations of the largest image; 0 without an mmproj. Counted whether the encoder runs on the CPU or
    /// the GPU (the GPU encoder falls back to the CPU when it cannot be built).</summary>
    public ulong VisionBytes { get; init; }

    /// <summary>VRAM of the vision encoder on the GPU (<see cref="Vision.GpuVisionEncoder.VramBytes"/>): its weights and
    /// the activations of the largest image; 0 without an mmproj or when the GPU kernels do not cover it.</summary>
    public ulong VisionVramBytes { get; init; }

    /// <summary>Host memory of the LoRA adapters' pairs as fp32 (<see cref="Adapters.LoraSet.HostBytes"/>); 0 without
    /// adapters.</summary>
    public ulong LoraBytes { get; init; }

    /// <summary>VRAM of the LoRA adapters' pairs when the layers they target are on the GPU
    /// (<see cref="Gpu.GpuLoraSet.PlanBytes"/>): reserved next to the weights of a plan with GPU layers.</summary>
    public ulong LoraVramBytes { get; init; }

    /// <summary>VRAM of <paramref name="sessions"/> sessions' state for the first <paramref name="layers"/> layers
    /// (see <see cref="SessionBytes(int, int)"/>).</summary>
    public ulong SessionBytes(int layers, int contextSize, int sessions)
    {
        ulong sum = 0;
        for (int i = 0; i < layers; i++)
        {
            sum += SessionBytes(i, contextSize);
        }
        return sum * (ulong)Math.Max(1, sessions);
    }

    /// <summary>Host bytes of one session's state parked by the prefix cache at <paramref name="tokens"/> positions
    /// (<see cref="PrefixCache.SessionSnapshot"/>): the KV rows of every attention layer (and of the MTP layer when
    /// <paramref name="mtp"/>), and per recurrent layer its live state and checkpoints (a recurrent layer's session
    /// bytes do not depend on the context and count every state copy; a sliding-window layer's stop growing too, but
    /// are rows).</summary>
    public ulong SnapshotBytes(int tokens, bool mtp)
    {
        ulong sum = 0;
        for (int i = 0; i < Layers; i++)
        {
            ulong at = SessionBytes(i, tokens);
            sum += Config.WindowOf(i) == 0 && at == SessionBytes(i, tokens + Model.KvCache.InitialPositions)
                ? at * (1 + Model.CheckpointRing<object>.MaxCheckpoints) / Model.CheckpointRing<object>.StateCopies
                : at;
        }
        if (mtp && Manifest?.Mtp is { } head)
        {
            sum += head.Layer.SessionBytes(tokens);
        }
        return sum;
    }

    /// <summary>Arena requests of the GPU MTP draft head (<see cref="MtpManifest.ArenaRequests"/>), uploaded after the
    /// head; null when the model has none or the GPU kernels do not cover it.</summary>
    public ulong[]? MtpArenaRequests { get; init; }

    /// <summary>VRAM of the GPU MTP draft head's resident experts (0 for a dense MTP layer).</summary>
    public ulong MtpExpertBytes { get; init; }

    /// <summary>Whether the MTP draft head can run on the GPU.</summary>
    public bool MtpGpuSupported => MtpArenaRequests is not null && Manifest?.Mtp is not null;

    /// <summary>VRAM of the GPU MTP draft head next to <paramref name="gpuLayers"/> layers and the head: its weights
    /// (the arena growth, chunking simulated), resident experts, KV for <paramref name="sessions"/> sessions of
    /// <paramref name="contextSize"/> tokens and its buffers.</summary>
    public ulong MtpBytes(int gpuLayers, int contextSize, int sessions, int maxBatch)
    {
        if (!MtpGpuSupported)
        {
            return 0;
        }
        ulong arena = ArenaBytes(gpuLayers, withHead: true, withMtp: true) - ArenaBytes(gpuLayers, withHead: true);
        return arena + MtpExpertBytes + MtpKvBytes(contextSize, sessions) + GpuMtpHead.BufferBytes(Config, maxBatch);
    }

    /// <summary>VRAM of the GPU MTP layer's KV for <paramref name="sessions"/> sessions of <paramref name="contextSize"/>
    /// tokens (part of <see cref="MtpBytes"/>; 0 without a GPU MTP layer).</summary>
    public ulong MtpKvBytes(int contextSize, int sessions) =>
        MtpGpuSupported ? Manifest!.Mtp!.Layer.SessionBytes(contextSize) * (ulong)Math.Max(1, sessions) : 0;

    /// <summary>VRAM of the weight arena holding the first <paramref name="gpuLayers"/> layers (and the head, and the
    /// MTP draft head after it): the packed layout when the request lists are known, else the sum of
    /// footprints.</summary>
    public ulong ArenaBytes(int gpuLayers, bool withHead, bool withMtp = false)
    {
        if (LayerArenaRequests is { } layers && HeadArenaRequests is { } head)
        {
            if (gpuLayers == 0 && !withHead)
            {
                return 0;
            }
            IEnumerable<ulong> requests = layers.Take(gpuLayers).SelectMany(r => r);
            if (withHead)
            {
                requests = requests.Concat(head);
            }
            if (withMtp && MtpArenaRequests is { } mtp)
            {
                requests = requests.Concat(mtp);
            }
            return GpuArena.Committed(requests.ToArray());
        }
        ulong w = 0;
        for (int i = 0; i < gpuLayers; i++)
        {
            w += AttentionBytes[i] + FfnBytes[i] + MoeSharedBytes[i];
        }
        if (withHead)
        {
            w += GpuArena.Footprint(HeadTensorBytes) + GpuArena.Footprint((ulong)Config.EmbeddingLength * 4);
        }
        return w;
    }

    /// <summary>The head's VRAM besides its arena weights: the normalized-rows and logits buffers, and with an MTP
    /// layer the draft projection's (<see cref="GpuDraftProjection"/>, at most a row and a vocabulary of logits; a GPU
    /// MTP layer is <see cref="MtpBytes"/>), so a speculative engine never takes VRAM the plan gave the expert
    /// cache.</summary>
    public ulong HeadBufferBytes(int maxBatch)
    {
        int rows = Math.Min(GpuOutputHead.RowsPerPass, Math.Max(1, maxBatch));
        ulong draft = Config.NextnLayers > 0 ? GpuDraftProjection.VramBytes(Config.EmbeddingLength, HeadRows) : 0;
        return (ulong)rows * (ulong)Config.EmbeddingLength * 4 + (ulong)rows * (ulong)HeadRows * 4 + draft;
    }

    public ulong TotalExpertBytes => (ulong)Config.ExpertCount * ExpertBytes.Aggregate(0UL, (s, b) => s + b);

    /// <param name="kv">The formats of the KV cache's rows; null: fp16.</param>
    public static ModelInventory FromGguf(GgufFile f, bool q4Planar = false, bool q4PlanarOutputs = true, Model.KvFormats? kv = null)
    {
        (IModelArchitecture arch, ModelConfig c) = ModelArchitectures.Resolve(f);
        c = c with { Kv = kv ?? Model.KvFormats.F16 };
        ModelManifest m = ModelManifest.Read(f, arch, c);
        if (q4Planar)
        {
            m = m.WithQ4Planar(f, q4PlanarOutputs);
        }
        int n = c.LayerCount;
        var attn = new ulong[n];
        var ffn = new ulong[n];
        var moe = new ulong[n];
        var expert = new ulong[n];
        var slot = new ulong[n];
        var supported = new bool[n];
        var stream = new ulong[n];
        var parameters = new long[n];
        for (int i = 0; i < n; i++)
        {
            LayerManifest l = m.Layers[i];
            foreach (WeightSpec w in l.Weights.Where(w => w.Form == WeightForm.Matrix))
            {
                foreach (string t in w.Tensors)
                {
                    GgufTensor tensor = f.GetTensor(t);
                    parameters[i] += tensor.Ne(0) * tensor.Ne(1) * tensor.Ne(2);
                }
            }
            foreach (WeightSpec w in l.Weights.Where(w => w.InArena))
            {
                ulong bytes = GpuArena.Footprint(w.ArenaBytes);
                switch (w.Role)
                {
                    case WeightRole.DenseFfn:
                        ffn[i] += bytes;
                        break;
                    case WeightRole.Router:
                        moe[i] += bytes;
                        break;
                    default:
                        attn[i] += bytes;
                        break;
                }
            }
            if (l.Ffn.HasExperts)
            {
                ExpertSlotLayout layout = ExpertSlotLayout.Of(f, i, c);
                expert[i] = layout.Bytes;
                slot[i] = layout.SlotBytes;
                supported[i] = layout.GpuSupported(c);
            }
            stream[i] = l.Stream?.MaxPartBytes ?? 0;
        }
        GgufTensor head = GpuOutputHead.Matrix(f);
        ulong HostBytes(WeightRole role) => m.Globals.Where(w => w.Role == role)
            .Aggregate(0UL, (s, w) => s + (ulong)f.GetTensor(w.Name).ByteSize);
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = attn,
            FfnBytes = ffn,
            MoeSharedBytes = moe,
            ExpertBytes = expert,
            LayerParams = parameters,
            ExpertSlotBytes = slot,
            ExpertGpuSupported = supported,
            HeadTensorBytes = (ulong)head.ByteSize,
            HeadRows = checked((int)head.Ne(1)),
            EmbeddingBytes = HostBytes(WeightRole.Embedding),
            FileBytes = (ulong)f.FileLength,
            LayerArenaRequests = m.Layers.Select(l => l.ArenaRequests.ToArray()).ToArray(),
            HeadArenaRequests = m.Head.ArenaRequests.ToArray(),
            HeadGpuSupported = m.HeadGpuSupported(f),
            StreamLayerBytes = stream,
            PleTableBytes = HostBytes(WeightRole.Ngram),
            Manifest = m,
            LayerKernels = m.Layers.Select(l => l.DecodeKernels).ToArray(),
            HeadKernels = m.Head.DecodeKernels,
            MtpArenaRequests = m.MtpGpuSupported(f) ? m.Mtp!.ArenaRequests.ToArray() : null,
            MtpExpertBytes = m.Mtp?.ExpertBytes ?? 0,
            HitCurve = arch.ExpertHitCurve,
            CpuExpertLayerSeconds = arch.CpuExpertLayerSeconds,
            PleRowsPerToken = arch.PleRowsPerToken(c),
        };
    }

    /// <summary>Largest expert (gate + up + down) of any layer: the host arena's slot size.</summary>
    public ulong MaxExpertBytes => ExpertBytes.Length > 0 ? ExpertBytes.Max() : 0;
}
