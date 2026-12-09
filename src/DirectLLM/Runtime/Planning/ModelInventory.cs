using DirectLLM.Gguf;
using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>Bytes per tensor class, read from GGUF headers only (no weights are touched). GPU sizes include the
/// weight arena's padding (<see cref="GpuArena.Footprint"/>), so they match what the GPU blocks allocate.</summary>
public sealed record ModelInventory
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
    /// norm + router. With <see cref="HeadArenaRequests"/> the solver simulates the arena
    /// (<see cref="GpuArena.Simulate"/>) instead of summing <see cref="AttentionBytes"/> etc., which counts the
    /// space wasted at the end of each 1 GiB chunk. Null: sum the footprints.</summary>
    public ulong[][]? LayerArenaRequests { get; init; }

    /// <summary>Arena requests of the output head (output_norm, matrix), uploaded after every layer.</summary>
    public ulong[]? HeadArenaRequests { get; init; }

    /// <summary>Whether the output head's matrix type has a GPU kernel.</summary>
    public bool HeadGpuSupported { get; init; } = true;

    /// <summary>Bytes of each dense layer's weights in the prefill stream's layer buffer
    /// (<see cref="GpuLayerStream.LayerBytes"/>; 0 = the layer cannot be streamed). Null: the attention and FFN
    /// footprints.</summary>
    public ulong[]? StreamLayerBytes { get; init; }

    /// <summary>Stream buffer bytes for layer <paramref name="i"/> (0 when it cannot be streamed).</summary>
    public ulong StreamBytes(int i) => Config.IsMoe ? 0 : StreamLayerBytes?[i] ?? AttentionBytes[i] + FfnBytes[i];

    public int Layers => Config.LayerCount;

    /// <summary>VRAM of one session's state for layer <paramref name="layer"/> at a context of
    /// <paramref name="contextSize"/>: its KV cache, or for a Gated DeltaNet layer of a hybrid model its recurrent
    /// state with checkpoints (independent of the context).</summary>
    public ulong SessionBytes(int layer, int contextSize) =>
        Config.IsQwen4 ? GpuQwen4Blocks.SessionBytes(Config, layer, contextSize)
        : Config.IsHybrid ? GpuQwen35Blocks.SessionBytes(Config, layer, contextSize)
        : GpuKvLayer.BytesFor(contextSize, Config.KvDim);

    /// <summary>Qwen4's n-gram table (per_layer_token_embd): it stays in the mmap and only the rows a token hashes
    /// to are read (16 per token for Qwen4-35B-A3B), so it is neither VRAM nor RAM the plan reserves; 0 without
    /// one.</summary>
    public ulong PleTableBytes { get; init; }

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

    /// <summary>VRAM of the weight arena holding the first <paramref name="gpuLayers"/> layers (and the head):
    /// simulated chunking when the request lists are known, else the sum of footprints.</summary>
    public ulong ArenaBytes(int gpuLayers, bool withHead)
    {
        if (LayerArenaRequests is { } layers && HeadArenaRequests is { } head)
        {
            if (gpuLayers == 0 && !withHead)
            {
                return 0;
            }
            IEnumerable<ulong> requests = layers.Take(gpuLayers).SelectMany(r => r);
            return GpuArena.Simulate(withHead ? requests.Concat(head) : requests);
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

    /// <summary>The head's VRAM besides its arena weights: the normalized-rows and logits buffers.</summary>
    public ulong HeadBufferBytes(int maxBatch)
    {
        int rows = Math.Min(GpuOutputHead.RowsPerPass, Math.Max(1, maxBatch));
        return (ulong)rows * (ulong)Config.EmbeddingLength * 4 + (ulong)rows * (ulong)HeadRows * 4;
    }

    public ulong TotalExpertBytes => (ulong)Config.ExpertCount * ExpertBytes.Aggregate(0UL, (s, b) => s + b);

    public static ModelInventory FromGguf(GgufFile f)
    {
        ModelConfig c = ModelArchitectures.ReadConfig(f);
        int n = c.LayerCount;
        var attn = new ulong[n];
        var ffn = new ulong[n];
        var moe = new ulong[n];
        var expert = new ulong[n];
        var slot = new ulong[n];
        var supported = new bool[n];
        var requests = new ulong[n][];
        var stream = new ulong[n];
        for (int i = 0; i < n; i++)
        {
            if (c.IsQwen4)
            {
                // Qwen4: the hyper-connection mixers are part of each block; the n-gram embedding's weights belong to
                // its layer's attention block, its table to the mmap (PleTableBytes).
                ulong[] attnReq = GpuQwen4Blocks.AttentionArenaRequests(f, c, i).ToArray();
                ulong[] ffnReq = GpuQwen4Blocks.FfnArenaRequests(f, c, i).ToArray();
                attn[i] = attnReq.Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));
                moe[i] = ffnReq.Aggregate(0UL, (s, r) => s + GpuArena.Footprint(r));
                requests[i] = attnReq.Concat(ffnReq).ToArray();
                ExpertSlotLayout ql = ExpertSlotLayout.Of(f, i, c);
                expert[i] = ql.Bytes;
                slot[i] = ql.SlotBytes;
                supported[i] = ql.GpuSupported(c);
                continue;
            }
            // Hybrid (Qwen3.5) layers are not streamed: the prefill stream knows only Qwen3's attention block.
            stream[i] = c.IsMoe || c.IsHybrid ? 0 : GpuLayerStream.LayerBytes(f, c, i);
            IEnumerable<ulong> attnRequests = c.IsHybrid
                ? GpuQwen35Blocks.ArenaRequests(f, c, i)
                : GpuAttnBlock.ArenaRequests(f, c, i);
            attn[i] = c.IsHybrid ? GpuQwen35Blocks.WeightBytes(f, c, i) : GpuAttnBlock.WeightBytes(f, i);
            requests[i] = attnRequests
                .Concat(c.IsMoe
                    ? GpuPreNormBlock.ArenaRequests(c, GpuSharedExpertBody.MoeArenaRequests(f, c, i))
                    : GpuFfnBlock.ArenaRequests(f, c, i)).ToArray();
            if (c.IsMoe)
            {
                // Norm, router and (Qwen3.5) the shared expert: read by every token like the dense weights.
                moe[i] = GpuPreNormBlock.FfnNormBytes(f, c, i) + GpuMoeBody.SharedWeightBytes(f, c, i) +
                         (c.HasSharedExpert ? GpuSharedExpertBody.WeightBytes(f, c, i) : 0);
                ExpertSlotLayout l = ExpertSlotLayout.Of(f, i, c);
                expert[i] = l.Bytes;
                slot[i] = l.SlotBytes;
                supported[i] = l.GpuSupported(c);
            }
            else
            {
                ffn[i] = GpuFfnBlock.WeightBytes(f, c, i);
            }
        }
        GgufTensor head = f.FindTensor("output.weight") ?? f.GetTensor("token_embd.weight");
        ulong[] headRequests = c.IsQwen4
            ? GpuQwen4Blocks.HeadArenaRequests(f, c).ToArray()
            : GpuOutputHead.ArenaRequests(f, c).ToArray();
        return new ModelInventory
        {
            Config = c,
            AttentionBytes = attn,
            FfnBytes = ffn,
            MoeSharedBytes = moe,
            ExpertBytes = expert,
            ExpertSlotBytes = slot,
            ExpertGpuSupported = supported,
            HeadTensorBytes = (ulong)head.ByteSize,
            HeadRows = checked((int)head.Ne(1)),
            EmbeddingBytes = (ulong)f.GetTensor("token_embd.weight").ByteSize,
            FileBytes = (ulong)new FileInfo(f.Path).Length,
            LayerArenaRequests = requests,
            HeadArenaRequests = headRequests,
            HeadGpuSupported = GpuOutputHead.Supported(f, c),
            StreamLayerBytes = stream,
            PleTableBytes = c.Qwen4?.HasPle == true ? (ulong)f.GetTensor("per_layer_token_embd.weight").ByteSize : 0,
        };
    }

    /// <summary>Output head VRAM: weights, norm and the logits/normalized-row buffers (as <see cref="GpuOutputHead"/>).</summary>
    public ulong HeadGpuBytes(int maxBatch)
    {
        int rows = Math.Min(GpuOutputHead.RowsPerPass, Math.Max(1, maxBatch));
        return GpuArena.Footprint(HeadTensorBytes) + GpuArena.Footprint((ulong)Config.EmbeddingLength * 4) +
               (ulong)rows * (ulong)Config.EmbeddingLength * 4 + (ulong)rows * (ulong)HeadRows * 4;
    }

    /// <summary>Largest expert (gate + up + down) of any layer: the host arena's slot size.</summary>
    public ulong MaxExpertBytes => ExpertBytes.Length > 0 ? ExpertBytes.Max() : 0;

    /// <summary>Weight bytes read per decoded token by layer <paramref name="i"/> (attention + dense FFN or router +
    /// k experts).</summary>
    public ulong ActiveBytes(int i) => AttentionBytes[i] + FfnBytes[i] + MoeSharedBytes[i] +
                                       (ulong)Config.ExpertUsedCount * ExpertBytes[i];
}
