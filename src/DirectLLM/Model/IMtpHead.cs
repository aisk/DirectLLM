namespace DirectLLM.Model;

/// <summary>The multi-token-prediction (nextn) draft head: the MTP layer stored after the trunk (blk.{n_layer}) with
/// its input projection and its own head norm, over the trunk head's matrix (<see cref="IDraftProjection"/>). It runs
/// on the CPU (<see cref="Cpu.CpuMtpHead"/>) or on the GPU (<see cref="Gpu.GpuMtpHead"/>).
///
/// A row at position p reads the token at p and the trunk's feature of position p - 1 (the hidden state that
/// predicted that token): x = eh_proj · [enorm(embd(token)); hnorm(h)], then the layer's attention (over its own KV
/// cache, <see cref="CreateCache"/>) and FFN, then the head norm and the projection give a guess for position p + 1.
/// The layer's output feature can stand in for the trunk's to chain another step (ds4, llama.cpp).
///
/// Features live in the head's own store, on its device, and are addressed by slot (<see cref="FeatureSlots"/>), so
/// the trunk's hidden state reaches a GPU head without a readback.</summary>
internal interface IMtpHead : IDisposable
{
    /// <summary>The MTP layer's number (n_layer).</summary>
    int Layer { get; }

    /// <summary>"cpu" or "gpu": where the layer runs.</summary>
    string Device { get; }

    /// <summary>Floats per feature row (the trunk's hidden width).</summary>
    int FeatureWidth { get; }

    /// <summary>Most rows per <see cref="Run"/>.</summary>
    int MaxRows { get; }

    /// <summary>Slots of the feature store: [0, FeatureSlots). Slot -1 reads as zeros.</summary>
    int FeatureSlots { get; }

    IDraftProjection Projection { get; }

    /// <summary>A KV cache of the MTP layer, positions as in the trunk's cache.</summary>
    KvCache CreateCache(int capacity);

    /// <summary>The draft head's input features of the trunk's final hidden state (Qwen3.5: output_norm; Qwen4: as
    /// is): the <see cref="HiddenState.NTokens"/> rows of <paramref name="hidden"/> into slots [slot, slot + n). The
    /// state is read where it is (the GPU head copies it in VRAM).</summary>
    void StoreFeatures(HiddenState hidden, int slot);

    /// <summary>Copies the feature in slot <paramref name="from"/> to slot <paramref name="to"/>.</summary>
    void MoveFeature(int from, int to);

    /// <summary>A host copy of the features in slots [0, <paramref name="count"/>): the store is the model's, so a
    /// speculator set aside while another runs takes its rows with it. The GPU head reads back submitted work: the
    /// caller submits the open list first.</summary>
    float[] SaveFeatures(int count);

    /// <summary>Puts <paramref name="features"/> (<see cref="SaveFeatures"/>) back into the slots from 0 on. The GPU head
    /// uploads: the caller submits the open list first.</summary>
    void LoadFeatures(ReadOnlySpan<float> features);

    /// <summary>Runs the MTP layer over <paramref name="tokens"/> at positions [kv.Length, kv.Length + n), row i with
    /// the feature in slot <paramref name="slots"/>[i] (-1: zeros), and appends them to <paramref name="kv"/>.
    /// <paramref name="decode"/>: a draft step (a few rows).</summary>
    void Run(ReadOnlySpan<int> tokens, ReadOnlySpan<int> slots, KvCache kv, bool decode, CancellationToken ct = default);

    /// <summary><see cref="Run"/> for rows only later rows read (a prompt's, the catch-up of plain decode steps): the
    /// same KV, but the rows' outputs are not kept, so <see cref="Feature"/> and <see cref="Draft"/> have no rows to
    /// read until the next Run. The CPU head computes only the KV (its layer's attention output and FFN, most of its
    /// cost, feed nothing but a draft from that row); the GPU head runs the whole layer.</summary>
    void Fill(ReadOnlySpan<int> tokens, ReadOnlySpan<int> slots, KvCache kv, CancellationToken ct = default);

    /// <summary>The output feature of row <paramref name="row"/> of the last <see cref="Run"/> into slot
    /// <paramref name="slot"/>: the input of a chained step at the next position.</summary>
    void Feature(int row, int slot);

    /// <summary>The draft for the position after row <paramref name="row"/> of the last <see cref="Run"/>: the head
    /// norm, then the projection's argmax.</summary>
    int Draft(int row);
}

/// <summary>Sizes shared by the draft heads and <see cref="Runtime.MtpSpeculator"/>.</summary>
internal static class MtpHeads
{
    /// <summary>Trunk rows of a batch up to this many are kept for the next draft step (a decode or verify step);
    /// larger batches (prompt batches) run their MTP rows at once.</summary>
    public const int DeferredRows = Runtime.SpeculativeOptions.MaxDepth + 1;

    /// <summary>Feature slots a speculator needs with trunk batches of up to <paramref name="maxBatch"/> rows: the kept
    /// rows of earlier steps (a speculator catches up before they and a batch would overflow, and keeps at least
    /// 2 x <see cref="DeferredRows"/>), a batch, and the chained feature.</summary>
    public static int FeatureSlotsFor(int maxBatch) => Math.Max(1, maxBatch) + 2 * DeferredRows + 1;
}
