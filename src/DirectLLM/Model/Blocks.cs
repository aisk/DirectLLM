using DirectLLM.Runtime;

namespace DirectLLM.Model;

public enum BlockKind
{
    Attention,
    Ffn,
    Moe,
}

/// <summary>The fp32 hidden state [n_tokens x n_embd] in host memory: the only contract between devices.
/// Pinned, so executors may take pointers to it.</summary>
public sealed class HiddenState
{
    public float[] Data { get; private set; }
    public int NTokens { get; private set; }
    public int NEmbd { get; }

    public HiddenState(int maxTokens, int nEmbd)
    {
        NEmbd = nEmbd;
        Data = GC.AllocateArray<float>(Math.Max(1, maxTokens) * nEmbd, pinned: true);
    }

    public int Capacity => Data.Length / NEmbd;

    public void Resize(int nTokens)
    {
        if (nTokens > Capacity)
        {
            Data = GC.AllocateArray<float>(nTokens * NEmbd, pinned: true);
        }
        NTokens = nTokens;
    }

    public Span<float> Row(int t) => Data.AsSpan(t * NEmbd, NEmbd);

    public Span<float> Span => Data.AsSpan(0, NTokens * NEmbd);

    public unsafe float* Pointer => (float*)System.Runtime.CompilerServices.Unsafe.AsPointer(ref Data[0]);
}

/// <summary>What a block needs besides the hidden state: where the batch sits in the sequence and the session's KV cache.</summary>
public readonly record struct BlockContext(int Pos0, KvCache Kv, CancellationToken Cancellation);

/// <summary>One block of one layer on one device. The seam between devices: a block reads and updates the
/// hidden state in place (including its residual add); everything else is the implementation's business.</summary>
public interface IBlockExecutor : IDisposable
{
    int Layer { get; }
    BlockKind Kind { get; }

    /// <summary>Device name for reports, e.g. "cpu".</summary>
    string Device { get; }

    void Run(HiddenState hidden, in BlockContext ctx);
}

/// <summary>An attention block also creates the KV storage of its layer, on its own device.</summary>
public interface IAttentionBlock : IBlockExecutor
{
    IKvLayer CreateKvLayer(int capacity);
}

/// <summary>KV storage of one layer, owned by the device the layer runs on.</summary>
public interface IKvLayer : IDisposable
{
    int Capacity { get; }
    string Device { get; }
    long Bytes { get; }
}

/// <summary>Token embedding lookup (get_rows) into the hidden state.</summary>
public interface IEmbedding
{
    void Lookup(ReadOnlySpan<int> tokens, HiddenState hidden);
}

/// <summary>Final norm and output projection.</summary>
public interface IOutputHead : IDisposable
{
    /// <summary>Writes logits [rows.Length x vocab] for the given hidden rows.</summary>
    void Logits(HiddenState hidden, ReadOnlySpan<int> rows, Span<float> logits);
}
