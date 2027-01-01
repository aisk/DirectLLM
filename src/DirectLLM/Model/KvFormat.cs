using DirectLLM.Runtime;

namespace DirectLLM.Model;

/// <summary>How a KV cache stores the values of a row.</summary>
internal enum KvCoding
{
    F16,

    /// <summary>int8 with fp16 scales.</summary>
    Q8,
}

/// <summary>The format of the K rows or of the V rows of a cache. A row is self-contained: its KV heads one after the
/// other, each its scales (fp16, zero-padded to 4 bytes), then its values.</summary>
/// <param name="Id">Names the format in <see cref="Runtime.PrefixCache.SnapshotIdentity.KvFormat"/>: another coding or
/// row layout needs another id.</param>
/// <param name="ScaleBlock">Values that share a scale; 0: the whole head. Only <see cref="Scales"/> reads it.</param>
/// <param name="Rotation">Values the Walsh-Hadamard rotation before the coding spans; 0: none, -1: the whole head.</param>
internal sealed record KvFormat(string Id, KvCoding Coding, int ScaleBlock, int Rotation)
{
    public const string F16Id = "f16";

    public static KvFormat F16 { get; } = new(F16Id, KvCoding.F16, 0, 0);

    /// <summary>int8, a scale per head. The id does not name the rotation, which follows from K or V and the head size
    /// (<see cref="RotationBlock"/>): another rule needs another id, or stored rows would be read wrong.</summary>
    public static KvFormat Q8Head(int rotation) => new("q8h", KvCoding.Q8, 0, rotation);

    /// <summary>Values the rotation of a head of <paramref name="headDim"/> spans, a power of two; 0: none, as for every
    /// head whose size is not a multiple of 64.</summary>
    public int RotationBlock(int headDim) => Rotation == 0 || headDim % 64 != 0 ? 0
        : Rotation > 0 ? Rotation : headDim & -headDim;

    /// <summary>Scales of one head of <paramref name="headDim"/> values.</summary>
    public int Scales(int headDim) => Coding == KvCoding.F16 ? 0 : ScaleBlock == 0 ? 1 : (headDim + ScaleBlock - 1) / ScaleBlock;

    /// <summary>Where a head's values start, after its scales.</summary>
    public int ValueOffset(int headDim) => (Scales(headDim) * 2 + 3) / 4 * 4;

    /// <summary>Whether attention kernels read heads of <paramref name="headDim"/> values in this format, the CPU's and the
    /// GPU's (attn.hlsl, for the head sizes the GPU takes at all): fp16, or int8 with a scale per head and a rotation over
    /// blocks of a power of two, at least 64, that divide the head.</summary>
    public bool HasKernels(int headDim) => Coding == KvCoding.F16 ||
        (Coding == KvCoding.Q8 && ScaleBlock == 0 && headDim % 64 == 0 &&
         (Rotation is 0 or -1 || (Rotation >= 64 && (Rotation & (Rotation - 1)) == 0 && headDim % Rotation == 0)));

    /// <summary>Bytes of one head in a row.</summary>
    public int HeadBytes(int headDim) => ValueOffset(headDim) + (Coding == KvCoding.F16 ? headDim * 2 : headDim);
}

/// <summary>The formats of a cache's K and V rows: one pair for every attention layer of a model, the MTP head's
/// included, on every device.</summary>
internal sealed record KvFormats(KvFormat K, KvFormat V)
{
    public static KvFormats F16 { get; } = new(KvFormat.F16, KvFormat.F16);

    /// <summary>int8 with a scale per head: K rotated over the head, V over blocks of 64.</summary>
    public static KvFormats Q8Head { get; } = new(KvFormat.Q8Head(-1), KvFormat.Q8Head(64));

    /// <summary>The formats of a model with heads of <paramref name="headDim"/> values that was asked for
    /// <paramref name="type"/>, on every device: fp16 where <see cref="Refusal"/> says why. Only this falls back; a layer
    /// given formats without kernels refuses them (<see cref="Require"/>).</summary>
    public static KvFormats For(KvType type, int headDim) =>
        type == KvType.Q8 && Refusal(type, headDim) is null ? Q8Head : F16;

    /// <summary>Why a model with heads of <paramref name="headDim"/> values keeps fp16 although <paramref name="type"/>
    /// was asked for (<see cref="KvFormat.HasKernels"/>); null when it does not.</summary>
    public static string? Refusal(KvType type, int headDim) =>
        type == KvType.Q8 && !Q8Head.HasKernels(headDim) ? $"q8 asked: head dim {headDim} is not a multiple of 64" : null;

    private bool HasKernels(int headDim) => K.HasKernels(headDim) && V.HasKernels(headDim);

    /// <summary>Throws unless both formats have kernels for heads of <paramref name="headDim"/> values.</summary>
    public void Require(int headDim)
    {
        if (!HasKernels(headDim))
        {
            throw new NotSupportedException($"no attention kernel reads KV rows {Id} with head_dim {headDim}");
        }
    }

    /// <summary>The type as <c>--kv-type</c> writes it: "f16" or "q8".</summary>
    public string Name => K.Coding == KvCoding.Q8 || V.Coding == KvCoding.Q8 ? "q8" : "f16";

    public string Id => K.Id == V.Id ? K.Id : $"{K.Id}+{V.Id}";
}
