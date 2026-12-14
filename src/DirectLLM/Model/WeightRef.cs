using DirectLLM.Gguf;

namespace DirectLLM.Model;

/// <summary>A 2-D weight matrix in GGUF layout: <see cref="Rows"/> rows (outputs) of <see cref="Cols"/> elements (inputs),
/// each row a contiguous run of quant blocks. Points into the memory-mapped file (zero copy).</summary>
internal readonly unsafe struct WeightRef
{
    public string Name { get; }
    public GgmlType Type { get; }
    public int Cols { get; }
    public int Rows { get; }
    public long RowBytes { get; }
    public byte* Data { get; }

    public WeightRef(string name, GgmlType type, int cols, int rows, byte* data)
    {
        Name = name;
        Type = type;
        Cols = cols;
        Rows = rows;
        RowBytes = GgmlTypeInfo.RowSize(type, cols);
        Data = data;
    }

    public long ByteSize => RowBytes * Rows;

    public byte* Row(int r) => Data + r * RowBytes;

    /// <summary>A 2-D tensor (or a 1-D vector as one row).</summary>
    public static WeightRef From(GgufFile file, GgufTensor t)
    {
        if (t.Dims.Length > 2)
        {
            throw new InvalidDataException($"{t.Name} has {t.Dims.Length} dims; use Expert()");
        }
        return new WeightRef(t.Name, t.Type, checked((int)t.Ne(0)), checked((int)t.Ne(1)), file.TensorData(t));
    }

    /// <summary>Expert <paramref name="e"/> of a 3-D expert tensor {n_in, n_out, n_expert}.</summary>
    public static WeightRef Expert(GgufFile file, GgufTensor t, int e)
    {
        if (t.Dims.Length != 3 || e < 0 || e >= t.Dims[2])
        {
            throw new ArgumentOutOfRangeException(nameof(e), $"{t.Name}: expert {e} out of range");
        }
        int cols = checked((int)t.Dims[0]);
        int rows = checked((int)t.Dims[1]);
        long stride = GgmlTypeInfo.RowSize(t.Type, cols) * rows;
        return new WeightRef($"{t.Name}[{e}]", t.Type, cols, rows, file.TensorData(t) + e * stride);
    }

    public override string ToString() => $"{Name} {Type} {Cols}x{Rows}";
}
