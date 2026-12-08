using System.Text;
using DirectLLM.Gguf;

namespace DirectLLM.Tests;

/// <summary>Malformed GGUF headers must fail with InvalidDataException (never overflow, cast or allocation errors).</summary>
public sealed class GgufFuzzTests : IDisposable
{
    private readonly string _path = Path.Combine(Path.GetTempPath(), $"dllm-fuzz-{Guid.NewGuid():N}.gguf");

    public void Dispose() => File.Delete(_path);

    /// <summary>Writes a small GGUF: a few kv pairs of several types and two F32 tensors, the last one ending at EOF.</summary>
    private sealed class Builder
    {
        public ulong? KeyLengthOverride;
        public ulong? ArrayCountOverride;
        public ulong? StringArrayCountOverride;
        public ulong? TensorOffsetOverride;
        public long? DimOverride;
        public long? KvCountOverride;
        public object Alignment = 32u;

        public byte[] Build()
        {
            var ms = new MemoryStream();
            var w = new BinaryWriter(ms);
            void Str(string s, ulong? lenOverride = null)
            {
                byte[] b = Encoding.UTF8.GetBytes(s);
                w.Write(lenOverride ?? (ulong)b.Length);
                w.Write(b);
            }
            w.Write(0x46554747u);
            w.Write(3u);
            w.Write(2L); // tensors
            w.Write(KvCountOverride ?? 4L);

            Str("general.architecture", KeyLengthOverride);
            w.Write((int)GgufValueType.String);
            Str("test");

            Str("general.alignment");
            switch (Alignment)
            {
                case uint u:
                    w.Write((int)GgufValueType.UInt32);
                    w.Write(u);
                    break;
                case string s:
                    w.Write((int)GgufValueType.String);
                    Str(s);
                    break;
                case ulong u:
                    w.Write((int)GgufValueType.UInt64);
                    w.Write(u);
                    break;
            }

            Str("test.ints");
            w.Write((int)GgufValueType.Array);
            w.Write((int)GgufValueType.Int32);
            w.Write(ArrayCountOverride ?? 3UL);
            w.Write(1);
            w.Write(2);
            w.Write(3);

            Str("test.strings");
            w.Write((int)GgufValueType.Array);
            w.Write((int)GgufValueType.String);
            w.Write(StringArrayCountOverride ?? 2UL);
            Str("a");
            Str("bc");

            // tensor infos
            Str("t0");
            w.Write(2u);
            w.Write(DimOverride ?? 4L);
            w.Write(2L);
            w.Write((int)GgmlType.F32);
            w.Write(0UL);

            Str("t1");
            w.Write(1u);
            w.Write(8L);
            w.Write((int)GgmlType.F32);
            w.Write(TensorOffsetOverride ?? 32UL);

            while (ms.Length % 32 != 0)
            {
                w.Write((byte)0);
            }
            w.Write(new byte[32 + 32]); // t0: 8 floats, t1: 8 floats
            return ms.ToArray();
        }
    }

    private GgufFile Open(byte[] bytes)
    {
        File.WriteAllBytes(_path, bytes);
        return GgufFile.Open(_path);
    }

    private void AssertInvalid(byte[] bytes)
    {
        File.WriteAllBytes(_path, bytes);
        Assert.Throws<InvalidDataException>(() => GgufFile.Open(_path).Dispose());
    }

    [Fact]
    public void ParsesSynthesizedFile()
    {
        using GgufFile f = Open(new Builder().Build());
        Assert.Equal("test", f.GetString("general.architecture"));
        Assert.Equal([1, 2, 3], f.GetArray<int>("test.ints"));
        Assert.Equal(["a", "bc"], f.GetArray<string>("test.strings"));
        Assert.Equal(2, f.Tensors.Count);
        Assert.Equal(32, f.GetTensor("t0").ByteSize);
        Assert.Equal(f.FileLength, f.GetTensor("t1").FileOffset + f.GetTensor("t1").ByteSize);
    }

    [Fact]
    public void EveryTruncationIsRejected()
    {
        byte[] full = new Builder().Build();
        for (int len = 0; len < full.Length; len++)
        {
            AssertInvalid(full[..len]);
        }
    }

    [Fact]
    public void CorruptedFieldsAreRejected()
    {
        AssertInvalid(new Builder { KeyLengthOverride = ulong.MaxValue }.Build());
        AssertInvalid(new Builder { KeyLengthOverride = (ulong)int.MaxValue + 1 }.Build());
        AssertInvalid(new Builder { ArrayCountOverride = ulong.MaxValue }.Build());
        AssertInvalid(new Builder { ArrayCountOverride = (ulong)int.MaxValue + 7 }.Build());
        AssertInvalid(new Builder { ArrayCountOverride = 1000 }.Build());
        AssertInvalid(new Builder { StringArrayCountOverride = 100_000_000 }.Build()); // must not allocate string[100M]
        AssertInvalid(new Builder { StringArrayCountOverride = ulong.MaxValue / 2 }.Build());
        AssertInvalid(new Builder { TensorOffsetOverride = ulong.MaxValue - 31 }.Build());
        AssertInvalid(new Builder { TensorOffsetOverride = (ulong)long.MaxValue + 1 }.Build());
        AssertInvalid(new Builder { TensorOffsetOverride = 64 }.Build()); // past EOF
        AssertInvalid(new Builder { TensorOffsetOverride = 16 }.Build()); // misaligned
        AssertInvalid(new Builder { DimOverride = long.MaxValue }.Build());
        AssertInvalid(new Builder { DimOverride = 1L << 40 }.Build());
        AssertInvalid(new Builder { DimOverride = -4 }.Build());
        AssertInvalid(new Builder { KvCountOverride = 900_000 }.Build());
        AssertInvalid(new Builder { KvCountOverride = -1 }.Build());
        AssertInvalid(new Builder { Alignment = "32" }.Build());
        AssertInvalid(new Builder { Alignment = 24u }.Build());
        AssertInvalid(new Builder { Alignment = ulong.MaxValue }.Build());
        AssertInvalid(new Builder { Alignment = 1UL << 40 }.Build());
    }

    [Fact]
    public void RandomCorruptionNeverThrowsAnythingElse()
    {
        byte[] full = new Builder().Build();
        var rnd = new Random(1234);
        int headerBytes = full.Length - 64;
        for (int iter = 0; iter < 2000; iter++)
        {
            byte[] b = (byte[])full.Clone();
            int edits = 1 + rnd.Next(4);
            for (int e = 0; e < edits; e++)
            {
                int at = 8 + rnd.Next(headerBytes - 8); // keep magic and version
                b[at] = rnd.Next(3) switch
                {
                    0 => 0xFF,
                    1 => 0x80,
                    _ => (byte)rnd.Next(256),
                };
            }
            File.WriteAllBytes(_path, b);
            try
            {
                using GgufFile f = GgufFile.Open(_path);
                foreach (GgufTensor t in f.Tensors)
                {
                    Assert.InRange(t.FileOffset, f.DataOffset, f.FileLength);
                    Assert.InRange(t.ByteSize, 0, f.FileLength - t.FileOffset);
                }
            }
            catch (InvalidDataException)
            {
            }
        }
    }

    [Fact]
    public void MetadataAccessorsThrowInvalidData()
    {
        using GgufFile f = Open(new Builder().Build());
        Assert.Throws<InvalidDataException>(() => f.GetInt32("general.architecture"));
        Assert.Throws<InvalidDataException>(() => f.GetString("general.alignment"));
        Assert.Throws<InvalidDataException>(() => f.GetArray<string>("test.ints"));
    }
}
