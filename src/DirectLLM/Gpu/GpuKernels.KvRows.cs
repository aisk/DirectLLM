using DirectLLM.Model;

namespace DirectLLM.Gpu;

// GpuKernels: quantized KV rows (KernelPaths.Kv): the prologues write their fp16 rows to scratch, kv_pack.hlsl stores
// them, and fwht.hlsl rotates the queries and outputs of attn.hlsl.
internal sealed partial class GpuKernels
{
    /// <summary>Scratch for the fp16 K and V rows of a batch (<see cref="KvPackFloats"/> a token); needed with quantized
    /// rows.</summary>
    public GpuBufferRange? KvPackScratch { get; set; }

    /// <summary>fp32-sized values of <see cref="KvPackScratch"/> per token: none for fp16 rows.</summary>
    public static int KvPackFloats(ModelConfig c) => c.Kv == KvFormats.F16 ? 0 : c.KvDim;

    /// <summary>Dependent dispatches quantized rows add to a decoded token's attention: the pack, the queries' rotation
    /// and the outputs'.</summary>
    public static int KvDecodeKernels(ModelConfig c) => c.Kv == KvFormats.F16 ? 0 : 3;

    /// <summary>Throws when no GPU kernel reads rows of <paramref name="kv"/>: attn.hlsl takes fp16 and int8 with a scale
    /// per head.</summary>
    public static void CheckKvFormats(KvFormats kv)
    {
        foreach (KvFormat f in (ReadOnlySpan<KvFormat>)[kv.K, kv.V])
        {
            if (f.Coding is not (KvCoding.F16 or KvCoding.Q8) || f.ScaleBlock != 0)
            {
                throw new NotSupportedException($"no GPU attention kernel reads KV rows of format {f.Id}");
            }
        }
    }

    /// <summary>Bytes of a K row and of a V row of the cache.</summary>
    private (ulong K, ulong V) KvRowBytes(int nKv, int hd) =>
        ((ulong)(nKv * Paths.Kv.K.HeadBytes(hd)), (ulong)(nKv * Paths.Kv.V.HeadBytes(hd)));

    /// <summary>Where a prologue stores its fp16 rows, and the slot and RoPE table it then indexes: the cache at
    /// <paramref name="pos0"/>, or the scratch at 0 for <see cref="StoreKvRows"/> to pack. The kernels read the table only at
    /// the slots they write, so the table starts at the batch's first row.</summary>
    private (GpuBufferRange K, GpuBufferRange V, GpuBufferRange Rope, int Slot) PrologueRows(GpuBufferRange kCache,
        GpuBufferRange vCache, GpuBufferRange rope, int ropeDims, int n, int pos0, int nKv, int hd)
    {
        if (!Paths.QuantizedKv)
        {
            return (kCache, vCache, rope, pos0);
        }
        ulong bytes = (ulong)n * (ulong)(nKv * hd) * 2;
        GpuBufferRange scratch = (KvPackScratch ?? throw new InvalidOperationException("quantized KV rows need KvPackScratch"))
            .Require(2 * bytes, "KV rows to pack");
        (ulong kRow, ulong vRow) = KvRowBytes(nKv, hd);
        return (Rows(Paths.Kv.K, kCache, kRow, 0), Rows(Paths.Kv.V, vCache, vRow, bytes),
            rope.Slice((ulong)pos0 * (ulong)ropeDims * 4), 0);

        GpuBufferRange Rows(KvFormat f, GpuBufferRange cache, ulong row, ulong at) =>
            f.Coding == KvCoding.F16 ? cache.Slice((ulong)pos0 * row, bytes) : scratch.Slice(at, bytes);
    }

    /// <summary>After a prologue: packs the rows <see cref="PrologueRows"/> sent to the scratch into the cache at slots
    /// [pos0, pos0 + n).</summary>
    private void StoreKvRows(GpuBufferRange kRows, GpuBufferRange vRows, GpuBufferRange kCache, GpuBufferRange vCache, int n,
        int pos0, int nKv, int hd)
    {
        if (!Paths.QuantizedKv)
        {
            SimulateKv(kCache, vCache, n, pos0, nKv, hd);
            return;
        }
        PackKvRows(Paths.Kv.K, kRows, kCache, n, pos0, nKv, hd);
        PackKvRows(Paths.Kv.V, vRows, vCache, n, pos0, nKv, hd);
    }

    /// <summary>Stores fp16 <paramref name="rows"/> [n][nKv][hd] in the cache as <paramref name="format"/>; nothing for
    /// fp16, whose rows are there already.</summary>
    private void PackKvRows(KvFormat format, GpuBufferRange rows, GpuBufferRange cache, int n, int pos0, int nKv, int hd)
    {
        if (format.Coding == KvCoding.F16)
        {
            return;
        }
        int block = Math.Max(1, format.RotationBlock(hd));
        using GpuDevice.TimingScope region = Region("kv_pack");
        _gpu.Dispatch(Kernel(KernelId.KvPack, hd, block), (uint)nKv, (uint)n, 1, [(uint)nKv, (uint)pos0, RotationNorm(block)],
            [rows], [cache]);
    }

    /// <summary>Rotates the heads <paramref name="x"/> [n][heads][hd] in place as <paramref name="format"/>'s rows are:
    /// the queries by K's, the outputs by V's (the rotation is its own inverse).</summary>
    private void RotateHeads(KvFormat format, GpuBufferRange x, int n, int heads, int hd)
    {
        int block = format.RotationBlock(hd);
        if (block == 0)
        {
            return;
        }
        GpuBufferRange rows = x.Slice(0, (ulong)n * (ulong)(heads * hd) * 4);
        using GpuDevice.TimingScope region = Region("fwht");
        _gpu.Dispatch(Kernel(KernelId.Fwht, hd, block), (uint)heads, (uint)n, 1, [(uint)heads, RotationNorm(block)], [], [rows]);
    }

    /// <summary>The factor of the CPU's transform (KvRows.Fwht), the same bits.</summary>
    private static uint RotationNorm(int block) => BitConverter.SingleToUInt32Bits(1.0f / MathF.Sqrt(block));
}
