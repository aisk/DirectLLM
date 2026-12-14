namespace DirectLLM.Gpu;

// GpuKernels: the vision encoder's own kernels (GpuVisionEncoder): LayerNorm with a bias, the bias add with an optional
// GELU, and the full attention over the patches with the 2D RoPE applied on the way in. Its matrices use Gemm.
internal sealed partial class GpuKernels
{
    private ComputeKernel BuildVision(KernelKey k) => k.Id switch
    {
        KernelId.VitNorm => _gpu.GetKernel("vit_norm.hlsl"),
        KernelId.VitBias => k.A != 0 ? _gpu.GetKernel("vit_bias.hlsl", Defines(("GELU", 1))) : _gpu.GetKernel("vit_bias.hlsl"),
        KernelId.VitAttn => _gpu.GetKernel("vit_attn.hlsl", Defines(("HD", k.A))),
        KernelId.VitQ8 => _gpu.GetKernel("vit_q8.hlsl"),
        _ => throw new ArgumentOutOfRangeException(nameof(k)),
    };

    /// <summary>Rounds <paramref name="count"/> fp32 activations (a multiple of 32) in place to their Q8_0
    /// quantization (fp16 scale per block of 32, as ggml's quantize_row_q8_0), so a GEMM over Q8_0 weights sees what
    /// the CPU's integer dot product sees.</summary>
    public void RoundToQ8(GpuBufferRange x, long count)
    {
        if (count <= 0 || count % 32 != 0 || count >= uint.MaxValue / 4)
        {
            throw new ArgumentException($"q8 rounding: count {count} must be a positive multiple of 32");
        }
        x.Require((ulong)count * 4, "q8 rounding X");
        uint blocks = (uint)(count / 32);
        uint groups = (blocks + 255) / 256;
        uint gx = Math.Min(groups, 65535u);
        uint gy = (groups + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region("vit_q8");
        _gpu.Dispatch(Kernel(KernelId.VitQ8), gx, gy, 1, [blocks, gx], [], [x]);
    }

    /// <summary>Y[r] = layernorm(X[r]) * w + b for <paramref name="rows"/> rows of <paramref name="dim"/> (a multiple of
    /// 4); X and Y are different buffers.</summary>
    public void LayerNorm(GpuBufferRange x, GpuBufferRange w, GpuBufferRange b, GpuBufferRange y, int rows, int dim,
        float eps)
    {
        if (dim % 4 != 0 || rows <= 0 || rows > 65535)
        {
            throw new ArgumentException($"layernorm: rows {rows}, dim {dim} (multiple of 4)");
        }
        ulong bytes = (ulong)rows * (ulong)dim * 4;
        x.Require(bytes, "layernorm X");
        w.Require((ulong)dim * 4, "layernorm w");
        b.Require((ulong)dim * 4, "layernorm b");
        y.Require(bytes, "layernorm Y");
        using GpuDevice.TimingScope region = Region("vit_norm");
        _gpu.Dispatch(Kernel(KernelId.VitNorm), (uint)rows, 1, 1, [(uint)dim, BitConverter.SingleToUInt32Bits(eps)],
            [x, w, b], [y]);
    }

    /// <summary>Y[r][c] += b[c] over <paramref name="rows"/> rows of <paramref name="cols"/> (a multiple of 4), then
    /// GELU (tanh form) when <paramref name="gelu"/>.</summary>
    public void BiasAdd(GpuBufferRange y, GpuBufferRange b, int rows, int cols, bool gelu = false)
    {
        long count = (long)rows * cols;
        if (cols <= 0 || cols % 4 != 0 || rows <= 0 || count >= uint.MaxValue / 4)
        {
            throw new ArgumentException($"bias: rows {rows}, cols {cols} (multiple of 4)");
        }
        y.Require((ulong)count * 4, "bias Y");
        b.Require((ulong)cols * 4, "bias b");
        uint groups = (uint)((count / 4 + 255) / 256);
        uint gx = Math.Min(groups, 65535u);
        uint gy = (groups + gx - 1) / gx;
        using GpuDevice.TimingScope region = Region(gelu ? "vit_bias_gelu" : "vit_bias");
        _gpu.Dispatch(Kernel(KernelId.VitBias, gelu ? 1 : 0), gx, gy, 1, [(uint)count, (uint)cols, gx], [b], [y]);
    }

    /// <summary>Full (non-causal) attention of <paramref name="n"/> patches over each other, per head: the queries and
    /// keys of the fused projection <paramref name="qkv"/> ([n][3 · width], unrotated) are rotated by the 2D RoPE
    /// table <paramref name="rope"/> ([n][head_dim] cos/sin pairs) in the kernel; out is [n][width].</summary>
    public void VisionAttention(GpuBufferRange qkv, GpuBufferRange rope, GpuBufferRange output, int n, int heads,
        int hd)
    {
        if (n <= 0 || heads <= 0 || hd <= 0 || hd % 2 != 0 || hd > 128)
        {
            throw new ArgumentException($"vision attention: n {n}, heads {heads}, head_dim {hd} (even, at most 128)");
        }
        uint blocks = (uint)((n + 63) / 64);
        if (blocks > 65535 || heads > 65535)
        {
            throw new ArgumentException($"vision attention: {n} patches x {heads} heads exceed the grid");
        }
        ulong width = (ulong)heads * (ulong)hd;
        qkv.Require((ulong)n * width * 12, "vision attention QKV");
        rope.Require((ulong)n * (ulong)hd * 4, "vision attention rope");
        output.Require((ulong)n * width * 4, "vision attention out");
        using GpuDevice.TimingScope region = Region("vit_attn");
        _gpu.Dispatch(Kernel(KernelId.VitAttn, hd), blocks, (uint)heads, 1,
            [(uint)n, (uint)width, BitConverter.SingleToUInt32Bits(1.0f / MathF.Sqrt(hd))], [qkv, rope], [output]);
    }
}
