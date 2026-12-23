using System.Runtime.InteropServices;
using DirectLLM.Gguf;
using DirectLLM.Model;
using DirectLLM.Quant;

namespace DirectLLM.TestSupport;

/// <summary>An expert with gate Q8_0, up Q4_K, down Q4_K (random valid blocks) and a double-precision reference.</summary>
internal sealed unsafe class MixedExpert
{
    public required byte[] Gate, Up, Down;
    public required GgmlType GateType, UpType, DownType;
    public required int NEmbd, Nff;

    public static MixedExpert Create(int nEmbd, int nff, Random rng, GgmlType gate = GgmlType.Q8_0,
        GgmlType up = GgmlType.Q4_K, GgmlType down = GgmlType.Q4_K) => new()
    {
        Gate = QuantRandom.Weights(gate, nEmbd, nff, rng),
        Up = QuantRandom.Weights(up, nEmbd, nff, rng),
        Down = QuantRandom.Weights(down, nff, nEmbd, rng),
        GateType = gate,
        UpType = up,
        DownType = down,
        NEmbd = nEmbd,
        Nff = nff,
    };

    private static double[] Dequantize(GgmlType type, byte[] w, int cols, int rows)
    {
        var f = new float[cols * rows];
        long rowBytes = GgmlTypeInfo.RowSize(type, cols);
        fixed (byte* src = w)
        fixed (float* dst = f)
        {
            for (int r = 0; r < rows; r++)
            {
                Dequant.Row(type, src + r * rowBytes, dst + (long)r * cols, cols);
            }
        }
        return f.Select(v => (double)v).ToArray();
    }

    /// <summary>W_down · (silu(W_gate · x) * (W_up · x)).</summary>
    public double[] Reference(ReadOnlySpan<float> x)
    {
        double[] g = Dequantize(GateType, Gate, NEmbd, Nff);
        double[] u = Dequantize(UpType, Up, NEmbd, Nff);
        double[] d = Dequantize(DownType, Down, Nff, NEmbd);
        var a = new double[Nff];
        for (int r = 0; r < Nff; r++)
        {
            double gs = 0, us = 0;
            for (int i = 0; i < NEmbd; i++)
            {
                gs += g[r * NEmbd + i] * x[i];
                us += u[r * NEmbd + i] * x[i];
            }
            a[r] = gs / (1 + Math.Exp(-gs)) * us;
        }
        var y = new double[NEmbd];
        for (int r = 0; r < NEmbd; r++)
        {
            double s = 0;
            for (int i = 0; i < Nff; i++)
            {
                s += d[r * Nff + i] * a[i];
            }
            y[r] = s;
        }
        return y;
    }

    /// <summary>The expert's matrices as an <see cref="IExpertWeightProvider"/> over pinned copies.</summary>
    public static IExpertWeightProvider Provider(MixedExpert[] experts) => new PinnedProvider(experts);

    private sealed class PinnedProvider : IExpertWeightProvider
    {
        private readonly MixedExpert[] _experts;
        private readonly List<GCHandle> _handles = new();

        public PinnedProvider(MixedExpert[] experts)
        {
            _experts = experts;
            foreach (MixedExpert e in experts)
            {
                _handles.Add(GCHandle.Alloc(e.Gate, GCHandleType.Pinned));
                _handles.Add(GCHandle.Alloc(e.Up, GCHandleType.Pinned));
                _handles.Add(GCHandle.Alloc(e.Down, GCHandleType.Pinned));
            }
        }

        public int Layer => 0;
        public int ExpertCount => _experts.Length;

        public ExpertWeights Get(int expert)
        {
            MixedExpert e = _experts[expert];
            return new ExpertWeights(
                new WeightRef("gate", e.GateType, e.NEmbd, e.Nff, (byte*)_handles[3 * expert].AddrOfPinnedObject()),
                new WeightRef("up", e.UpType, e.NEmbd, e.Nff, (byte*)_handles[3 * expert + 1].AddrOfPinnedObject()),
                new WeightRef("down", e.DownType, e.Nff, e.NEmbd, (byte*)_handles[3 * expert + 2].AddrOfPinnedObject()));
        }
    }
}
