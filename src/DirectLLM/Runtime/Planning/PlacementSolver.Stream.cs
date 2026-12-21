using DirectLLM.Gpu;
using DirectLLM.Model;

namespace DirectLLM.Runtime;

/// <summary>The prefill stream of the CPU layers: its VRAM, host bytes, cost model and when it pays off.</summary>
internal static partial class PlacementSolver
{
    /// <summary>VRAM of the prefill stream (<see cref="GpuLayerStream"/>) for the CPU layers from
    /// <paramref name="firstCpuLayer"/> on: the largest streamable layer plus the KV buffers. 0 for MoE models and
    /// when no such layer can be streamed.</summary>
    public static ulong StreamReserve(ModelInventory inv, int contextSize, int firstCpuLayer)
    {
        ulong max = 0;
        for (int i = firstCpuLayer; i < inv.Layers; i++)
        {
            max = Math.Max(max, inv.StreamBytes(i));
        }
        return max == 0 ? 0 : GpuLayerStream.VramBytes(max, inv.Config, contextSize);
    }

    /// <summary>Largest stream part and number of streamable layers from <paramref name="firstCpuLayer"/> on.</summary>
    private static (ulong MaxPart, int Layers) StreamLayers(ModelInventory inv, int firstCpuLayer)
    {
        ulong max = 0;
        int n = 0;
        for (int i = firstCpuLayer; i < inv.Layers; i++)
        {
            ulong b = inv.StreamBytes(i);
            max = Math.Max(max, b);
            n += b > 0 ? 1 : 0;
        }
        return (max, n);
    }

    /// <summary>Host memory of the prefill stream for the CPU layers from <paramref name="firstCpuLayer"/> on
    /// (<see cref="GpuLayerStream.HostBytesFor"/>: staging ring and K/V readback).</summary>
    public static ulong StreamHostBytes(ModelInventory inv, int firstCpuLayer, int maxBatch)
    {
        (ulong maxPart, int n) = StreamLayers(inv, firstCpuLayer);
        return GpuLayerStream.HostBytesFor(inv.Config, maxPart, n, Math.Max(1, maxBatch));
    }

    /// <summary>Margin of the stream decision with measured rates (<see cref="StreamCostModel.Margin"/>); 2 when
    /// the prefill rates are the defaults.</summary>
    public const double CalibratedStreamMargin = 1.2;

    /// <summary>The per-batch cost model of the prefill stream for the CPU layers from
    /// <paramref name="firstCpuLayer"/> on: the calibrated upload, GPU GEMM and CPU prefill rates (the defaults
    /// and a 2x margin when not measured), the layers' mean weight bytes and the model's FLOPs per token.</summary>
    public static StreamCostModel StreamCost(ModelInventory inv, CostModel m, TuningOptions po, int firstCpuLayer)
    {
        ModelConfig c = inv.Config;
        double bytes = 0;
        int n = 0;
        for (int i = firstCpuLayer; i < inv.Layers; i++)
        {
            if (inv.StreamBytes(i) > 0)
            {
                bytes += inv.AttentionBytes[i] + inv.FfnBytes[i];
                n++;
            }
        }
        double e = c.EmbeddingLength;
        return new StreamCostModel
        {
            UploadBandwidth = m.UploadBandwidth,
            GpuFlops = m.GpuMatmulFlops,
            CpuFlops = m.CpuPrefillFlops > 0 ? m.CpuPrefillFlops : CostModel.DefaultCpuPrefillFlops,
            CpuBandwidth = m.CpuBandwidth,
            SubmitSeconds = m.SubmitSeconds > 0 ? m.SubmitSeconds : 30e-6,
            Margin = m.PrefillCalibrated ? CalibratedStreamMargin : 2,
            LayerBytes = n > 0 ? bytes / n : 0,
            LayerFlopsPerToken = 2 * (e * c.QDim + 2 * e * c.KvDim + (double)c.QDim * e + 3 * e * c.FeedForwardLength),
            AttentionFlopsPerKey = 4.0 * c.QDim,
            KvBytesPerPosition = 2.0 * c.KvDim * 2,
            MinTokensOverride = po.PrefillStreamMinTokens,
            Force = po.PrefillStream == PrefillStreamMode.On,
            Calibrated = m.PrefillCalibrated,
        };
    }

    /// <summary>The turn <see cref="StreamPaysOff"/> weighs: a prompt of this many new tokens (prefilled from
    /// position 0 in batches of the configured size) ...</summary>
    public const int TypicalPromptTokens = 512;

    /// <summary>... followed by this many decoded tokens.</summary>
    public const int TypicalGenerationTokens = 256;

    /// <summary>Estimated prefill seconds of <paramref name="tokens"/> new tokens from position 0 with
    /// <paramref name="gpuLayers"/> resident GPU layers and the rest on the CPU, streamed per batch as
    /// <paramref name="m"/> decides when <paramref name="stream"/>.</summary>
    public static double PrefillSeconds(StreamCostModel m, int gpuLayers, int layers, bool stream, int tokens, int maxBatch)
    {
        double t = 0;
        for (int pos = 0; pos < tokens; pos += maxBatch)
        {
            int n = Math.Min(maxBatch, tokens - pos);
            t += gpuLayers * m.GpuSeconds(n, pos) +
                 (layers - gpuLayers) * (stream ? m.LayerSeconds(n, pos) : m.CpuSeconds(n, pos));
        }
        return t;
    }

    /// <summary>The reservation rule when the stream costs GPU layers (Auto): reserve it only if a typical turn
    /// (<see cref="TypicalPromptTokens"/> new prompt tokens, then <see cref="TypicalGenerationTokens"/> decoded
    /// ones) gets faster: the prefill time the stream saves, with <paramref name="withStream"/> GPU layers instead
    /// of <paramref name="without"/>, must exceed the decode time lost per token times the generated tokens.
    /// When the stream fits next to the layers (no GPU layer lost) it is always reserved: then each batch still
    /// picks the faster side, so it cannot lose.</summary>
    internal static (bool Pays, double Gain, double Loss) StreamPaysOff(ModelInventory inv, HardwareInfo hw,
        PlanOptions o, int withStream, int without, Func<int, bool> headWith)
    {
        ModelConfig c = inv.Config;
        int maxBatch = Math.Max(1, o.MaxBatch);
        StreamCostModel m = StreamCost(inv, hw.Cost, o.Tuning, withStream);
        double gain = PrefillSeconds(m, without, c.LayerCount, false, TypicalPromptTokens, maxBatch) -
                      PrefillSeconds(m, withStream, c.LayerCount, true, TypicalPromptTokens, maxBatch);
        double decodeWith = Estimate(inv, hw.Cost, withStream, headWith(withStream), ExpertMode.Cpu, 0,
            o.Tuning.DecodeMissPolicy, keys: o.DecodeKeys).Seconds;
        double decodeWithout = Estimate(inv, hw.Cost, without, headWith(without), ExpertMode.Cpu, 0,
            o.Tuning.DecodeMissPolicy, keys: o.DecodeKeys).Seconds;
        double loss = TypicalGenerationTokens * (decodeWith - decodeWithout);
        return (gain > loss, gain, loss);
    }
}
