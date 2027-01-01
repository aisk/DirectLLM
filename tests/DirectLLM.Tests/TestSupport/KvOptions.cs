using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>How the device tests ask a load for quantized KV rows.</summary>
internal static class KvOptions
{
    public static EngineOptions WithKv(this EngineOptions options, KvFormats kv) =>
        options with { Debug = options.Debug with { Kv = kv } };
}
