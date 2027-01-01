using DirectLLM.Model;
using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>How the tests that compare rows by their format ask a load for them.</summary>
internal static class KvOptions
{
    public static EngineOptions WithKv(this EngineOptions options, KvFormats kv) =>
        options with
        {
            KvType = kv == KvFormats.Q8Head ? KvType.Q8 : kv == KvFormats.F16 ? KvType.F16
                : throw new ArgumentException($"no KV type gives rows {kv.Id}"),
        };
}
