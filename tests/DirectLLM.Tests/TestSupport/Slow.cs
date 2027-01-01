namespace DirectLLM.TestSupport;

/// <summary>Slow tests (large models, llama.cpp references) skip unless DLLM_SLOW_TESTS=1. Mark them with
/// <c>[Trait("Category", "Slow")]</c> as well, so <c>dotnet test --filter</c> can select them; those that load a
/// 30B/35B model also with <c>[Trait("Category", "Huge")]</c>, in the gpu collection (one big model in the process at
/// a time).</summary>
public static class Slow
{
    public static void Require() => Skip.IfNot(TestEnvironment.SlowTests, "set DLLM_SLOW_TESTS=1");
}

/// <summary>Tests against the real Hugging Face Hub skip unless DLLM_NETWORK_TESTS=1. Mark them with
/// <c>[Trait("Category", "Network")]</c> as well.</summary>
public static class NetworkTests
{
    public static void Require() => Skip.IfNot(TestEnvironment.NetworkTests, "set DLLM_NETWORK_TESTS=1");
}

/// <summary>Tests that write a real model's KV to disk (tens of MB each) skip unless DLLM_DISK_WRITE_TESTS=1, to spare
/// the SSD: the everyday suite covers the same paths with tiny models. Mark them with
/// <c>[Trait("Category", "DiskWrite")]</c> and <c>[Trait("Category", "Slow")]</c> as well, so the usual filters leave
/// them out.</summary>
public static class DiskWriteTests
{
    public static void Require() => Skip.IfNot(TestEnvironment.DiskWriteTests, "set DLLM_DISK_WRITE_TESTS=1");
}

/// <summary>The 30B/35B model a <c>Huge</c> test loads, as its <c>[Trait(HugeModel.Trait, ...)]</c>:
/// <c>tools/run-slow-tests.ps1</c> runs the Huge tests in one chunk per model, so each chunk maps one big model.</summary>
public static class HugeModel
{
    public const string Trait = "Model";
    public const string Qwen3 = "Qwen3-30B-A3B";
    public const string Qwen35 = "Qwen3.5-35B-A3B";
    public const string Qwen4 = "Qwen4-35B-A3B";
    public const string MuseGlimmer = "Muse-Glimmer-30B";
}
