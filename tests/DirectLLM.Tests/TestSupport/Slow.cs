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
