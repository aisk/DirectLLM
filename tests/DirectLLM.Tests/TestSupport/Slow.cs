namespace DirectLLM.TestSupport;

/// <summary>Slow tests (large models, llama.cpp references) skip unless DLLM_SLOW_TESTS=1. Mark them with
/// <c>[Trait("Category", "Slow")]</c> as well, so <c>dotnet test --filter</c> can select them.</summary>
public static class Slow
{
    public static void Require() => Skip.IfNot(TestEnvironment.SlowTests, "set DLLM_SLOW_TESTS=1");
}
