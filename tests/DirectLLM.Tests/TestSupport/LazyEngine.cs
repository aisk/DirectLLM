using DirectLLM.Runtime;

namespace DirectLLM.TestSupport;

/// <summary>The engine of a class fixture, loaded on the first <see cref="Require"/>: a class that skips touches
/// neither the file nor the device, and a load that fails fails each test that asks for it.</summary>
/// <param name="fixedVram">Load through <see cref="FixedVram"/> (tests that assert layer counts).</param>
public sealed class LazyEngine(string model, EngineOptions options, bool fixedVram = false) : IDisposable
{
    private readonly Lazy<Engine> _engine =
        new(() => fixedVram ? FixedVram.Load(model, options) : Engine.Load(model, options));

    public string Model => model;

    public EngineOptions Options => options;

    /// <summary>The engine, or a skip: no GPU for a GPU load, or no model file. A GPU load that fell back to the CPU
    /// fails.</summary>
    public Engine Require()
    {
        if (options.Device == ComputeDevice.Gpu)
        {
            GpuGate.Require();
        }
        TestModels.Require(model);
        Engine e = _engine.Value;
        if (options.Device != ComputeDevice.Auto)
        {
            Assert.Equal(options.Device, e.Backend);
        }
        return e;
    }

    public void Dispose()
    {
        if (_engine.IsValueCreated)
        {
            _engine.Value.Dispose();
        }
    }
}
