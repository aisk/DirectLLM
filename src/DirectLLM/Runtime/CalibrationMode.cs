namespace DirectLLM.Runtime;

/// <summary>What the calibrations measure at a load, the cost model's and the kernel paths' (debug key
/// <c>calibration</c>; <c>dllm calibrate --full</c>).</summary>
internal enum CalibrationMode
{
    /// <summary>Stage 1 (cost model, the safe and prior candidates' checks), then stage 2 within the budget.</summary>
    Auto,

    /// <summary>Nothing at load (cached results are still used).</summary>
    Off,

    /// <summary>Stage 1 only.</summary>
    Quick,

    /// <summary>Both stages, stage 2 without a budget.</summary>
    Full,
}
