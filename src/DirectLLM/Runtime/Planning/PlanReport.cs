namespace DirectLLM.Runtime;

/// <summary>A placement plan with the inputs it is solved from (see <see cref="Engine.Plan"/>).</summary>
internal sealed class PlanReport
{
    internal PlanReport(ModelInventory inventory, HardwareInfo hardware, PlanOptions options)
    {
        Inventory = inventory;
        Hardware = hardware;
        Options = options;
    }

    private PlacementPlan? _plan;

    public ModelInventory Inventory { get; }

    public HardwareInfo Hardware { get; }

    internal PlanOptions Options { get; }

    /// <summary>The warning that little free memory made the automatic context short (<see cref="Runtime.ShortContext"/>); null
    /// when it did not, or nobody asked (<see cref="ModelBuilder.Options.OnContextChosen"/>).</summary>
    internal string? ShortContext { get; init; }

    /// <summary>The solver's plan, solved on first access (the solver is pure), so a caller can show the inputs
    /// before a solver error (e.g. <see cref="Gpu.OutOfVideoMemoryException"/> for too many explicit GPU layers).</summary>
    public PlacementPlan Plan => _plan ??= PlacementSolver.Solve(Inventory, Hardware, Options);
}
