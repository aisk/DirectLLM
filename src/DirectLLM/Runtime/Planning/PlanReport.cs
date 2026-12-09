namespace DirectLLM.Runtime;

/// <summary>A placement plan with the inputs it was solved from (see <see cref="Engine.Plan"/>).</summary>
public sealed record PlanReport(ModelInventory Inventory, HardwareInfo Hardware, PlacementPlan Plan);
