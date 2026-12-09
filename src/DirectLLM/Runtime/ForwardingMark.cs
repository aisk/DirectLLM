namespace DirectLLM.Runtime;

/// <summary>Guards the placement-forwarding properties of <see cref="EngineOptions"/> and <see cref="PlanOptions"/>:
/// in one object initializer (or <c>with</c> expression), setting <c>Placement</c> after a forwarding property
/// such as <c>GpuLayers</c> would silently replace it, so it throws instead. The mark records the object a
/// forwarding property was set on; a <c>with</c> copy starts with its original's mark, which is a different object,
/// so replacing the whole placement of a copy stays allowed. It never affects record equality or hashing.</summary>
internal struct ForwardingMark : IEquatable<ForwardingMark>
{
    private object? _owner;

    public void Set(object owner) => _owner = owner;

    /// <summary>Throws when a forwarding property of <paramref name="owner"/> was set before its placement.</summary>
    public readonly void ThrowIfSet(object owner, string type)
    {
        if (ReferenceEquals(_owner, owner))
        {
            throw new InvalidOperationException(
                $"{type}: Placement must be set before the properties that forward to it (GpuLayers, RamBudget, ...); " +
                "set later, it would replace them. Set Placement first, or put the values into Placement.");
        }
    }

    public readonly bool Equals(ForwardingMark other) => true;

    public override readonly bool Equals(object? obj) => obj is ForwardingMark;

    public override readonly int GetHashCode() => 0;
}
