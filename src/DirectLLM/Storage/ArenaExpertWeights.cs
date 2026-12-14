using DirectLLM.Gguf;
using DirectLLM.Model;

namespace DirectLLM.Storage;

/// <summary>The experts of one MoE layer served from the host arena (see <see cref="IExpertWeightProvider"/>).
/// Pointers from <see cref="Get"/> stay valid while the expert is acquired.</summary>
internal sealed unsafe class ArenaExpertWeights : IExpertWeightProvider
{
    private readonly ExpertStore _store;
    private readonly int[] _slotOf;
    private readonly List<int> _held = new();
    private int[] _want = [], _slots = [];
    private readonly string _gateName, _upName, _downName;

    internal ArenaExpertWeights(ExpertStore store, int layer, int nExp, int nEmbd, int nff, GgmlType gate,
        GgmlType up, GgmlType down, long gateBytes, long upBytes)
    {
        _store = store;
        Layer = layer;
        ExpertCount = nExp;
        NEmbd = nEmbd;
        Nff = nff;
        GateType = gate;
        UpType = up;
        DownType = down;
        UpOffset = gateBytes;
        DownOffset = gateBytes + upBytes;
        _slotOf = new int[nExp];
        Array.Fill(_slotOf, -1);
        string p = $"blk.{layer}.";
        _gateName = p + "ffn_gate_exps";
        _upName = p + "ffn_up_exps";
        _downName = p + "ffn_down_exps";
    }

    public int Layer { get; }
    public int ExpertCount { get; }
    public int NEmbd { get; }
    public int Nff { get; }
    public GgmlType GateType { get; }
    public GgmlType UpType { get; }
    public GgmlType DownType { get; }
    public long UpOffset { get; }
    public long DownOffset { get; }

    public bool NeedsAcquire => true;

    public ExpertWeights Get(int expert)
    {
        if ((uint)expert >= (uint)ExpertCount)
        {
            throw new ArgumentOutOfRangeException(nameof(expert));
        }
        int slot = _slotOf[expert];
        if (slot < 0)
        {
            throw new InvalidOperationException($"blk.{Layer} expert {expert} was not acquired from the arena");
        }
        return At(_store.Arena.Slot(slot));
    }

    private ExpertWeights At(byte* p) => new(
        new WeightRef(_gateName, GateType, NEmbd, Nff, p),
        new WeightRef(_upName, UpType, NEmbd, Nff, p + UpOffset),
        new WeightRef(_downName, DownType, Nff, NEmbd, p + DownOffset));

    public void Acquire(ReadOnlySpan<int> experts, bool scan = false)
    {
        if (_want.Length < experts.Length)
        {
            _want = new int[experts.Length];
            _slots = new int[experts.Length];
        }
        int n = 0;
        foreach (int e in experts)
        {
            if (_slotOf[e] < 0 && _want.AsSpan(0, n).IndexOf(e) < 0)
            {
                _want[n++] = e;
            }
        }
        if (n == 0)
        {
            _store.IssuePrefetch();
            return;
        }
        _store.Acquire(Layer, _want.AsSpan(0, n), _slots.AsSpan(0, n), scan && _store.Options.ScanDemotion);
        for (int i = 0; i < n; i++)
        {
            _slotOf[_want[i]] = _slots[i];
            _held.Add(_want[i]);
        }
    }

    public void Release()
    {
        foreach (int e in _held)
        {
            _store.Unpin(_slotOf[e]);
            _slotOf[e] = -1;
        }
        _held.Clear();
    }

    public IDisposable? Hold(int expert) => _store.Hold(Layer, expert);
}
