using System.Text;

namespace DirectLLM.Runtime.Constraints;

/// <summary>A context-free grammar over bytes, compiled for matching: rules of alternatives, each a sequence of byte
/// classes and rule references. Immutable and shareable; <see cref="GrammarMatcher"/> runs it. Build one with
/// <see cref="GrammarBuilder"/> or from a JSON schema (<see cref="FromJsonSchema(string)"/>).
///
/// Elements live in one flat array: an alternative is a run of elements ended by <see cref="End"/>. A matcher stack
/// is a list of positions in that array, so a grammar must not be left-recursive (the JSON schema compiler never
/// is).</summary>
public sealed class Grammar
{
    internal const byte Char = 0, Ref = 1, End = 2;

    internal readonly byte[] Kind;
    internal readonly int[] Arg;            // Char: class index; Ref: rule index
    internal readonly int[][] RuleAlts;     // per rule: the start positions of its alternatives
    internal readonly ulong[] ClassBits;    // 4 words per class: a 256-bit byte set
    internal readonly int Root;

    internal Grammar(byte[] kind, int[] arg, int[][] ruleAlts, ulong[] classBits, int root)
    {
        Kind = kind;
        Arg = arg;
        RuleAlts = ruleAlts;
        ClassBits = classBits;
        Root = root;
    }

    /// <summary>Rules in the grammar.</summary>
    public int RuleCount => RuleAlts.Length;

    internal bool ClassContains(int cls, byte b) => (ClassBits[cls * 4 + (b >> 6)] & (1UL << (b & 63))) != 0;

    /// <summary>A grammar of the JSON values a schema describes (see <see cref="JsonSchemaGrammar"/> for the subset),
    /// with optional whitespace around the value.</summary>
    /// <exception cref="JsonSchemaException">The schema is invalid or uses an unsupported feature.</exception>
    public static Grammar FromJsonSchema(string schema) => JsonSchemaGrammar.Compile(schema);

    /// <inheritdoc cref="FromJsonSchema(string)"/>
    public static Grammar FromJsonSchema(System.Text.Json.JsonElement schema) => JsonSchemaGrammar.Compile(schema);

    /// <summary>Any JSON object (OpenAI's <c>response_format: {"type": "json_object"}</c>).</summary>
    public static Grammar JsonObject { get; } = JsonSchemaGrammar.AnyObject();

    /// <summary>True if the whole of <paramref name="text"/> (UTF-8) is a sentence of the grammar.</summary>
    public bool Matches(string text)
    {
        var m = new GrammarMatcher(this);
        int state = m.Initial;
        foreach (byte b in Encoding.UTF8.GetBytes(text))
        {
            state = m.Next(state, b);
            if (state < 0)
            {
                return false;
            }
        }
        return m.IsAccepting(state);
    }
}

/// <summary>Builds a <see cref="Grammar"/>: rules are created first (so they can refer to each other) and given
/// alternatives of <see cref="Sym"/>s.</summary>
internal sealed class GrammarBuilder
{
    /// <summary>One element of an alternative: a byte class or a rule reference.</summary>
    public readonly record struct Sym(bool IsRule, int Index);

    private readonly List<List<Sym[]>> _rules = new();
    private readonly List<ulong> _classes = new();
    private readonly Dictionary<(ulong, ulong, ulong, ulong), int> _classIds = new();

    /// <summary>A new rule without alternatives (add them with <see cref="Add"/>).</summary>
    public int NewRule()
    {
        _rules.Add(new List<Sym[]>());
        return _rules.Count - 1;
    }

    /// <summary>Adds an alternative to <paramref name="rule"/>; an empty one matches the empty string.</summary>
    public void Add(int rule, params Sym[] seq) => _rules[rule].Add(seq);

    /// <summary>A rule with the given alternatives.</summary>
    public int Rule(params Sym[][] alts)
    {
        int r = NewRule();
        foreach (Sym[] a in alts)
        {
            Add(r, a);
        }
        return r;
    }

    public static Sym R(int rule) => new(true, rule);

    /// <summary>The byte class of every byte in the inclusive ranges.</summary>
    public Sym Range(params (byte Lo, byte Hi)[] ranges)
    {
        Span<ulong> w = stackalloc ulong[4];
        foreach ((byte lo, byte hi) in ranges)
        {
            for (int b = lo; b <= hi; b++)
            {
                w[b >> 6] |= 1UL << (b & 63);
            }
        }
        return Class(w);
    }

    /// <summary>The class of one byte.</summary>
    public Sym Byte(byte b) => Range((b, b));

    /// <summary>Bytes of <paramref name="set"/> (a string of ASCII characters).</summary>
    public Sym Any(string set) => Range(set.Select(c => ((byte)c, (byte)c)).ToArray());

    /// <summary>Every byte in the ranges except those in <paramref name="except"/>.</summary>
    public Sym RangeExcept((byte Lo, byte Hi) range, string except)
    {
        Span<ulong> w = stackalloc ulong[4];
        for (int b = range.Lo; b <= range.Hi; b++)
        {
            if (except.IndexOf((char)b) < 0)
            {
                w[b >> 6] |= 1UL << (b & 63);
            }
        }
        return Class(w);
    }

    private Sym Class(ReadOnlySpan<ulong> w)
    {
        var key = (w[0], w[1], w[2], w[3]);
        if (!_classIds.TryGetValue(key, out int id))
        {
            id = _classes.Count / 4;
            _classes.AddRange(w);
            _classIds[key] = id;
        }
        return new Sym(false, id);
    }

    /// <summary>The bytes of <paramref name="text"/> (UTF-8), one class each.</summary>
    public Sym[] Literal(string text) => Encoding.UTF8.GetBytes(text).Select(Byte).ToArray();

    /// <summary>Concatenates symbols and symbol runs into one alternative.</summary>
    public static Sym[] Seq(params object[] parts)
    {
        var list = new List<Sym>();
        foreach (object p in parts)
        {
            switch (p)
            {
                case Sym s:
                    list.Add(s);
                    break;
                case Sym[] ss:
                    list.AddRange(ss);
                    break;
                case int rule:
                    list.Add(R(rule));
                    break;
                default:
                    throw new ArgumentException($"Unexpected grammar part {p}");
            }
        }
        return list.ToArray();
    }

    /// <summary>A rule matching <paramref name="item"/> between <paramref name="min"/> and <paramref name="max"/>
    /// times (null = unbounded).</summary>
    public int Repeat(Sym[] item, int min, int? max)
    {
        // Tail: what may follow once min items are done.
        int tail;
        if (max is null)
        {
            tail = NewRule();
            Add(tail);
            Add(tail, Seq(item, tail));
        }
        else
        {
            tail = NewRule();
            Add(tail);
            for (int k = max.Value - min; k > 0; k--)
            {
                int t = NewRule();
                Add(t);
                Add(t, Seq(item, tail));
                tail = t;
            }
        }
        int rule = tail;
        for (int k = 0; k < min; k++)
        {
            rule = Rule(Seq(item, rule));
        }
        return rule;
    }

    /// <summary>Compiles the rules with <paramref name="root"/> as the start rule.</summary>
    public Grammar Build(int root)
    {
        var kind = new List<byte>();
        var arg = new List<int>();
        var alts = new int[_rules.Count][];
        for (int r = 0; r < _rules.Count; r++)
        {
            alts[r] = new int[_rules[r].Count];
            for (int a = 0; a < _rules[r].Count; a++)
            {
                alts[r][a] = kind.Count;
                foreach (Sym s in _rules[r][a])
                {
                    kind.Add(s.IsRule ? Grammar.Ref : Grammar.Char);
                    arg.Add(s.Index);
                }
                kind.Add(Grammar.End);
                arg.Add(0);
            }
        }
        return new Grammar(kind.ToArray(), arg.ToArray(), alts, _classes.ToArray(), root);
    }
}

/// <summary>Runs a <see cref="Grammar"/> byte by byte. A state is the set of parse stacks the bytes so far allow;
/// stacks and states are interned, so equal states have equal ids, and each state's transitions are memoized (the
/// token mask walk revisits the same states over and over: inside a JSON string, every character leads back to the
/// same state). Not thread-safe.</summary>
internal sealed class GrammarMatcher
{
    private readonly Grammar _g;

    // Stacks: frame (pos, parent stack); the top frame's pos is the element to match next (a byte class), the
    // others' the element to continue at after the rule below them ends. -1 is the empty stack (matched).
    private readonly List<int> _framePos = new();
    private readonly List<int> _frameParent = new();
    private readonly Dictionary<long, int> _frames = new();

    private sealed class State(int[] stacks)
    {
        public readonly int[] Stacks = stacks;
        public readonly bool Accepting = stacks.Length > 0 && stacks[0] == -1;
        public int[]? Next;      // per byte: 0 = not computed, -1 = dead, else state id + 1
        public ulong B0, B1, B2, B3; // bytes some stack can take
        public ulong[]? Loop;        // bytes that lead back to this state
    }

    private readonly List<State> _states = new();
    private readonly Dictionary<StackSet, int> _stateIds = new();

    // Scratch for Advance.
    private readonly HashSet<long> _visited = new();
    private readonly List<int> _out = new();

    public GrammarMatcher(Grammar grammar)
    {
        _g = grammar;
        foreach (int alt in _g.RuleAlts[_g.Root])
        {
            Expand(alt, -1);
        }
        Initial = Intern();
    }

    /// <summary>The state before any byte.</summary>
    public int Initial { get; }

    /// <summary>Distinct states seen so far.</summary>
    public int StateCount => _states.Count;

    /// <summary>True if the bytes so far form a whole sentence.</summary>
    public bool IsAccepting(int state) => _states[state].Accepting;

    /// <summary>True if no byte can follow (the sentence is complete and nothing may extend it).</summary>
    public bool IsFinal(int state)
    {
        State s = _states[state];
        return (s.B0 | s.B1 | s.B2 | s.B3) == 0;
    }

    /// <summary>True if some stack of <paramref name="state"/> can take byte <paramref name="b"/> (a cheap test
    /// before <see cref="Next"/>).</summary>
    public bool CanTake(int state, byte b)
    {
        State s = _states[state];
        ulong w = (b >> 6) switch { 0 => s.B0, 1 => s.B1, 2 => s.B2, _ => s.B3 };
        return (w & (1UL << (b & 63))) != 0;
    }

    /// <summary>The state after byte <paramref name="b"/>, or -1 if the grammar does not allow it.</summary>
    public int Next(int state, byte b)
    {
        State s = _states[state];
        int[] next = s.Next ??= new int[256];
        int n = next[b];
        if (n != 0)
        {
            return n - 1 < 0 ? -1 : n - 1;
        }
        int result = CanTake(state, b) ? Advance(s, b) : -1;
        next[b] = result < 0 ? -1 : result + 1;
        return result;
    }

    /// <summary>The memoized transitions of <paramref name="state"/>: per byte 0 = not computed yet (call
    /// <see cref="Next(int, byte)"/>), -1 = refused, else the next state + 1.</summary>
    internal int[] Transitions(int state) => _states[state].Next ??= new int[256];

    /// <summary>The bytes that lead from <paramref name="state"/> back to itself (4 words), e.g. the plain
    /// characters inside a JSON string.</summary>
    internal ulong[] SelfLoops(int state)
    {
        State s = _states[state];
        if (s.Loop is null)
        {
            var loop = new ulong[4];
            for (int b = 0; b < 256; b++)
            {
                if (CanTake(state, (byte)b) && Next(state, (byte)b) == state)
                {
                    loop[b >> 6] |= 1UL << (b & 63);
                }
            }
            s.Loop = loop;
        }
        return s.Loop;
    }

    /// <summary>The state after <paramref name="bytes"/>, or -1.</summary>
    public int Next(int state, ReadOnlySpan<byte> bytes)
    {
        foreach (byte b in bytes)
        {
            state = Next(state, b);
            if (state < 0)
            {
                return -1;
            }
        }
        return state;
    }

    private int Advance(State s, byte b)
    {
        foreach (int stack in s.Stacks)
        {
            if (stack < 0)
            {
                continue;
            }
            int pos = _framePos[stack];
            if (_g.ClassContains(_g.Arg[pos], b))
            {
                Expand(pos + 1, _frameParent[stack]);
            }
        }
        return _out.Count == 0 ? -1 : Intern();
    }

    /// <summary>Adds to <c>_out</c> every stack reached from position <paramref name="pos"/> over parent stack
    /// <paramref name="parent"/> whose top is a byte class (or the empty stack, when the root rule can end).</summary>
    private void Expand(int pos, int parent)
    {
        if (!_visited.Add(((long)pos << 32) | (uint)(parent + 1)))
        {
            return;
        }
        switch (_g.Kind[pos])
        {
            case Grammar.Char:
                _out.Add(Frame(pos, parent));
                break;
            case Grammar.End:
                if (parent < 0)
                {
                    _out.Add(-1);
                }
                else
                {
                    Expand(_framePos[parent], _frameParent[parent]);
                }
                break;
            default:
                // A reference: continue after it once the rule ends. A reference at the end of its alternative needs
                // no frame of its own (a tail call), so repetition by right recursion keeps the stack flat.
                int cont = pos + 1;
                int newParent = _g.Kind[cont] == Grammar.End ? parent : Frame(cont, parent);
                foreach (int alt in _g.RuleAlts[_g.Arg[pos]])
                {
                    Expand(alt, newParent);
                }
                break;
        }
    }

    private int Frame(int pos, int parent)
    {
        long key = ((long)pos << 32) | (uint)(parent + 1);
        if (!_frames.TryGetValue(key, out int id))
        {
            id = _framePos.Count;
            _framePos.Add(pos);
            _frameParent.Add(parent);
            _frames[key] = id;
        }
        return id;
    }

    private int Intern()
    {
        _out.Sort();
        int n = 0;
        for (int i = 0; i < _out.Count; i++)
        {
            if (i == 0 || _out[i] != _out[i - 1])
            {
                _out[n++] = _out[i];
            }
        }
        int[] stacks = _out.GetRange(0, n).ToArray();
        _out.Clear();
        _visited.Clear();
        var key = new StackSet(stacks);
        if (_stateIds.TryGetValue(key, out int id))
        {
            return id;
        }
        var state = new State(stacks);
        foreach (int stack in stacks)
        {
            if (stack < 0)
            {
                continue;
            }
            int cls = _g.Arg[_framePos[stack]];
            state.B0 |= _g.ClassBits[cls * 4];
            state.B1 |= _g.ClassBits[cls * 4 + 1];
            state.B2 |= _g.ClassBits[cls * 4 + 2];
            state.B3 |= _g.ClassBits[cls * 4 + 3];
        }
        id = _states.Count;
        _states.Add(state);
        _stateIds[key] = id;
        return id;
    }

    private readonly struct StackSet(int[] stacks) : IEquatable<StackSet>
    {
        private readonly int[] _s = stacks;

        public bool Equals(StackSet other) => _s.AsSpan().SequenceEqual(other._s);

        public override bool Equals(object? obj) => obj is StackSet o && Equals(o);

        public override int GetHashCode()
        {
            var h = new HashCode();
            foreach (int x in _s)
            {
                h.Add(x);
            }
            return h.ToHashCode();
        }
    }
}
