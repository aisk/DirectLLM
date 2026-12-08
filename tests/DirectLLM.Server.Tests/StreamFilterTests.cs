using DirectLLM.Server;

namespace DirectLLM.Server.Tests;

public class ThinkParserTests
{
    private static (string Reasoning, string Content, List<TextDelta> Deltas) Run(ThinkParser p, IEnumerable<string> pieces)
    {
        var deltas = new List<TextDelta>();
        foreach (string piece in pieces)
        {
            deltas.AddRange(p.Push(piece));
        }
        deltas.AddRange(p.Flush());
        return (string.Concat(deltas.Where(d => d.IsReasoning).Select(d => d.Text)),
            string.Concat(deltas.Where(d => !d.IsReasoning).Select(d => d.Text)), deltas);
    }

    private const string Full = "<think>\nLet me think.\nOK.\n</think>\n\nThe answer is 42.";

    [Fact]
    public void WholeText()
    {
        var (r, c, _) = Run(new ThinkParser(), [Full]);
        Assert.Equal("Let me think.\nOK.", r);
        Assert.Equal("The answer is 42.", c);
    }

    [Fact]
    public void EverySplitPointGivesTheSameResult()
    {
        for (int i = 0; i <= Full.Length; i++)
        {
            for (int j = i; j <= Full.Length; j++)
            {
                var (r, c, deltas) = Run(new ThinkParser(), [Full[..i], Full[i..j], Full[j..]]);
                Assert.Equal("Let me think.\nOK.", r);
                Assert.Equal("The answer is 42.", c);
                Assert.DoesNotContain(deltas, d => d.Text.Contains('<') || d.Text.Length == 0);
            }
        }
    }

    [Fact]
    public void CharacterByCharacter()
    {
        var (r, c, deltas) = Run(new ThinkParser(), Full.Select(ch => ch.ToString()));
        Assert.Equal("Let me think.\nOK.", r);
        Assert.Equal("The answer is 42.", c);
        // Reasoning deltas all come before content deltas.
        int firstContent = deltas.FindIndex(d => !d.IsReasoning);
        Assert.True(deltas.Skip(firstContent).All(d => !d.IsReasoning));
    }

    [Fact]
    public void NoThinkBlockIsAllContent()
    {
        var (r, c, _) = Run(new ThinkParser(), ["Hello ", "<b>world</b>", " a < b"]);
        Assert.Equal("", r);
        Assert.Equal("Hello <b>world</b> a < b", c);
    }

    [Fact]
    public void PartialTagAtEndIsReleased()
    {
        var p = new ThinkParser();
        Assert.Equal("x", string.Concat(p.Push("x <th").Select(d => d.Text)));
        Assert.Equal(" <th", string.Concat(p.Flush().Select(d => d.Text)));
    }

    [Fact]
    public void EmptyThinkBlockAndPromptOpenedBlock()
    {
        var (r, c, _) = Run(new ThinkParser(), ["<think>\n\n</think>\n\n", "Hi"]);
        Assert.Equal("", r);
        Assert.Equal("Hi", c);

        var (r2, c2, _) = Run(new ThinkParser(startInReasoning: true), ["reason", "ing</th", "ink>answer"]);
        Assert.Equal("reasoning", r2);
        Assert.Equal("answer", c2);
    }

    [Fact]
    public void UnterminatedReasoningIsFlushed()
    {
        var (r, c, _) = Run(new ThinkParser(), ["<think>still ", "thinking\n"]);
        Assert.Equal("still thinking", r);
        Assert.Equal("", c);
    }
}

public class StopStringFilterTests
{
    private static (string Text, bool Stopped) Run(IEnumerable<string> stops, IEnumerable<string> pieces)
    {
        var f = new StopStringFilter(stops);
        var sb = new System.Text.StringBuilder();
        foreach (string p in pieces)
        {
            sb.Append(f.Push(p));
            if (f.Stopped)
            {
                break;
            }
        }
        sb.Append(f.Flush());
        return (sb.ToString(), f.Stopped);
    }

    [Fact]
    public void StopsAndNeverEmitsTheStopString()
    {
        const string text = "one, two, three END four";
        for (int i = 0; i <= text.Length; i++)
        {
            var (t, stopped) = Run(["END"], [text[..i], text[i..]]);
            Assert.True(stopped);
            Assert.Equal("one, two, three ", t);
        }
        var (t2, s2) = Run(["END"], text.Select(c => c.ToString()));
        Assert.True(s2);
        Assert.Equal("one, two, three ", t2);
    }

    [Fact]
    public void HoldsBackPossiblePrefixes()
    {
        var f = new StopStringFilter(["\nUser:"]);
        Assert.Equal("Hello", f.Push("Hello\nUs"));
        Assert.Equal("", f.Push("e"));
        Assert.Equal("\nUseless", f.Push("less"));
        Assert.False(f.Stopped);
    }

    [Fact]
    public void EarliestOfSeveralStopsWins()
    {
        var (t, stopped) = Run(["world", "lo w"], ["hello world"]);
        Assert.True(stopped);
        Assert.Equal("hel", t);
    }

    [Fact]
    public void FalseAlarmIsReleasedAtTheEnd()
    {
        var (t, stopped) = Run(["STOP"], ["abc ST", "O"]);
        Assert.False(stopped);
        Assert.Equal("abc STO", t);
    }

    [Fact]
    public void NoStopsPassesThrough()
    {
        var f = new StopStringFilter([]);
        Assert.Equal("abc", f.Push("abc"));
        Assert.Equal("", f.Flush());
    }
}

public class InferenceQueueTests
{
    [Fact]
    public async Task RunsOneAtATimeAndRejectsWhenFull()
    {
        var gate = new TaskCompletionSource();
        var started = new TaskCompletionSource();
        int running = 0, maxRunning = 0;

        Func<List<int>, CancellationToken, Task> Job(int id, bool block) => async (log, ct) =>
        {
            int now = Interlocked.Increment(ref running);
            maxRunning = Math.Max(maxRunning, now);
            started.TrySetResult();
            if (block)
            {
                await gate.Task.WaitAsync(ct);
            }
            log.Add(id);
            Interlocked.Decrement(ref running);
        };

        List<int> log = [];
        await using var q = new InferenceQueue<List<int>>(log, capacity: 1);
        Assert.True(q.TryEnqueue(Job(1, block: true), default, out Task t1));
        await started.Task; // job 1 runs, the queue is empty again
        Assert.True(q.Busy);
        Assert.True(q.TryEnqueue(Job(2, block: false), default, out Task t2));
        Assert.Equal(1, q.Waiting);
        Assert.False(q.TryEnqueue(Job(3, block: false), default, out _)); // full: the server answers 503
        gate.SetResult();
        await Task.WhenAll(t1, t2);
        Assert.Equal([1, 2], log);
        Assert.Equal(1, maxRunning);
        Assert.True(q.TryEnqueue(Job(4, block: false), default, out Task t4));
        await t4;
    }

    [Fact]
    public async Task CancelledJobIsSkippedAndCancellationPropagates()
    {
        List<int> log = [];
        await using var q = new InferenceQueue<List<int>>(log, capacity: 4);
        var gate = new TaskCompletionSource();
        using var cts = new CancellationTokenSource();
        using var cts2 = new CancellationTokenSource();
        Assert.True(q.TryEnqueue(async (l, ct) => { await gate.Task; l.Add(1); }, default, out Task t1));
        Assert.True(q.TryEnqueue((l, ct) => { l.Add(2); return Task.CompletedTask; }, cts.Token, out Task t2));
        Assert.True(q.TryEnqueue(async (l, ct) => { await Task.Delay(Timeout.Infinite, ct); }, cts2.Token, out Task t3));
        cts.Cancel();
        gate.SetResult();
        await t1;
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => t2);
        cts2.CancelAfter(50);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => t3);
        Assert.Equal([1], log);
    }
}
