namespace DirectLLM.Model;

/// <summary>The output projection of a draft head (<see cref="Cpu.CpuMtpHead"/>): the trunk head's matrix, shared on
/// the device the head runs on, restricted to its first <see cref="Rows"/> rows. A draft only needs the most likely
/// token, so it returns the argmax instead of the logits.</summary>
public unsafe interface IDraftProjection : IDisposable
{
    /// <summary>Vocabulary rows the drafts are picked from: the first ones of the head matrix (byte-level BPE gives the
    /// frequent tokens the low ids), or the whole vocabulary.</summary>
    int Rows { get; }

    /// <summary>The token with the largest logit among the first <see cref="Rows"/> for the normalized row
    /// <paramref name="x"/> [n_embd] (host memory).</summary>
    int Argmax(float* x);
}
