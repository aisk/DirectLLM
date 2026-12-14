namespace DirectLLM.Model;

/// <summary>The output projection of a draft head (<see cref="IMtpHead"/>): the trunk head's matrix, shared on
/// the device the head runs on, restricted to its first <see cref="Rows"/> rows. A draft only needs the most likely
/// token, so it returns the argmax instead of the logits.</summary>
internal unsafe interface IDraftProjection : IDisposable
{
    /// <summary>Vocabulary rows the drafts are picked from by default: the first ones of the head matrix (byte-level
    /// BPE gives the frequent tokens the low ids), or the whole vocabulary.</summary>
    int Rows { get; }

    /// <summary>The next drafts pick from the whole vocabulary instead of the first <see cref="Rows"/> (set per draft
    /// step by <see cref="Runtime.MtpSpeculator"/> when the recent text uses tokens past them).</summary>
    bool WholeVocabulary { get; set; }

    /// <summary>The token with the largest logit among the first <see cref="Rows"/> for the normalized row
    /// <paramref name="x"/> [n_embd] (host memory).</summary>
    int Argmax(float* x);
}
