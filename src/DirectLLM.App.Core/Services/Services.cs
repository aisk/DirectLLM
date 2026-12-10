using DirectLLM.App.ViewModels;

namespace DirectLLM.App.Services;

/// <summary>The time (tests use a manual clock).</summary>
public interface IClock
{
    DateTimeOffset Now { get; }
}

public sealed class SystemClock : IClock
{
    public static SystemClock Instance { get; } = new();

    public DateTimeOffset Now => DateTimeOffset.Now;
}

/// <summary>The clipboard (text). Tests record what was copied.</summary>
public interface IClipboard
{
    void SetText(string text);
}

/// <summary>What the user chose in the plan dialog.</summary>
public enum PlanChoice
{
    Cancel,
    Use,
    LoadNow,
}

/// <summary>The dialogs and pickers the view models ask for; the app shows WinUI dialogs, tests answer at once.</summary>
public interface IDialogs
{
    /// <summary>A GGUF file chosen by the user, or null.</summary>
    Task<string?> PickModelFileAsync();

    /// <summary>The plan dialog for <paramref name="plan"/> (it may still be computing).</summary>
    Task<PlanChoice> ShowPlanAsync(PlanViewModel plan);

    /// <summary>A yes/no question; true when the user chose <paramref name="primary"/>.</summary>
    Task<bool> ConfirmAsync(string title, string message, string primary);

    /// <summary>A new name for something, or null when cancelled.</summary>
    Task<string?> PromptAsync(string title, string initial);
}
