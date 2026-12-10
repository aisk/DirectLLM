namespace DirectLLM.App.Services;

/// <summary>Runs an action on the UI thread. The app posts to the window's DispatcherQueue; tests run it at once.</summary>
public interface IUiDispatcher
{
    void Post(Action action);
}

/// <summary>Runs every action at once, on the caller's thread (tests, and code that is already on the UI thread).</summary>
public sealed class ImmediateDispatcher : IUiDispatcher
{
    public static ImmediateDispatcher Instance { get; } = new();

    public void Post(Action action) => action();
}
