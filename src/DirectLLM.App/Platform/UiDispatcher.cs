using DirectLLM.App.Services;
using Microsoft.UI.Dispatching;

namespace DirectLLM.App.Platform;

/// <summary>Posts to the window's DispatcherQueue (runs at once when already on it).</summary>
public sealed class UiDispatcher(DispatcherQueue queue) : IUiDispatcher
{
    public void Post(Action action)
    {
        if (queue.HasThreadAccess)
        {
            action();
        }
        else
        {
            queue.TryEnqueue(() => action());
        }
    }
}
