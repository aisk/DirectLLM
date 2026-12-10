using DirectLLM.App.ViewModels;
using Microsoft.UI.Dispatching;
using Microsoft.UI.Windowing;
using Microsoft.UI.Xaml;

namespace DirectLLM.App;

public sealed partial class MainWindow : Window
{
    private readonly AppArguments _args;

    public MainWindow(AppArguments args)
    {
        _args = args;
        Shell = new ShellViewModel();
        InitializeComponent();
        ExtendsContentIntoTitleBar = true;
        SetTitleBar(AppTitleBar);
        AppWindow.TitleBar.PreferredHeightOption = TitleBarHeightOption.Tall;
        (int w, int h) = args.Size ?? (1100, 760);
        double scale = GetDpiScale();
        AppWindow.Resize(new Windows.Graphics.SizeInt32((int)(w * scale), (int)(h * scale)));
        if (args.Smoke)
        {
            Root.Loaded += (_, _) => ExitAfter(args.SmokeDuration);
        }
    }

    public ShellViewModel Shell { get; }

    private double GetDpiScale()
    {
        uint dpi = GetDpiForWindow(WinRT.Interop.WindowNative.GetWindowHandle(this));
        return dpi == 0 ? 1 : dpi / 96.0;
    }

    [System.Runtime.InteropServices.DllImport("user32.dll")]
    private static extern uint GetDpiForWindow(nint hwnd);

    private void ExitAfter(TimeSpan delay)
    {
        DispatcherQueueTimer timer = DispatcherQueue.CreateTimer();
        timer.Interval = delay;
        timer.IsRepeating = false;
        timer.Tick += (_, _) =>
        {
            Close();
            Application.Current.Exit();
        };
        timer.Start();
    }
}
