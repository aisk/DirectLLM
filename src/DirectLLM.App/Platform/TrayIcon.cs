using System.Runtime.InteropServices;
using DirectLLM.App.Services;
using DirectLLM.App.ViewModels;
using H.NotifyIcon.Core;
using Microsoft.UI.Dispatching;
using Microsoft.Win32;

namespace DirectLLM.App.Platform;

/// <summary>The notification-area icon for <see cref="TrayViewModel"/>, with H.NotifyIcon's core package (a native
/// popup menu; its WinUI package would pull in the Windows App SDK metapackage, see the csproj): the monochrome bottle
/// glyph of <see cref="TrayGlyph"/> for the state and the taskbar's theme, the tooltip, and the menu rebuilt from
/// <see cref="TrayViewModel.Menu"/>. A double-click opens the window. Menu clicks arrive on the icon's message thread
/// and run on the UI thread.
///
/// The glyphs are .ico files in Assets (rendered from assets/app-icon), loaded at the small-icon size, so the 20 and
/// 24 px drawings show at 125% and 150%. The taskbar's theme is read from the registry and followed through a hidden
/// window on the UI thread that receives the WM_SETTINGCHANGE broadcast.</summary>
internal sealed partial class TrayIcon : IDisposable
{
    private readonly TrayViewModel _model;
    private readonly TrayIconWithContextMenu _icon;
    private readonly DispatcherQueue _ui;
    private readonly ThemeWatcher _theme;
    private (TrayIconState State, bool Light)? _shown;
    private bool _lightTaskbar = ReadLightTaskbar();
    private IntPtr _hicon;
    private bool _ownsIcon;

    public TrayIcon(TrayViewModel model, string id)
    {
        _model = model;
        _ui = DispatcherQueue.GetForCurrentThread();
        _icon = new TrayIconWithContextMenu(id) { ContextMenu = new PopupMenu() };
        Update();
        _icon.Create();
        _icon.MessageWindow.MouseEventReceived += (_, e) =>
        {
            if (e.MouseEvent == MouseEvent.IconLeftDoubleClick)
            {
                Run(new TrayItem("Open", TrayAction.Open));
            }
        };
        _model.Changed += () => _ui.TryEnqueue(Update);
        _theme = new ThemeWatcher(() =>
        {
            _lightTaskbar = ReadLightTaskbar();
            Update();
        });
    }

    private void Run(TrayItem item) => _ui.TryEnqueue(() => _model.RunAsync(item).Forget("the tray menu"));

    private void Update()
    {
        if (_shown != (_model.IconState, _lightTaskbar))
        {
            _shown = (_model.IconState, _lightTaskbar);
            IntPtr old = _hicon;
            bool ownedOld = _ownsIcon;
            (_hicon, _ownsIcon) = Load(TrayGlyph.FileName(_model.IconState, _lightTaskbar));
            if (_icon.IsCreated)
            {
                _icon.UpdateIcon(_hicon);
            }
            else
            {
                _icon.Icon = _hicon;
            }
            if (ownedOld && old != IntPtr.Zero)
            {
                DestroyIcon(old);
            }
        }
        if (_icon.IsCreated)
        {
            _icon.UpdateToolTip(_model.ToolTip);
        }
        else
        {
            _icon.ToolTip = _model.ToolTip;
        }
        PopupMenu menu = _icon.ContextMenu!;
        menu.Items.Clear();
        foreach (TrayItem item in _model.Menu)
        {
            if (item.IsSeparator)
            {
                menu.Items.Add(new PopupMenuSeparator());
                continue;
            }
            menu.Items.Add(new PopupMenuItem(item.Text!, (_, _) => Run(item))
            {
                Enabled = item.Enabled,
                Checked = item.Checked == true,
            });
        }
    }

    /// <summary>The glyph file from Assets at the small-icon size (16 px at 100%, 20 at 125%, 24 at 150%), or the
    /// system's application icon (shared, not to be destroyed) if the file is missing.</summary>
    private static (IntPtr Icon, bool Owned) Load(string file)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "Assets", file);
        IntPtr icon = LoadImageW(IntPtr.Zero, path, ImageIcon, GetSystemMetrics(SmCxSmIcon), GetSystemMetrics(SmCySmIcon), LrLoadFromFile);
        return icon != IntPtr.Zero ? (icon, true) : (LoadIconW(IntPtr.Zero, IdiApplication), false);
    }

    /// <summary>Whether the taskbar is light (the system theme, not the app's).</summary>
    private static bool ReadLightTaskbar()
    {
        try
        {
            using RegistryKey? key = Registry.CurrentUser.OpenSubKey(TrayGlyph.PersonalizeKey);
            return TrayGlyph.IsLightTaskbar(key?.GetValue(TrayGlyph.LightThemeValue));
        }
        catch (Exception e) when (e is System.Security.SecurityException or IOException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    /// <summary>A balloon notification from the icon.</summary>
    public void Notify(string title, string message) => _icon.ShowNotification(title, message);

    public void Dispose()
    {
        _theme.Dispose();
        _icon.Dispose();
        if (_ownsIcon && _hicon != IntPtr.Zero)
        {
            DestroyIcon(_hicon);
        }
        _hicon = IntPtr.Zero;
    }

    /// <summary>A hidden top-level window that calls back when WM_SETTINGCHANGE says the theme changed. It must be
    /// top-level: message-only windows do not receive broadcasts. It lives on the creating (UI) thread, whose message
    /// loop dispatches to it, so the callback runs there.</summary>
    private sealed partial class ThemeWatcher : IDisposable
    {
        private const string ClassName = "DirectLLM.TrayThemeWatcher";
        private const uint WmSettingChange = 0x001A;
        private const uint WsPopup = 0x80000000;
        private const uint WsExToolWindow = 0x00000080;
        private const int ErrorClassAlreadyExists = 1410;

        private readonly Action _changed;
        private readonly WndProc _proc; // kept alive while the window exists
        private IntPtr _hwnd;

        public ThemeWatcher(Action changed)
        {
            _changed = changed;
            _proc = Proc;
            IntPtr module = GetModuleHandleW(null);
            IntPtr className = Marshal.StringToHGlobalUni(ClassName);
            try
            {
                var wc = new WndClassEx
                {
                    Size = (uint)Marshal.SizeOf<WndClassEx>(),
                    WndProc = Marshal.GetFunctionPointerForDelegate(_proc),
                    Instance = module,
                    ClassName = className,
                };
                if (RegisterClassExW(in wc) == 0 && Marshal.GetLastPInvokeError() != ErrorClassAlreadyExists)
                {
                    return; // no theme following; the icon stays as first chosen
                }
            }
            finally
            {
                Marshal.FreeHGlobal(className);
            }
            _hwnd = CreateWindowExW(WsExToolWindow, ClassName, "", WsPopup, 0, 0, 0, 0, IntPtr.Zero, IntPtr.Zero, module, IntPtr.Zero);
        }

        private IntPtr Proc(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam)
        {
            if (msg == WmSettingChange && lParam != IntPtr.Zero && TrayGlyph.IsThemeChange(Marshal.PtrToStringUni(lParam)))
            {
                _changed();
            }
            return DefWindowProcW(hwnd, msg, wParam, lParam);
        }

        public void Dispose()
        {
            if (_hwnd != IntPtr.Zero)
            {
                DestroyWindow(_hwnd);
                _hwnd = IntPtr.Zero;
            }
        }

        [UnmanagedFunctionPointer(CallingConvention.Winapi)]
        private delegate IntPtr WndProc(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam);

        [StructLayout(LayoutKind.Sequential)]
        private struct WndClassEx
        {
            public uint Size;
            public uint Style;
            public IntPtr WndProc;
            public int ClassExtra;
            public int WindowExtra;
            public IntPtr Instance;
            public IntPtr Icon;
            public IntPtr Cursor;
            public IntPtr Background;
            public IntPtr MenuName;
            public IntPtr ClassName;
            public IntPtr SmallIcon;
        }

        [LibraryImport("user32.dll", SetLastError = true)]
        private static partial ushort RegisterClassExW(in WndClassEx wc);

        [LibraryImport("user32.dll", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
        private static partial IntPtr CreateWindowExW(uint exStyle, string className, string windowName, uint style,
            int x, int y, int width, int height, IntPtr parent, IntPtr menu, IntPtr instance, IntPtr param);

        [LibraryImport("user32.dll")]
        private static partial IntPtr DefWindowProcW(IntPtr hwnd, uint msg, IntPtr wParam, IntPtr lParam);

        [LibraryImport("user32.dll")]
        [return: MarshalAs(UnmanagedType.Bool)]
        private static partial bool DestroyWindow(IntPtr hwnd);

        [LibraryImport("kernel32.dll", StringMarshalling = StringMarshalling.Utf16)]
        private static partial IntPtr GetModuleHandleW(string? name);
    }

    private const uint ImageIcon = 1;
    private const uint LrLoadFromFile = 0x00000010;
    private const int SmCxSmIcon = 49, SmCySmIcon = 50;
    private static readonly IntPtr IdiApplication = 32512;

    [LibraryImport("user32.dll", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    private static partial IntPtr LoadImageW(IntPtr instance, string name, uint type, int width, int height, uint flags);

    [LibraryImport("user32.dll")]
    private static partial IntPtr LoadIconW(IntPtr instance, IntPtr name);

    [LibraryImport("user32.dll")]
    private static partial int GetSystemMetrics(int index);

    [LibraryImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool DestroyIcon(IntPtr icon);
}
