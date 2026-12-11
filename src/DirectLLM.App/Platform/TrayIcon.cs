using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Text;
using System.Runtime.InteropServices;
using DirectLLM.App.Services;
using DirectLLM.App.ViewModels;
using H.NotifyIcon.Core;
using Microsoft.UI.Dispatching;

namespace DirectLLM.App.Platform;

/// <summary>The notification-area icon for <see cref="TrayViewModel"/>, with H.NotifyIcon's core package (a native
/// popup menu; its WinUI package would pull in the Windows App SDK metapackage, see the csproj): a drawn "D" coloured
/// by state, the tooltip, and the menu rebuilt from <see cref="TrayViewModel.Menu"/>. A double-click opens the window.
/// Menu clicks arrive on the icon's message thread and run on the UI thread.</summary>
internal sealed partial class TrayIcon : IDisposable
{
    private readonly TrayViewModel _model;
    private readonly TrayIconWithContextMenu _icon;
    private readonly DispatcherQueue _ui;
    private TrayIconState? _shown;
    private IntPtr _hicon;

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
    }

    private void Run(TrayItem item) => _ui.TryEnqueue(() => _model.RunAsync(item).Forget("the tray menu"));

    private void Update()
    {
        if (_shown != _model.IconState)
        {
            _shown = _model.IconState;
            IntPtr old = _hicon;
            _hicon = Draw(_model.IconState switch
            {
                TrayIconState.NoModel => Color.FromArgb(0x70, 0x70, 0x70),
                TrayIconState.Working => Color.FromArgb(0x0F, 0x7B, 0x0F),
                TrayIconState.Error => Color.FromArgb(0xC4, 0x2B, 0x1C),
                _ => Color.FromArgb(0x00, 0x5F, 0xB8),
            });
            if (_icon.IsCreated)
            {
                _icon.UpdateIcon(_hicon);
            }
            else
            {
                _icon.Icon = _hicon;
            }
            if (old != IntPtr.Zero)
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

    /// <summary>A 32-pixel rounded square in <paramref name="background"/> with a white "D".</summary>
    private static IntPtr Draw(Color background)
    {
        using var bitmap = new Bitmap(32, 32);
        using (Graphics g = Graphics.FromImage(bitmap))
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;
            g.TextRenderingHint = TextRenderingHint.AntiAliasGridFit;
            using var path = new GraphicsPath();
            const int r = 8;
            path.AddArc(0, 0, r, r, 180, 90);
            path.AddArc(31 - r, 0, r, r, 270, 90);
            path.AddArc(31 - r, 31 - r, r, r, 0, 90);
            path.AddArc(0, 31 - r, r, r, 90, 90);
            path.CloseFigure();
            using var fill = new SolidBrush(background);
            g.FillPath(fill, path);
            using var font = new Font("Segoe UI", 17, FontStyle.Bold, GraphicsUnit.Pixel);
            using var format = new StringFormat { Alignment = StringAlignment.Center, LineAlignment = StringAlignment.Center };
            g.DrawString("D", font, Brushes.White, new RectangleF(0, 1, 32, 32), format);
        }
        return bitmap.GetHicon();
    }

    /// <summary>A balloon notification from the icon.</summary>
    public void Notify(string title, string message) => _icon.ShowNotification(title, message);

    public void Dispose()
    {
        _icon.Dispose();
        if (_hicon != IntPtr.Zero)
        {
            DestroyIcon(_hicon);
            _hicon = IntPtr.Zero;
        }
    }

    [LibraryImport("user32.dll")]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static partial bool DestroyIcon(IntPtr icon);
}
