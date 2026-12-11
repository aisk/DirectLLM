using System.Runtime.InteropServices;
using Windows.Graphics.Capture;
using Windows.Graphics.DirectX;
using Windows.Graphics.DirectX.Direct3D11;
using Windows.Graphics.Imaging;
using Windows.Storage.Streams;

// AppShot --hwnd <handle> --out <file.png>
// Captures one frame of a window with Windows.Graphics.Capture. Unlike a GDI copy of the screen, or PrintWindow, it
// sees what the compositor shows: WinUI content presented through DirectComposition or an overlay plane included.

long? hwnd = null;
string? output = null;
for (int i = 0; i < args.Length; i++)
{
    switch (args[i])
    {
        case "--hwnd" when i + 1 < args.Length:
            string h = args[++i];
            hwnd = h.StartsWith("0x", StringComparison.OrdinalIgnoreCase) ? Convert.ToInt64(h[2..], 16) : long.Parse(h);
            break;
        case "--out" when i + 1 < args.Length:
            output = Path.GetFullPath(args[++i]);
            break;
        default:
            Console.Error.WriteLine("usage: AppShot --hwnd <handle> --out <file.png>");
            return 2;
    }
}
if (hwnd is null || output is null)
{
    Console.Error.WriteLine("usage: AppShot --hwnd <handle> --out <file.png>");
    return 2;
}
if (!GraphicsCaptureSession.IsSupported())
{
    Console.Error.WriteLine("error: Windows.Graphics.Capture is not supported here");
    return 1;
}

// With the display off (power saving) the compositor stops composing DirectComposition content: WinUI windows then
// capture as an empty white client area. Turn the display on first, as user input would, and give the compositor a
// moment.
Interop.WakeDisplay();
await Task.Delay(1500);

IDirect3DDevice device = Interop.CreateDevice();
GraphicsCaptureItem item = Interop.CreateItemForWindow((nint)hwnd.Value);
using Direct3D11CaptureFramePool pool = Direct3D11CaptureFramePool.CreateFreeThreaded(device,
    DirectXPixelFormat.B8G8R8A8UIntNormalized, 1, item.Size);
using GraphicsCaptureSession session = pool.CreateCaptureSession(item);
session.IsCursorCaptureEnabled = false;
try
{
    if (OperatingSystem.IsWindowsVersionAtLeast(10, 0, 20348))
        session.IsBorderRequired = false;
}
catch (Exception)
{
    // Older Windows: the yellow border stays; it is outside the captured frame anyway.
}
var arrived = new TaskCompletionSource<Direct3D11CaptureFrame>(TaskCreationOptions.RunContinuationsAsynchronously);
pool.FrameArrived += (p, _) =>
{
    if (p.TryGetNextFrame() is { } f && !arrived.TrySetResult(f))
    {
        f.Dispose();
    }
};
session.StartCapture();
Direct3D11CaptureFrame frame;
try
{
    frame = await arrived.Task.WaitAsync(TimeSpan.FromSeconds(10));
}
catch (TimeoutException)
{
    Console.Error.WriteLine("error: no frame within 10 s (is the window minimized?)");
    return 1;
}
using (frame)
{
    using SoftwareBitmap bitmap = await SoftwareBitmap.CreateCopyFromSurfaceAsync(frame.Surface, BitmapAlphaMode.Premultiplied);
    Directory.CreateDirectory(Path.GetDirectoryName(output)!);
    using var memory = new InMemoryRandomAccessStream();
    BitmapEncoder encoder = await BitmapEncoder.CreateAsync(BitmapEncoder.PngEncoderId, memory);
    encoder.SetSoftwareBitmap(bitmap);
    await encoder.FlushAsync();
    memory.Seek(0);
    using FileStream file = File.Create(output);
    await memory.AsStreamForRead().CopyToAsync(file);
    Console.WriteLine($"{output} {bitmap.PixelWidth}x{bitmap.PixelHeight}");
}
return 0;

internal static unsafe class Interop
{
    private static readonly Guid IDXGIDevice = new("54ec77fa-1377-44e6-8c32-88fd5f44c84c");
    private static readonly Guid IGraphicsCaptureItemInterop = new("3628E81B-3CAC-4C60-B7F4-23CE0E0C3356");
    private static readonly Guid IGraphicsCaptureItem = new("79C3F95B-31F7-4EC2-A464-632EF5D30760");

    [DllImport("kernel32.dll")]
    private static extern uint SetThreadExecutionState(uint flags);

    [DllImport("user32.dll")]
    private static extern void mouse_event(uint flags, int dx, int dy, uint data, nuint extra);

    /// <summary>Turns the display on: ES_DISPLAY_REQUIRED, and a one-pixel mouse move there and back.</summary>
    public static void WakeDisplay()
    {
        const uint DisplayRequired = 2, Move = 1;
        SetThreadExecutionState(DisplayRequired);
        mouse_event(Move, 1, 0, 0, 0);
        mouse_event(Move, -1, 0, 0, 0);
    }

    [DllImport("d3d11.dll")]
    private static extern int D3D11CreateDevice(nint adapter, int driverType, nint software, uint flags, nint levels,
        uint levelCount, uint sdkVersion, out nint device, out int level, out nint context);

    [DllImport("d3d11.dll")]
    private static extern int CreateDirect3D11DeviceFromDXGIDevice(nint dxgiDevice, out nint graphicsDevice);

    public static IDirect3DDevice CreateDevice()
    {
        const int Hardware = 1, Warp = 5;
        const uint BgraSupport = 0x20;
        int hr = D3D11CreateDevice(0, Hardware, 0, BgraSupport, 0, 0, 7, out nint device, out _, out nint context);
        if (hr < 0)
        {
            Marshal.ThrowExceptionForHR(D3D11CreateDevice(0, Warp, 0, BgraSupport, 0, 0, 7, out device, out _, out context));
        }
        Marshal.Release(context);
        Guid iid = IDXGIDevice;
        Marshal.ThrowExceptionForHR(Marshal.QueryInterface(device, in iid, out nint dxgi));
        Marshal.Release(device);
        Marshal.ThrowExceptionForHR(CreateDirect3D11DeviceFromDXGIDevice(dxgi, out nint inspectable));
        Marshal.Release(dxgi);
        IDirect3DDevice result = WinRT.MarshalInterface<IDirect3DDevice>.FromAbi(inspectable);
        Marshal.Release(inspectable);
        return result;
    }

    public static GraphicsCaptureItem CreateItemForWindow(nint hwnd)
    {
        using WinRT.IObjectReference factory = WinRT.ActivationFactory.Get("Windows.Graphics.Capture.GraphicsCaptureItem");
        Guid interopIid = IGraphicsCaptureItemInterop;
        Marshal.ThrowExceptionForHR(Marshal.QueryInterface(factory.ThisPtr, in interopIid, out nint interop));
        try
        {
            // IGraphicsCaptureItemInterop::CreateForWindow is the first method after IUnknown's three.
            var createForWindow = (delegate* unmanaged[Stdcall]<nint, nint, Guid*, nint*, int>)(*(void***)interop)[3];
            Guid itemIid = IGraphicsCaptureItem;
            nint item;
            Marshal.ThrowExceptionForHR(createForWindow(interop, hwnd, &itemIid, &item));
            GraphicsCaptureItem result = GraphicsCaptureItem.FromAbi(item);
            Marshal.Release(item);
            return result;
        }
        finally
        {
            Marshal.Release(interop);
        }
    }
}
