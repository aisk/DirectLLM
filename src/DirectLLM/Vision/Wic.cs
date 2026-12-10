using System.Runtime.InteropServices;

namespace DirectLLM.Vision;

/// <summary>The few Windows Imaging Component calls image input needs (decode to 24-bit RGB, and encode for tests),
/// through the COM vtables directly: no binding library for a dozen methods. Slot numbers are the interfaces'
/// declaration order (IUnknown takes 0-2).</summary>
internal static unsafe class Wic
{
    private static readonly Guid ClsidImagingFactory = new("cacaf262-9370-4615-a13b-9f5539da4c0a");
    private static readonly Guid IidImagingFactory = new("ec5ec8a9-c395-4314-9c77-54d7a935ff70");
    private static readonly Guid PixelFormat24bppRgb = new("6fddc324-4e03-4bfe-b185-3d77768dc90d");
    private static readonly Guid PixelFormat24bppBgr = new("6fddc324-4e03-4bfe-b185-3d77768dc90c");

    public static readonly Guid ContainerPng = new("1b7cfaf4-713f-473c-bbcd-6137425faeaf");
    public static readonly Guid ContainerJpeg = new("19e4a5aa-5662-4fc5-a0c0-1758028e1057");

    private const uint ClsctxInprocServer = 1;
    private const uint CoinitMultithreaded = 0;
    private const int DecodeMetadataCacheOnLoad = 1;
    private const int EncoderNoCache = 2;
    private const int StreamSeekCur = 1;

    [DllImport("ole32.dll")]
    private static extern int CoInitializeEx(void* reserved, uint coInit);

    [DllImport("ole32.dll")]
    private static extern void CoUninitialize();

    [DllImport("ole32.dll")]
    private static extern int CoCreateInstance(Guid* clsid, void* outer, uint context, Guid* iid, void** result);

    /// <summary>Decodes the first frame of <paramref name="encoded"/> to [height][width][3] RGB.</summary>
    public static (int Width, int Height, byte[] Rgb) Decode(byte[] encoded, int maxSide)
    {
        using var com = new ComScope();
        void* factory = null, stream = null, decoder = null, frame = null, converter = null;
        try
        {
            factory = CreateFactory();
            fixed (byte* data = encoded)
            {
                Check(Call(factory, 14, &stream), "CreateStream");
                Check(((delegate* unmanaged[Stdcall]<void*, byte*, uint, int>)Slot(stream, 16))(stream, data, (uint)encoded.Length),
                    "InitializeFromMemory");
                Check(((delegate* unmanaged[Stdcall]<void*, void*, Guid*, int, void**, int>)Slot(factory, 4))(
                    factory, stream, null, DecodeMetadataCacheOnLoad, &decoder), "CreateDecoderFromStream");
                Check(((delegate* unmanaged[Stdcall]<void*, uint, void**, int>)Slot(decoder, 13))(decoder, 0, &frame), "GetFrame");
                Check(Call(factory, 10, &converter), "CreateFormatConverter");
                Guid format = PixelFormat24bppRgb;
                Check(((delegate* unmanaged[Stdcall]<void*, void*, Guid*, int, void*, double, int, int>)Slot(converter, 8))(
                    converter, frame, &format, 0, null, 0.0, 0), "FormatConverter.Initialize");
                uint w, h;
                Check(((delegate* unmanaged[Stdcall]<void*, uint*, uint*, int>)Slot(converter, 3))(converter, &w, &h), "GetSize");
                if (w == 0 || h == 0 || w > maxSide || h > maxSide)
                {
                    throw new InvalidDataException($"image size {w}x{h} is out of range (1 to {maxSide})");
                }
                uint stride = w * 3;
                byte[] rgb = new byte[(long)stride * h];
                fixed (byte* dst = rgb)
                {
                    Check(((delegate* unmanaged[Stdcall]<void*, void*, uint, uint, byte*, int>)Slot(converter, 7))(
                        converter, null, stride, (uint)rgb.Length, dst), "CopyPixels");
                }
                return ((int)w, (int)h, rgb);
            }
        }
        finally
        {
            Release(converter);
            Release(frame);
            Release(decoder);
            Release(stream);
            Release(factory);
        }
    }

    /// <summary>Encodes [height][width][3] RGB in a container format (<see cref="ContainerPng"/>,
    /// <see cref="ContainerJpeg"/>).</summary>
    public static byte[] Encode(int width, int height, byte[] rgb, Guid container)
    {
        using var com = new ComScope();
        void* factory = null, stream = null, encoder = null, frame = null, options = null;
        // The encoded image goes into a fixed buffer; raw size plus headroom fits any PNG or JPEG of it.
        byte[] buffer = new byte[(long)width * height * 3 + (1 << 20)];
        try
        {
            factory = CreateFactory();
            byte[] pixels = rgb;
            fixed (byte* outp = buffer)
            {
                Check(Call(factory, 14, &stream), "CreateStream");
                Check(((delegate* unmanaged[Stdcall]<void*, byte*, uint, int>)Slot(stream, 16))(stream, outp, (uint)buffer.Length),
                    "InitializeFromMemory");
                Check(((delegate* unmanaged[Stdcall]<void*, Guid*, Guid*, void**, int>)Slot(factory, 8))(factory, &container, null, &encoder),
                    "CreateEncoder");
                Check(((delegate* unmanaged[Stdcall]<void*, void*, int, int>)Slot(encoder, 3))(encoder, stream, EncoderNoCache),
                    "Encoder.Initialize");
                Check(((delegate* unmanaged[Stdcall]<void*, void**, void**, int>)Slot(encoder, 10))(encoder, &frame, &options),
                    "CreateNewFrame");
                Check(((delegate* unmanaged[Stdcall]<void*, void*, int>)Slot(frame, 3))(frame, options), "Frame.Initialize");
                Check(((delegate* unmanaged[Stdcall]<void*, uint, uint, int>)Slot(frame, 4))(frame, (uint)width, (uint)height), "SetSize");
                Guid format = PixelFormat24bppRgb;
                Check(((delegate* unmanaged[Stdcall]<void*, Guid*, int>)Slot(frame, 6))(frame, &format), "SetPixelFormat");
                if (format == PixelFormat24bppBgr)
                {
                    // The PNG and JPEG encoders take BGR.
                    pixels = (byte[])rgb.Clone();
                    for (int i = 0; i < pixels.Length; i += 3)
                    {
                        (pixels[i], pixels[i + 2]) = (pixels[i + 2], pixels[i]);
                    }
                }
                else if (format != PixelFormat24bppRgb)
                {
                    throw new NotSupportedException($"the encoder takes pixel format {format}, not 24-bit RGB or BGR");
                }
                fixed (byte* src = pixels)
                {
                    Check(((delegate* unmanaged[Stdcall]<void*, uint, uint, uint, byte*, int>)Slot(frame, 10))(
                        frame, (uint)height, (uint)(width * 3), (uint)pixels.Length, src), "WritePixels");
                }
                Check(((delegate* unmanaged[Stdcall]<void*, int>)Slot(frame, 12))(frame), "Frame.Commit");
                Check(((delegate* unmanaged[Stdcall]<void*, int>)Slot(encoder, 11))(encoder), "Encoder.Commit");
                ulong size;
                // IStream::Seek(0, STREAM_SEEK_CUR) gives the bytes written.
                Check(((delegate* unmanaged[Stdcall]<void*, long, int, ulong*, int>)Slot(stream, 5))(stream, 0, StreamSeekCur, &size),
                    "Seek");
                return buffer.AsSpan(0, checked((int)size)).ToArray();
            }
        }
        finally
        {
            Release(options);
            Release(frame);
            Release(encoder);
            Release(stream);
            Release(factory);
        }
    }

    private static void* CreateFactory()
    {
        void* factory = null;
        Guid clsid = ClsidImagingFactory, iid = IidImagingFactory;
        Check(CoCreateInstance(&clsid, null, ClsctxInprocServer, &iid, &factory), "CoCreateInstance(WICImagingFactory)");
        return factory;
    }

    private static void* Slot(void* obj, int index) => (*(void***)obj)[index];

    /// <summary>A method that only returns an interface pointer.</summary>
    private static int Call(void* obj, int slot, void** result) =>
        ((delegate* unmanaged[Stdcall]<void*, void**, int>)Slot(obj, slot))(obj, result);

    private static void Release(void* obj)
    {
        if (obj != null)
        {
            ((delegate* unmanaged[Stdcall]<void*, uint>)Slot(obj, 2))(obj);
        }
    }

    private static void Check(int hr, string what)
    {
        if (hr < 0)
        {
            throw new InvalidDataException($"{what} failed (HRESULT 0x{hr:X8})");
        }
    }

    /// <summary>COM initialized for the calling thread for the duration (a thread already in an apartment keeps it).</summary>
    private readonly struct ComScope : IDisposable
    {
        private readonly bool _initialized;

        public ComScope()
        {
            // S_OK or S_FALSE: balanced by CoUninitialize; RPC_E_CHANGED_MODE (an STA thread): COM is usable as it is.
            _initialized = CoInitializeEx(null, CoinitMultithreaded) >= 0;
        }

        public void Dispose()
        {
            if (_initialized)
            {
                CoUninitialize();
            }
        }
    }
}
