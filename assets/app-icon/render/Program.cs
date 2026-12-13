// Renders the icon sources in assets/app-icon: the MSIX logo set, the .ico files and the preview sheets.
// Usage: IconRender <icon folder> <output folder>   (see ../render.ps1)

using SkiaSharp;
using Svg.Skia;

string source = Path.GetFullPath(args.Length > 0 ? args[0] : ".");
string output = Path.GetFullPath(args.Length > 1 ? args[1] : Path.Combine(source, "out"));

const string GlyphBlack = "#1A1A1A";
const string GlyphWhite = "#FFFFFF";
SKColor busyDot = SKColor.Parse("#6FAE7C");
SKColor errorDot = SKColor.Parse("#D0675F");

var art = new Artwork(source);

RenderMsix(Path.Combine(output, "msix"));
RenderIcons(Path.Combine(output, "ico"));
RenderTrayPngs(Path.Combine(output, "tray"));
RenderConceptSheet(Path.Combine(source, "concepts", "bottle"), Path.Combine(source, "preview", "concepts.png"));
RenderContactSheet(Path.Combine(source, "preview", "contact-sheet.png"));
Console.WriteLine($"Rendered to {output} and {Path.Combine(source, "preview")}");

// ---- MSIX logos (the names Package.appxmanifest and MakePri expect) ----

void RenderMsix(string dir)
{
    Directory.CreateDirectory(dir);
    int[] scales = [100, 125, 150, 200, 400];
    foreach (int scale in scales)
    {
        // name, canvas width and height, icon size; all in pixels at scale 100
        (string Name, int Width, int Height, int Icon)[] logos =
        [
            ("Square44x44Logo", 44, 44, 36),
            ("Square150x150Logo", 150, 150, 72),
            ("Wide310x150Logo", 310, 150, 72),
            ("StoreLogo", 50, 50, 40),
            ("SplashScreen", 620, 300, 120),
        ];
        foreach (var logo in logos)
        {
            int w = Px(logo.Width, scale), h = Px(logo.Height, scale), icon = Px(logo.Icon, scale);
            using SKBitmap bitmap = NewBitmap(w, h);
            using (var canvas = new SKCanvas(bitmap))
            {
                art.DrawIcon(canvas, (w - icon) / 2, (h - icon) / 2, icon);
            }
            Save(bitmap, Path.Combine(dir, $"{logo.Name}.scale-{scale}.png"));
        }
    }
    // The taskbar, Start, Alt+Tab and Explorer pick these by pixel size. The icon has no plate, so the plated,
    // unplated and light-unplated files are the same picture.
    int[] targets = [16, 20, 24, 30, 32, 36, 40, 48, 60, 64, 72, 80, 96, 256];
    foreach (int size in targets)
    {
        using SKBitmap bitmap = art.Icon(size);
        foreach (string suffix in new[] { "", "_altform-unplated", "_altform-lightunplated" })
        {
            Save(bitmap, Path.Combine(dir, $"Square44x44Logo.targetsize-{size}{suffix}.png"));
        }
    }
}

static int Px(int value, int scale) => (int)Math.Round(value * scale / 100.0);

// ---- .ico files ----

void RenderIcons(string dir)
{
    Directory.CreateDirectory(dir);
    WriteIco(Path.Combine(dir, "DirectLLM.ico"), [16, 20, 24, 32, 40, 48, 64, 256], art.Icon);
    foreach (var (theme, state, _) in TrayVariants())
    {
        WriteIco(Path.Combine(dir, TrayName(theme, state) + ".ico"), [16, 20, 24, 32, 40, 48], size => Tray(theme, state, size));
    }
}

void RenderTrayPngs(string dir)
{
    Directory.CreateDirectory(dir);
    foreach (var (theme, state, _) in TrayVariants())
    {
        foreach (int size in new[] { 16, 20, 24, 32 })
        {
            using SKBitmap bitmap = Tray(theme, state, size);
            Save(bitmap, Path.Combine(dir, $"{TrayName(theme, state)}-{size}.png"));
        }
    }
}

// "dark" is the white glyph for a dark taskbar, "light" the black glyph for a light one.
static IEnumerable<(string Theme, TrayState State, string Label)> TrayVariants()
{
    foreach (string theme in new[] { "dark", "light" })
    {
        yield return (theme, TrayState.Serving, "serving");
        yield return (theme, TrayState.Off, "stopped");
        yield return (theme, TrayState.Busy, "working");
        yield return (theme, TrayState.Error, "error");
        yield return (theme, TrayState.BusyDot, "working (dot)");
        yield return (theme, TrayState.ErrorDot, "error (dot)");
    }
}

static string TrayName(string theme, TrayState state) =>
    state switch
    {
        TrayState.Serving => $"tray-{theme}",
        TrayState.BusyDot => $"tray-{theme}-busy-dot",
        TrayState.ErrorDot => $"tray-{theme}-error-dot",
        _ => $"tray-{theme}-{state.ToString().ToLowerInvariant()}",
    };

// The tray glyph at one pixel size. Serving, Off, Busy and Error are drawn in the SVG, in one colour. BusyDot and
// ErrorDot are the coloured alternative: the serving glyph with a hole in the lower right corner and a dot in it.
SKBitmap Tray(string theme, TrayState state, int size)
{
    SKBitmap bitmap = NewBitmap(size, size);
    using var canvas = new SKCanvas(bitmap);
    bool dot = state is TrayState.BusyDot or TrayState.ErrorDot;
    string group = dot ? "serving" : state.ToString().ToLowerInvariant();
    art.DrawTray(canvas, 0, 0, size, group, theme == "dark" ? GlyphWhite : GlyphBlack);
    if (dot)
    {
        float unit = size / 16f;
        float cx = size - 3.5f * unit, cy = size - 3.5f * unit;
        using var clear = new SKPaint { BlendMode = SKBlendMode.Clear, IsAntialias = true };
        canvas.DrawCircle(cx, cy, 4.5f * unit, clear);
        using var fill = new SKPaint { Color = state == TrayState.ErrorDot ? errorDot : busyDot, IsAntialias = true };
        canvas.DrawCircle(cx, cy, 3.5f * unit, fill);
    }
    return bitmap;
}

// ---- Preview sheets ----

void RenderConceptSheet(string folder, string path)
{
    string[] files = [.. Directory.GetFiles(folder, "*.svg").Order()];
    int[] sizes = [192, 64, 48, 32, 24, 16];
    const int rowHeight = 232, pad = 24;
    int half = pad + sizes.Sum(s => s + pad);
    using SKBitmap sheet = NewBitmap(half * 2, rowHeight * files.Length);
    using var canvas = new SKCanvas(sheet);
    for (int side = 0; side < 2; side++)
    {
        Theme theme = side == 0 ? Theme.Light : Theme.Dark;
        Fill(canvas, side * half, 0, half, sheet.Height, theme.Back);
        for (int i = 0; i < files.Length; i++)
        {
            int x = side * half + pad;
            Text(canvas, Path.GetFileNameWithoutExtension(files[i]), x, i * rowHeight + 18, 12, theme.Text);
            foreach (int size in sizes)
            {
                Artwork.DrawSvg(canvas, File.ReadAllText(files[i]), x, i * rowHeight + (rowHeight - size) / 2 + 8, size);
                x += size + pad;
            }
        }
    }
    Save(sheet, path);
}

void RenderContactSheet(string path)
{
    const int half = 720, height = 1010;
    using SKBitmap sheet = NewBitmap(half * 2, height);
    using var canvas = new SKCanvas(sheet);
    for (int side = 0; side < 2; side++)
    {
        Theme theme = side == 0 ? Theme.Light : Theme.Dark;
        string tray = side == 0 ? "light" : "dark";
        int left = side * half;
        Fill(canvas, left, 0, half, height, theme.Back);
        int x0 = left + 32;

        // 1. The app icon at each size.
        Text(canvas, "App icon", x0, 34, 13, theme.Text);
        int x = x0;
        foreach (int size in new[] { 256, 64, 48, 32, 24, 20, 16 })
        {
            using SKBitmap icon = art.Icon(size);
            canvas.DrawBitmap(icon, x, 52 + (256 - size));
            Text(canvas, size.ToString(), x, 52 + 256 + 18, 11, theme.Dim);
            x += size + 24;
        }

        // 2. The small sizes magnified 6 times, pixel for pixel.
        Text(canvas, "16, 20 and 24 px at 600%: app icon, tray glyph", x0, 372, 13, theme.Text);
        x = x0;
        foreach (int size in new[] { 16, 20, 24 })
        {
            using SKBitmap icon = art.Icon(size);
            Magnify(canvas, icon, x, 388, 6, theme.Panel);
            using SKBitmap glyph = Tray(tray, TrayState.Serving, size);
            Magnify(canvas, glyph, x, 388 + 24 * 6 + 12, 6, theme.Panel);
            x += size * 6 + 12;
        }

        // 3. The tray glyph and its optional states at 16, 20, 24 and 32 px.
        int sx = x0 + 400;
        Text(canvas, "Tray glyph and states", sx, 372, 13, theme.Text);
        int row = 0;
        foreach (var (variantTheme, state, label) in TrayVariants())
        {
            if (variantTheme != tray)
            {
                continue;
            }
            int y = 392 + row * 46;
            Fill(canvas, sx, y, 280, 40, theme.Taskbar);
            int gx = sx + 12;
            foreach (int size in new[] { 16, 20, 24, 32 })
            {
                using SKBitmap glyph = Tray(tray, state, size);
                canvas.DrawBitmap(glyph, gx, y + (40 - size) / 2);
                gx += size + 14;
            }
            Text(canvas, label, gx + 8, y + 25, 12, theme.Text);
            row++;
        }

        // 4. A Start menu mock: pinned apps at 32 px.
        const int startY = 730;
        Text(canvas, "Start and taskbar mock", x0, startY - 14, 13, theme.Text);
        using (var panel = new SKPaint { Color = theme.Panel, IsAntialias = true })
        {
            canvas.DrawRoundRect(x0, startY, 656, 150, 8, 8, panel);
        }
        string[] names = ["Files", "Terminal", "DirectLLM", "Settings", "Store", "Notes"];
        for (int i = 0; i < names.Length; i++)
        {
            int cx = x0 + 60 + i * 107;
            if (names[i] == "DirectLLM")
            {
                using SKBitmap icon = art.Icon(32);
                canvas.DrawBitmap(icon, cx - 16, startY + 40);
            }
            else
            {
                Placeholder(canvas, cx - 16, startY + 40, 32, theme, i);
            }
            Text(canvas, names[i], cx, startY + 100, 12, theme.Text, SKTextAlign.Center);
        }

        // 5. A taskbar mock: 48 px high, app icons at 24 px, tray glyphs at 16 px.
        const int barY = 912;
        Fill(canvas, left, barY, half, 48, theme.Taskbar);
        for (int i = 0; i < 5; i++)
        {
            int ix = left + 240 + i * 44;
            if (i == 2)
            {
                using (var hover = new SKPaint { Color = theme.Text.WithAlpha(20), IsAntialias = true })
                {
                    canvas.DrawRoundRect(ix - 8, barY + 4, 40, 40, 4, 4, hover);
                }
                using SKBitmap icon = art.Icon(24);
                canvas.DrawBitmap(icon, ix, barY + 12);
                using var pill = new SKPaint { Color = theme.Dim, IsAntialias = true };
                canvas.DrawRoundRect(ix + 9, barY + 42, 6, 3, 1.5f, 1.5f, pill);
            }
            else
            {
                Placeholder(canvas, ix, barY + 12, 24, theme, i);
            }
        }
        int tx = left + half - 210;
        using (var stroke = new SKPaint { Color = theme.Text, IsAntialias = true, Style = SKPaintStyle.Stroke, StrokeWidth = 1.2f })
        {
            canvas.DrawLine(tx, barY + 26, tx + 4, barY + 22, stroke);
            canvas.DrawLine(tx + 4, barY + 22, tx + 8, barY + 26, stroke);
            canvas.DrawCircle(tx + 60, barY + 24, 6.5f, stroke);
            canvas.DrawRoundRect(tx + 80, barY + 18, 16, 12, 2, 2, stroke);
        }
        using (SKBitmap glyph = Tray(tray, TrayState.Serving, 16))
        {
            canvas.DrawBitmap(glyph, tx + 24, barY + 16);
        }
        Text(canvas, "15:42", tx + 190, barY + 21, 12, theme.Text, SKTextAlign.Right);
        Text(canvas, "2026/12/13", tx + 190, barY + 37, 12, theme.Text, SKTextAlign.Right);
        Text(canvas, side == 0 ? "Light taskbar: black glyph" : "Dark taskbar: white glyph", x0, barY + 76, 12, theme.Dim);
    }
    Save(sheet, path);
}

static void Placeholder(SKCanvas canvas, int x, int y, int size, Theme theme, int index)
{
    using var paint = new SKPaint { Color = theme.Text.WithAlpha((byte)(40 + index * 9)), IsAntialias = true };
    canvas.DrawRoundRect(x + 1, y + 1, size - 2, size - 2, size / 5f, size / 5f, paint);
}

static void Magnify(SKCanvas canvas, SKBitmap bitmap, int x, int y, int factor, SKColor back)
{
    Fill(canvas, x, y, bitmap.Width * factor, bitmap.Height * factor, back);
    using var paint = new SKPaint { FilterQuality = SKFilterQuality.None };
    canvas.DrawBitmap(bitmap, new SKRect(x, y, x + bitmap.Width * factor, y + bitmap.Height * factor), paint);
}

static void Fill(SKCanvas canvas, int x, int y, int w, int h, SKColor color)
{
    using var paint = new SKPaint { Color = color };
    canvas.DrawRect(x, y, w, h, paint);
}

static void Text(SKCanvas canvas, string text, float x, float y, float size, SKColor color, SKTextAlign align = SKTextAlign.Left)
{
    using SKTypeface face = SKTypeface.FromFamilyName("Segoe UI");
    using var paint = new SKPaint { Color = color, IsAntialias = true, Typeface = face, TextSize = size, TextAlign = align };
    canvas.DrawText(text, x, y, paint);
}

// ---- Files ----

static SKBitmap NewBitmap(int width, int height)
{
    var bitmap = new SKBitmap(new SKImageInfo(width, height, SKColorType.Bgra8888, SKAlphaType.Premul));
    bitmap.Erase(SKColors.Transparent);
    return bitmap;
}

static void Save(SKBitmap bitmap, string path)
{
    Directory.CreateDirectory(Path.GetDirectoryName(path)!);
    using SKData data = bitmap.Encode(SKEncodedImageFormat.Png, 100);
    File.WriteAllBytes(path, data.ToArray());
}

// An .ico with one image per size: 32-bit bitmaps below 256 px (every loader reads them), PNG at 256.
static void WriteIco(string path, int[] sizes, Func<int, SKBitmap> render)
{
    var images = new List<byte[]>();
    foreach (int size in sizes)
    {
        using SKBitmap bitmap = render(size);
        if (size >= 256)
        {
            using SKData png = bitmap.Encode(SKEncodedImageFormat.Png, 100);
            images.Add(png.ToArray());
            continue;
        }
        using var stream = new MemoryStream();
        using var w = new BinaryWriter(stream);
        int maskStride = (size + 31) / 32 * 4;
        w.Write(40); w.Write(size); w.Write(size * 2); w.Write((short)1); w.Write((short)32);
        w.Write(0); w.Write(size * size * 4 + maskStride * size); w.Write(0); w.Write(0); w.Write(0); w.Write(0);
        for (int y = size - 1; y >= 0; y--)
        {
            for (int x = 0; x < size; x++)
            {
                SKColor c = bitmap.GetPixel(x, y); // straight (unpremultiplied) alpha, as the format wants
                w.Write(c.Blue); w.Write(c.Green); w.Write(c.Red); w.Write(c.Alpha);
            }
        }
        w.Write(new byte[maskStride * size]); // the AND mask, unused with an alpha channel
        w.Flush();
        images.Add(stream.ToArray());
    }
    using var file = new BinaryWriter(File.Create(path));
    file.Write((short)0); file.Write((short)1); file.Write((short)sizes.Length);
    int offset = 6 + 16 * sizes.Length;
    for (int i = 0; i < sizes.Length; i++)
    {
        byte edge = (byte)(sizes[i] >= 256 ? 0 : sizes[i]);
        file.Write(edge); file.Write(edge); file.Write((byte)0); file.Write((byte)0);
        file.Write((short)1); file.Write((short)32); file.Write(images[i].Length); file.Write(offset);
        offset += images[i].Length;
    }
    foreach (byte[] image in images)
    {
        file.Write(image);
    }
}

enum TrayState { Serving, Off, Busy, Error, BusyDot, ErrorDot }

sealed record Theme(SKColor Back, SKColor Panel, SKColor Taskbar, SKColor Text, SKColor Dim)
{
    public static readonly Theme Light = new(SKColor.Parse("#F3F3F3"), SKColor.Parse("#FBFBFB"), SKColor.Parse("#E4EAF1"), SKColor.Parse("#1A1A1A"), SKColor.Parse("#6B6B6B"));
    public static readonly Theme Dark = new(SKColor.Parse("#202020"), SKColor.Parse("#2C2C2C"), SKColor.Parse("#1B2026"), SKColor.Parse("#FFFFFF"), SKColor.Parse("#A0A0A0"));
}

// The SVG sources. Sizes with a pixel-fitted drawing (16, 20, 24 and their doubles) use it; the rest use icon.svg.
sealed class Artwork(string source)
{
    private readonly string _master = File.ReadAllText(Path.Combine(source, "icon.svg"));
    private readonly Dictionary<int, string> _small = Load(source, "icon-");
    private readonly Dictionary<int, string> _tray = Load(Path.Combine(source, "tray"), "tray-");

    private static Dictionary<int, string> Load(string dir, string prefix) =>
        new[] { 16, 20, 24 }.ToDictionary(size => size, size => File.ReadAllText(Path.Combine(dir, $"{prefix}{size}.svg")));

    private static string? Fitted(Dictionary<int, string> drawings, int size) =>
        drawings.Keys.Where(grid => size == grid || size == grid * 2).Select(grid => drawings[grid]).FirstOrDefault();

    public SKBitmap Icon(int size)
    {
        var bitmap = new SKBitmap(new SKImageInfo(size, size, SKColorType.Bgra8888, SKAlphaType.Premul));
        bitmap.Erase(SKColors.Transparent);
        using var canvas = new SKCanvas(bitmap);
        DrawIcon(canvas, 0, 0, size);
        return bitmap;
    }

    public void DrawIcon(SKCanvas canvas, int x, int y, int size) => DrawSvg(canvas, Fitted(_small, size) ?? _master, x, y, size);

    // One state group of the tray drawing ("serving", "off", "busy", "error") in the given colour.
    public void DrawTray(SKCanvas canvas, int x, int y, int size, string group, string color)
    {
        string svg = Fitted(_tray, size) ?? _tray[24];
        svg = svg.Replace("<g id=\"serving\">", "<g id=\"serving\" display=\"none\">");
        svg = svg.Replace($"<g id=\"{group}\" display=\"none\">", $"<g id=\"{group}\">");
        DrawSvg(canvas, svg.Replace("fill: #1A1A1A", $"fill: {color}", StringComparison.OrdinalIgnoreCase), x, y, size);
    }

    public static void DrawSvg(SKCanvas canvas, string svg, int x, int y, int size)
    {
        using var picture = new SKSvg();
        picture.FromSvg(svg);
        SKRect box = picture.Picture!.CullRect;
        canvas.Save();
        canvas.Translate(x, y);
        canvas.Scale(size / box.Width);
        canvas.DrawPicture(picture.Picture);
        canvas.Restore();
    }
}
