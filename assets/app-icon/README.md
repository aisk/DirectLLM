# DirectLLM icon

The app icon and the monochrome tray glyph, as SVG sources with a script that renders every file the app needs. Nothing here is wired into the app yet; "Integration" below lists what to change.

![The icon at each size, the tray glyph, and a Start and taskbar mock](preview/contact-sheet.png)

## The mark

Three flat layers cut by one arc.

- **Layers**: a model is a stack of layers, and DirectLLM's work is deciding where each one lives (GPU, RAM, disk).
- **The arc**: the stack bulges to one side, toward whatever connects to it. The server is the centre of the app.
- **The silhouette** is a D, which keeps a link to the old drawn "D" tray icon.

It follows the Windows 11 app icon guidance where that agrees with the brief: a simple front-on shape with no perspective, rounded outer corners, no plate, a muted palette, and separate drawings for the small sizes. It leaves out Fluent's gradients and layer shadows on purpose: the brief is flat colour blocks.

## Palette

| Role | Colour | Where |
|---|---|---|
| Slate | `#4F6E8E` | top layer |
| Steel blue | `#7395B0` | middle layer |
| Sand | `#D6B88E` | bottom layer |
| Glyph black | `#1A1A1A` | tray glyph on a light taskbar |
| Glyph white | `#FFFFFF` | tray glyph on a dark taskbar |
| Busy green | `#6FAE7C` | optional tray state dot |
| Error red | `#D0675F` | optional tray state dot |

All three layer colours are mid-tones with low saturation, so the icon needs no outline on a light or a dark background. The colours are CSS classes at the top of each SVG; the two dot colours and the glyph white are constants at the top of `render/Program.cs`.

## Files

| File | What |
|---|---|
| `icon.svg` | Master drawing, 256 units, on an 8-unit grid (layers 64 high, gaps 16). Used for every size without a fitted drawing |
| `icon-16.svg`, `icon-20.svg`, `icon-24.svg` | The same mark drawn on the 16, 20 and 24 px grids, so every layer edge is on a whole pixel. Also rendered at twice the size (32, 40, 48) |
| `tray/tray-16.svg`, `tray-20.svg`, `tray-24.svg` | The tray glyph: the same geometry in one colour. The sources are black; the script swaps the colour for white to make the dark-taskbar set |
| `concepts/*.svg` | The five concepts sketched; `preview/concepts.png` shows them side by side |
| `render.ps1`, `render/` | The render script: a small .NET program using Svg.Skia |
| `preview/` | The contact sheet and the concept sheet (committed, rewritten by each render) |
| `out/` | Render output (not committed) |

## Rendering

```powershell
.\assets\app-icon\render.ps1            # to assets\app-icon\out
.\assets\app-icon\render.ps1 -Out D:\x  # somewhere else
```

It needs only the .NET SDK. It writes:

- `out\msix\`: `Square44x44Logo`, `Square150x150Logo`, `Wide310x150Logo`, `StoreLogo` and `SplashScreen` at scale 100, 125, 150, 200 and 400, and `Square44x44Logo.targetsize-N` with its `_altform-unplated` and `_altform-lightunplated` copies for N = 16, 20, 24, 30, 32, 36, 40, 48, 60, 64, 72, 80, 96, 256.
- `out\ico\DirectLLM.ico`: 16, 20, 24, 32, 40, 48, 64, 256.
- `out\ico\tray-dark.ico` (white glyph) and `tray-light.ico` (black glyph): 16, 20, 24, 32, 40, 48. Their optional state variants: `-off` (the glyph at 45% opacity: server stopped or no model), `-busy` (a green dot: loading or generating), `-error` (a red dot). The glyph itself stays one colour; the dots are drawn by the script, not by the SVGs. Drop the variants if a single glyph is enough.
- `out\tray\`: the same glyphs as PNG at 16, 20, 24 and 32.
- `preview\contact-sheet.png` and `preview\concepts.png`.

After changing a drawing, look at the 600% row of the contact sheet: a soft horizontal edge there means a layer is off the pixel grid.

## Concepts considered

1. **Layers** (chosen): described above. The only one that stays the same picture from 256 px down to 16 px and in one colour, because it is made of horizontal bars that sit on whole pixels.
2. **Core**: a sand block inside a two-tone arc, a local core serving outward. Reads well large; at 16 px the ring thins to one pixel and the core becomes a dot.
3. **Stream**: three shrinking squares leaving a block, tokens flowing out. The small squares vanish at 24 px and below, and the mark has no clear outline.
4. **Planes**: three offset rounded squares. Legible, but it is the generic "copy" or "layers" picture.
5. **Hub**: one node wired to three clients. Too many parts; mush at 24 px, and close to a network or org-chart symbol.

## Integration

Not done in this change. The files to touch:

- `src\DirectLLM.App\Assets\`: delete the five placeholder PNGs and copy in everything from `out\msix\` (67 files). `Package.appxmanifest` needs no change: it names `Assets\Square44x44Logo.png`, `Assets\Square150x150Logo.png`, `Assets\Wide310x150Logo.png`, `Assets\SplashScreen.png` and `Assets\StoreLogo.png`, and the resource index resolves those to the `scale-` and `targetsize-` files. The csproj's `<Content Include="Assets\*.png" />` already picks them up.
- `src\DirectLLM.App\Assets\DirectLLM.ico` (from `out\ico\`): add `<ApplicationIcon>Assets\DirectLLM.ico</ApplicationIcon>` to `DirectLLM.App.csproj` for the exe, ship the file as content, and call `AppWindow.SetIcon` with it in `MainWindow` so the unpackaged build shows it in the title bar and the taskbar.
- `src\DirectLLM.App\Assets\tray-dark*.ico` and `tray-light*.ico` (from `out\ico\`), as content.
- `src\DirectLLM.App\Platform\TrayIcon.cs`: replace `Draw(Color)` with loading one of those files at the small-icon size (`LoadImage` with `GetSystemMetrics(SM_CXSMICON)`, so the 20 and 24 px drawings are used at 125% and 150%). Pick `tray-light` when `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\SystemUsesLightTheme` is 1, else `tray-dark` (this is the taskbar's theme, not the app's), and reload when it changes (`WM_SETTINGCHANGE` with `ImmersiveColorSet`). Map `TrayIconState`: `NoModel` to `-off`, `Working` to `-busy`, `Error` to `-error`, the rest to the plain glyph.
- `docs\design-app.md` section 6.1 describes the tray icon as a drawn "D" in four colours; update it with the change.
- `tools\pack-msix.ps1`: check that the package lists the new asset files.
