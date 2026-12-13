# DirectLLM icon

The app icon and the monochrome tray glyph, as SVG sources with a script that renders every file the app needs. The rendered files are committed in `src/DirectLLM.App/Assets`, so the app builds without the renderer; "Integration" below lists where they are used.

![The icon at each size, the tray glyph, and a Start and taskbar mock](preview/contact-sheet.png)

## The mark

A corked bottle with a four-point star inside: a genie in a bottle. The helper is powerful, it lives in your own machine, and you call it up locally.

- **The bottle** is the PC: three flat blocks, body, neck and cork.
- **The star** stands for the spirit. A four-point sparkle on its own is what many AI products use, so the star never appears alone: it is always inside the bottle, and it is drawn a little taller than wide.

It follows the Windows 11 app icon guidance where that agrees with the brief: a simple front-on object with no perspective, rounded corners, no plate, a muted palette, and separate drawings for the small sizes. It leaves out Fluent's gradients and layer shadows on purpose: the brief is flat colour blocks.

## Palette

| Role | Colour | Where |
|---|---|---|
| Slate | `#4F6E8E` | bottle body |
| Steel blue | `#7395B0` | neck |
| Sand | `#D6B88E` | cork |
| Cream | `#F1E6D0` | star |
| Glyph black | `#1A1A1A` | tray glyph on a light taskbar |
| Glyph white | `#FFFFFF` | tray glyph on a dark taskbar |

The body, neck and cork are low-saturation mid-tones, so the icon needs no outline on a light or a dark background. The colours are CSS classes at the top of each SVG; the glyph white is a constant at the top of `render/Program.cs`.

## Files

| File | What |
|---|---|
| `icon.svg` | Master drawing, 256 units, on an 8-unit grid. Used for every size without a fitted drawing |
| `icon-16.svg`, `icon-20.svg`, `icon-24.svg` | The same mark drawn on the 16, 20 and 24 px grids: straight edges on whole pixels, the star centred on a pixel. Also rendered at twice the size (32, 40, 48) |
| `tray/tray-16.svg`, `tray-20.svg`, `tray-24.svg` | The tray glyph in one colour, one `<g>` per state (below). The sources are black; the script makes the white set by swapping the colour |
| `concepts/bottle/*.svg` | The six bottle variations sketched; `preview/concepts.png` shows them side by side |
| `concepts/round1/` | The first round, kept for reference: five unrelated concepts, and in `layers/` the finished set of the one first chosen (`preview/round1-concepts.png`, `preview/round1-layers.png`) |
| `render.ps1`, `render/` | The render script: a small .NET program using Svg.Skia |
| `preview/` | The contact sheet and the concept sheet (committed, rewritten by each render) |
| `out/` | Render output (not committed; the app's copy is in `src/DirectLLM.App/Assets`) |

## Tray states

The tray glyph is the bottle in one colour. Its states are drawn in the SVGs and stay strictly monochrome:

| State | Drawing | File suffix |
|---|---|---|
| Serving | solid bottle, the star cut out of it | none |
| Stopped, or no model | empty bottle (outline) | `-off` |
| Loading or generating | empty bottle with a small solid star | `-busy` |
| Error | empty bottle with an exclamation mark | `-error` |

## Rendering

```powershell
.\assets\app-icon\render.ps1            # to assets\app-icon\out
.\assets\app-icon\render.ps1 -Out D:\x  # somewhere else
.\assets\app-icon\render.ps1 -UpdateApp # and copy the logos and .ico files into src\DirectLLM.App\Assets
```

It needs only the .NET SDK. It writes:

- `out\msix\`: `Square44x44Logo`, `Square150x150Logo`, `Wide310x150Logo`, `StoreLogo` and `SplashScreen` at scale 100, 125, 150, 200 and 400, and `Square44x44Logo.targetsize-N` with its `_altform-unplated` and `_altform-lightunplated` copies for N = 16, 20, 24, 30, 32, 36, 40, 48, 60, 64, 72, 80, 96, 256.
- `out\ico\DirectLLM.ico`: 16, 20, 24, 32, 40, 48, 64, 256.
- `out\ico\tray-dark.ico` (white glyph) and `tray-light.ico` (black glyph): 16, 20, 24, 32, 40, 48, and one file per state with the suffixes above.
- `out\tray\`: the same glyphs as PNG at 16, 20, 24 and 32.
- `preview\contact-sheet.png` and `preview\concepts.png`.

After changing a drawing, look at the 600% row of the contact sheet: a soft straight edge there means a shape is off the pixel grid. Then render with `-UpdateApp` and commit the changed files in `src\DirectLLM.App\Assets` with the drawing; the build uses those copies and never runs the renderer. The output is deterministic: rendering unchanged sources rewrites the same bytes.

## Variations considered

1. **Corked** (chosen): stoppered bottle, star inside. Three colour blocks plus the star; the cork makes it read as a bottle at 16 px, and with the star cut out it becomes the one-colour tray glyph unchanged.
2. **Rising**: open bottle, the star floating above the neck. The story is clearer, but the star outside the bottle is the generic AI sparkle again, and the bottle shrinks to a blob under it at 24 px.
3. **Cutout**: one-colour bottle with the star as a hole. Works, and is the tray glyph; as the colour icon the star takes the background colour and goes dark on a dark taskbar.
4. **Planes**: two-tone bottle (glass above, fill below) with a small star. The star has to be small to sit above the fill and is lost at 24 px.
5. **Flask**: round flask. Reads as chemistry more than as a genie's bottle, and a circle with a star in it is close to a badge.
6. **Wisp**: the star stretched up into an open neck. The most distinctive star, but the long ray is thinner than a pixel below 32 px.

## Integration

Where the app uses the rendered files:

- `src\DirectLLM.App\Assets\`: everything from `out\msix\` (67 files) and `out\ico\` (9 files), as content (`Assets\*.png` and `Assets\*.ico` in `DirectLLM.App.csproj`). `Package.appxmanifest` names `Assets\Square44x44Logo.png`, `Assets\Square150x150Logo.png`, `Assets\Wide310x150Logo.png`, `Assets\SplashScreen.png` and `Assets\StoreLogo.png`, and the resource index resolves those to the `scale-` and `targetsize-` files. `tools\pack-msix.ps1` fails if the package lacks any file of the folder.
- `DirectLLM.ico`: embedded in the exe (`<ApplicationIcon>`, which the unpackaged build's notifications use too) and set on the window with `AppWindow.SetIcon` in `MainWindow` for the taskbar and Alt+Tab.
- The title bar (`MainWindow`, 16 px) and the About group of Settings (48 px) show `Square44x44Logo.targetsize-N.png`; the title bar picks the pixel-fitted size for the display scale.
- `tray-dark*.ico` and `tray-light*.ico`: `Platform\TrayIcon.cs` loads one at the small-icon size (`LoadImage` with `GetSystemMetrics(SM_CXSMICON)`, so the 20 and 24 px drawings are used at 125% and 150%). It picks `tray-light` when `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\SystemUsesLightTheme` is 1, else `tray-dark` (the taskbar's theme, not the app's), and reloads on `WM_SETTINGCHANGE` with `ImmersiveColorSet`. `TrayGlyph` (App.Core) maps `TrayIconState`: `Serving` to the plain glyph, `Off` to `-off`, `Working` to `-busy`, `Error` to `-error`.
- `docs\design-app.md` 6.1 and 8.1 describe the tray glyph and the logos.
