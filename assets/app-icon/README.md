# DirectLLM icon

The app icon and the monochrome tray glyph, as SVG sources with a script that renders every file the app needs. Nothing here is wired into the app yet; "Integration" below lists what to change.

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
| Busy green | `#6FAE7C` | optional coloured tray dot |
| Error red | `#D0675F` | optional coloured tray dot |

The body, neck and cork are low-saturation mid-tones, so the icon needs no outline on a light or a dark background. The colours are CSS classes at the top of each SVG; the two dot colours and the glyph white are constants at the top of `render/Program.cs`.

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
| `out/` | Render output (not committed) |

## Tray states

The tray glyph is the bottle in one colour. Its states are drawn in the SVGs and stay strictly monochrome:

| State | Drawing | File suffix |
|---|---|---|
| Serving | solid bottle, the star cut out of it | none |
| Stopped, or no model | empty bottle (outline) | `-off` |
| Loading or generating | empty bottle with a small solid star | `-busy` |
| Error | empty bottle with an exclamation mark | `-error` |

A coloured alternative for the last two is rendered as well: the serving glyph with a green or red dot in the lower right corner (`-busy-dot`, `-error-dot`). The dots are drawn by the script. Use one set and drop the other.

## Rendering

```powershell
.\assets\app-icon\render.ps1            # to assets\app-icon\out
.\assets\app-icon\render.ps1 -Out D:\x  # somewhere else
```

It needs only the .NET SDK. It writes:

- `out\msix\`: `Square44x44Logo`, `Square150x150Logo`, `Wide310x150Logo`, `StoreLogo` and `SplashScreen` at scale 100, 125, 150, 200 and 400, and `Square44x44Logo.targetsize-N` with its `_altform-unplated` and `_altform-lightunplated` copies for N = 16, 20, 24, 30, 32, 36, 40, 48, 60, 64, 72, 80, 96, 256.
- `out\ico\DirectLLM.ico`: 16, 20, 24, 32, 40, 48, 64, 256.
- `out\ico\tray-dark.ico` (white glyph) and `tray-light.ico` (black glyph): 16, 20, 24, 32, 40, 48, and one file per state with the suffixes above.
- `out\tray\`: the same glyphs as PNG at 16, 20, 24 and 32.
- `preview\contact-sheet.png` and `preview\concepts.png`.

After changing a drawing, look at the 600% row of the contact sheet: a soft straight edge there means a shape is off the pixel grid.

## Variations considered

1. **Corked** (chosen): stoppered bottle, star inside. Three colour blocks plus the star; the cork makes it read as a bottle at 16 px, and with the star cut out it becomes the one-colour tray glyph unchanged.
2. **Rising**: open bottle, the star floating above the neck. The story is clearer, but the star outside the bottle is the generic AI sparkle again, and the bottle shrinks to a blob under it at 24 px.
3. **Cutout**: one-colour bottle with the star as a hole. Works, and is the tray glyph; as the colour icon the star takes the background colour and goes dark on a dark taskbar.
4. **Planes**: two-tone bottle (glass above, fill below) with a small star. The star has to be small to sit above the fill and is lost at 24 px.
5. **Flask**: round flask. Reads as chemistry more than as a genie's bottle, and a circle with a star in it is close to a badge.
6. **Wisp**: the star stretched up into an open neck. The most distinctive star, but the long ray is thinner than a pixel below 32 px.

## Integration

Not done in this change. The files to touch:

- `src\DirectLLM.App\Assets\`: delete the five placeholder PNGs and copy in everything from `out\msix\` (67 files). `Package.appxmanifest` needs no change: it names `Assets\Square44x44Logo.png`, `Assets\Square150x150Logo.png`, `Assets\Wide310x150Logo.png`, `Assets\SplashScreen.png` and `Assets\StoreLogo.png`, and the resource index resolves those to the `scale-` and `targetsize-` files. The csproj's `<Content Include="Assets\*.png" />` already picks them up.
- `src\DirectLLM.App\Assets\DirectLLM.ico` (from `out\ico\`): add `<ApplicationIcon>Assets\DirectLLM.ico</ApplicationIcon>` to `DirectLLM.App.csproj` for the exe, ship the file as content, and call `AppWindow.SetIcon` with it in `MainWindow` so the unpackaged build shows it in the title bar and the taskbar.
- `src\DirectLLM.App\Assets\tray-dark*.ico` and `tray-light*.ico` (from `out\ico\`), as content.
- `src\DirectLLM.App\Platform\TrayIcon.cs`: replace `Draw(Color)` with loading one of those files at the small-icon size (`LoadImage` with `GetSystemMetrics(SM_CXSMICON)`, so the 20 and 24 px drawings are used at 125% and 150%). Pick `tray-light` when `HKCU\Software\Microsoft\Windows\CurrentVersion\Themes\Personalize\SystemUsesLightTheme` is 1, else `tray-dark` (this is the taskbar's theme, not the app's), and reload when it changes (`WM_SETTINGCHANGE` with `ImmersiveColorSet`). Map `TrayIconState`: `NoModel` to `-off`, `Working` to `-busy`, `Error` to `-error` (or the `-dot` files), the rest to the plain glyph.
- `docs\design-app.md` section 6.1 describes the tray icon as a drawn "D" in four colours; update it with the change.
- `tools\pack-msix.ps1`: check that the package lists the new asset files.
