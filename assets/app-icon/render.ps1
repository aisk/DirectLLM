# Renders the icon sources in this folder: the MSIX logo set (out\msix), the .ico files (out\ico), the tray
# glyphs as PNG (out\tray) and the preview sheets (preview\). Needs only the .NET SDK; Svg.Skia comes from NuGet.
#   .\render.ps1              render to .\out
#   .\render.ps1 -Out D:\x    render somewhere else
#   .\render.ps1 -UpdateApp   also copy the logos and .ico files into src\DirectLLM.App\Assets (committed there)
param([string]$Out = (Join-Path $PSScriptRoot 'out'), [switch]$UpdateApp)

$ErrorActionPreference = 'Stop'
dotnet run --project (Join-Path $PSScriptRoot 'render') -c Release -- $PSScriptRoot $Out
if ($LASTEXITCODE -ne 0) { throw "The render failed ($LASTEXITCODE)." }
if ($UpdateApp) {
    $assets = Join-Path $PSScriptRoot '..\..\src\DirectLLM.App\Assets'
    Copy-Item (Join-Path $Out 'msix\*.png'), (Join-Path $Out 'ico\*.ico') $assets
    "Copied to $((Resolve-Path $assets).Path)"
}
