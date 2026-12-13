# Renders the icon sources in this folder: the MSIX logo set (out\msix), the .ico files (out\ico), the tray
# glyphs as PNG (out\tray) and the preview sheets (preview\). Needs only the .NET SDK; Svg.Skia comes from NuGet.
#   .\render.ps1              render to .\out
#   .\render.ps1 -Out D:\x    render somewhere else
param([string]$Out = (Join-Path $PSScriptRoot 'out'))

$ErrorActionPreference = 'Stop'
dotnet run --project (Join-Path $PSScriptRoot 'render') -c Release -- $PSScriptRoot $Out
if ($LASTEXITCODE -ne 0) { throw "The render failed ($LASTEXITCODE)." }
