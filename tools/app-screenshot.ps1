<#
.SYNOPSIS
Starts DirectLLM.App, waits for its main window, captures it with the Windows Graphics Capture API (tools/AppShot)
and closes the app.

.DESCRIPTION
Builds tools/AppShot when it is missing. The app gets a throwaway app-data folder unless -DataDir is given, so a
capture never touches the user's conversations or settings. AppShot turns the display on before capturing: with the
display off, WinUI content is not composed and the window captures as a white rectangle.

.EXAMPLE
& tools\app-screenshot.ps1 -Out docs\images\app-landing.png
& tools\app-screenshot.ps1 -Out docs\images\app-server.png -Wait 30 -AppArgs '--use','D:\downloads\Qwen4-35B-A3B-Q4_K_M.gguf','--page','server','--demo-requests','--demo-agents','--size','1180x800'
& tools\app-screenshot.ps1 -Out chat.png -Wait 30 -AppArgs '--use','D:\downloads\Qwen3-0.6B-Q8_0.gguf','--send','Hello'
#>
param(
    [Parameter(Mandatory)] [string] $Out,
    [string[]] $AppArgs = @(),
    # Seconds to wait after the window appears before the capture.
    [double] $Wait = 3,
    [string] $Exe = (Join-Path $PSScriptRoot '..\src\DirectLLM.App\bin\Release\net10.0-windows10.0.19041.0\win-x64\DirectLLM.App.exe'),
    [string] $DataDir = (Join-Path ([IO.Path]::GetTempPath()) "dllm-app-shot-$PID")
)
$ErrorActionPreference = 'Stop'

$shot = Join-Path $PSScriptRoot 'AppShot\bin\Release\net10.0-windows10.0.22621.0\AppShot.exe'
if (-not (Test-Path $shot)) {
    dotnet build (Join-Path $PSScriptRoot 'AppShot') -c Release | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Building tools/AppShot failed' }
}
if (-not (Test-Path $Exe)) { throw "Not built: $Exe (dotnet build -c Release)" }
# A demo starts the server on the settings' port, the default 3556 in a fresh data folder: the pictures in docs show
# it, so a busy port (another DirectLLM, dllm serve) is an error rather than a picture of "Port 3556 is in use".
if (($AppArgs -contains '--demo-requests' -or $AppArgs -contains '--demo-agents') -and
    (Get-NetTCPConnection -State Listen -LocalPort 3556 -ErrorAction SilentlyContinue)) {
    throw 'Port 3556 is in use; a demo screenshot needs it free (stop the server that holds it)'
}
New-Item -ItemType Directory -Force $DataDir | Out-Null
$allArgs = @('--data-dir', $DataDir) + $AppArgs
$p = Start-Process -FilePath $Exe -ArgumentList ($allArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -PassThru
try {
    $deadline = (Get-Date).AddSeconds(30)
    while ($p.MainWindowHandle -eq 0) {
        if ($p.HasExited) { throw "The app exited with $($p.ExitCode) before showing a window" }
        if ((Get-Date) -gt $deadline) { throw 'No main window after 30 s' }
        Start-Sleep -Milliseconds 200
        $p.Refresh()
    }
    Start-Sleep -Seconds $Wait
    & $shot --hwnd $p.MainWindowHandle --out $Out
    if ($LASTEXITCODE -ne 0) { throw "AppShot failed ($LASTEXITCODE)" }
}
finally {
    if (-not $p.HasExited) {
        $p.CloseMainWindow() | Out-Null
        if (-not $p.WaitForExit(10000)) { $p.Kill() }
    }
}
