<#
.SYNOPSIS
  Calibrates this PC and collects its hardware and software environment for a DirectLLM tuning PR or hardware report.

.DESCRIPTION
  Runs `dllm calibrate --full --json` (build first: dotnet build -c Release), which measures the planner's cost model
  and checks and times every kernel-path selector without the per-load budget, and writes its result to
  calibrate.json, and `dllm dev kernels` (every candidate's known-answer check) into kernels.txt. Then runs
  `dllm dev env`, which reads that calibration back, and writes env.json (exact values, with the device capabilities
  and each selector's choice and source) and env.md (the compact table of the PR template) into -Out. The calibration
  takes the GPU for about 10 seconds on an RX 6800 (longer on a slower GPU, plus the SSD read with -Model) and
  replaces this machine's cached calibration; -NoCalibrate only collects. No output records a host name, user name,
  serial number or path: only the drive letter of -ModelDir and of the SSD measured (the volume GUID is removed from
  calibrate.json). Runs on Windows PowerShell 5.1 and PowerShell 7.

.EXAMPLE
  pwsh .agents/skills/tune-for-my-hardware/scripts/collect-env.ps1 -ModelDir $env:USERPROFILE\DirectLLM\models -Model $env:USERPROFILE\DirectLLM\models\Qwen3-8B-Q4_K_M.gguf
#>
[CmdletBinding()]
param(
    # Folder that holds the models; its drive is the disk reported.
    [string]$ModelDir = (Join-Path $env:USERPROFILE 'DirectLLM\models'),
    # A model file: the calibration also measures unbuffered reads of the SSD that holds it (read-only).
    [string]$Model,
    # Output folder (git-ignored by default).
    [string]$Out = '.tune',
    # The dllm.exe to ask (default: this checkout's Release build).
    [string]$Dllm,
    # Skip `dllm calibrate --full` and `dllm dev kernels`: collect what the cache holds (no calibrate.json or
    # kernels.txt).
    [switch]$NoCalibrate
)

$ErrorActionPreference = 'Stop'
$repo = (& git rev-parse --show-toplevel 2>$null)
if (-not $repo) { throw 'Run this inside a DirectLLM checkout.' }
$repo = (Resolve-Path $repo).Path
if (-not $Dllm) { $Dllm = Join-Path $repo 'src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe' }
if (-not (Test-Path $Dllm)) { throw "dllm.exe not found at $Dllm (build first: dotnet build -c Release)" }

New-Item -ItemType Directory -Force $Out | Out-Null
$utf8 = New-Object Text.UTF8Encoding $false
$full = { param($p) $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) }

# Native stderr (progress, warnings) goes to the console as it is; redirecting it under 'Stop' would make
# Windows PowerShell 5.1 throw on the first line.
$ErrorActionPreference = 'Continue'
if (-not $NoCalibrate) {
    # Progress goes to stderr, the JSON (cost model, every selector's candidates, seconds) to stdout.
    $calArgs = @('calibrate', '--full', '--json')
    if ($Model) { $calArgs += @('-m', $Model) }
    $cal = & $Dllm @calArgs
    if ($LASTEXITCODE -ne 0) { throw "dllm calibrate --full failed (exit $LASTEXITCODE)" }
    # The SSD's volume GUID identifies this machine's disk: keep only its drive root (SsdVolumeName).
    $calText = ($cal -join "`n") -replace '("SsdVolume"\s*:\s*)"(?:[^"\\]|\\.)*"', '$1""'
    $calPath = Join-Path $Out 'calibrate.json'
    [IO.File]::WriteAllText((& $full $calPath), ($calText + "`n"), $utf8)

    # Every candidate's known-answer check on its own: pass, FAIL or gated (exit 2 when one fails: a finding, not
    # an error of this script; exit 1 without a GPU).
    $checks = @(& $Dllm dev kernels)
    if ($LASTEXITCODE -eq 1) { $checks = @('no GPU to check') }
    elseif ($LASTEXITCODE -notin 0, 2) { throw "dllm dev kernels failed (exit $LASTEXITCODE)" }
    [IO.File]::WriteAllLines((& $full (Join-Path $Out 'kernels.txt')), [string[]]$checks, $utf8)
    if ($LASTEXITCODE -eq 2) { Write-Warning 'dllm dev kernels: a candidate failed its check (kernels.txt); report it.' }
}

# Warnings (no AVX2, on battery, no calibration) go to the console once, from the first call.
$json = & $Dllm dev env --json --models-dir $ModelDir
if ($LASTEXITCODE -ne 0) { throw "dllm dev env failed (exit $LASTEXITCODE)" }
$md = @(& $Dllm dev env --models-dir $ModelDir 2>$null)
$ErrorActionPreference = 'Stop'
$slug = (($md | Where-Object { $_ -like 'slug: *' }) -replace '^slug: ', '')
$table = @($md | Where-Object { $_ -like '|*' })

$jsonPath = Join-Path $Out 'env.json'
$mdPath = Join-Path $Out 'env.md'
[IO.File]::WriteAllText((& $full $jsonPath), (($json -join "`n") + "`n"), $utf8)
[IO.File]::WriteAllLines((& $full $mdPath), [string[]]$table, $utf8)

$table | ForEach-Object { Write-Output $_ }
Write-Output ''
Write-Output "slug: $slug"
if (-not $NoCalibrate) { Write-Output "wrote $(Join-Path $Out 'calibrate.json'), $(Join-Path $Out 'kernels.txt'), $jsonPath and $mdPath" }
else { Write-Output "wrote $jsonPath and $mdPath" }
