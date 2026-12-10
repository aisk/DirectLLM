<#
.SYNOPSIS
  Collects the hardware and software environment of this PC for a DirectLLM tuning PR or hardware report.

.DESCRIPTION
  Runs `dllm dev env` (build first: dotnet build -c Release) and writes env.json (exact values) and env.md (the
  compact table of the PR template) into -Out. Read-only. dllm dev env records no host name, user name, serial number
  or path: only the drive letter of -ModelDir. Runs on Windows PowerShell 5.1 and PowerShell 7.

.EXAMPLE
  pwsh .claude/skills/tune-for-my-hardware/scripts/collect-env.ps1 -ModelDir $env:USERPROFILE\DirectLLM\models
#>
[CmdletBinding()]
param(
    # Folder that holds the models; its drive is the disk reported.
    [string]$ModelDir = (Join-Path $env:USERPROFILE 'DirectLLM\models'),
    # Output folder (git-ignored by default).
    [string]$Out = '.claude/tune',
    # The dllm.exe to ask (default: this checkout's Release build).
    [string]$Dllm
)

$ErrorActionPreference = 'Stop'
$repo = (& git rev-parse --show-toplevel 2>$null)
if (-not $repo) { throw 'Run this inside a DirectLLM checkout.' }
$repo = (Resolve-Path $repo).Path
if (-not $Dllm) { $Dllm = Join-Path $repo 'src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe' }
if (-not (Test-Path $Dllm)) { throw "dllm.exe not found at $Dllm (build first: dotnet build -c Release)" }

# Warnings (no AVX2, on battery, no calibration) go to the console once, from the first call.
$json = & $Dllm dev env --json --model-dir $ModelDir
if ($LASTEXITCODE -ne 0) { throw "dllm dev env failed (exit $LASTEXITCODE)" }
$md = @(& $Dllm dev env --model-dir $ModelDir 2>$null)
$slug = (($md | Where-Object { $_ -like 'slug: *' }) -replace '^slug: ', '')
$table = @($md | Where-Object { $_ -like '|*' })

New-Item -ItemType Directory -Force $Out | Out-Null
$jsonPath = Join-Path $Out 'env.json'
$mdPath = Join-Path $Out 'env.md'
$utf8 = New-Object Text.UTF8Encoding $false
$full = { param($p) $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) }
[IO.File]::WriteAllText((& $full $jsonPath), (($json -join "`n") + "`n"), $utf8)
[IO.File]::WriteAllLines((& $full $mdPath), [string[]]$table, $utf8)

$table | ForEach-Object { Write-Output $_ }
Write-Output ''
Write-Output "slug: $slug"
Write-Output "wrote $jsonPath and $mdPath"
