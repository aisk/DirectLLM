<#
.SYNOPSIS
  The fixed DirectLLM benchmark rig: one or two arms, warm run discarded, N measured runs alternating A B A B,
  median and spread per metric, a verdict against noise. Writes <Name>.json (every run) and <Name>.md (the table).

.DESCRIPTION
  An arm is a dllm.exe plus debug keys plus extra arguments. Arm A is the baseline. Without -B / -BDebug / -BArgs
  only A runs (a plain baseline). -NullRun runs A against itself: the noise floor of this machine.

  Modes:
    chat  dllm run with a fixed ~480-token prompt, -Tokens greedy tokens, thinking off: prefill and decode tok/s.
    ctx   dllm dev ctxbench over -Text up to -Points: prefill tok/s per segment and decode tok/s at each point.

  Speculation: every arm runs with --speculative <-Speculative> (default off), unless its own -AArgs / -BArgs set
  --speculative. Off keeps the decode rate a measure of the trunk alone: under auto it would also depend on the
  acceptance rate and on the speculation controller's timing decisions. Greedy output is the same either way.

  The script starts only dllm processes and stops the ones it started. It refuses to start while another dllm
  runs. Runs on Windows PowerShell 5.1 and PowerShell 7. PROTOCOL.md defines how to use it.

.EXAMPLE
  # Noise floor, then one key against the default, same binary:
  pwsh bench.ps1 -Model qwen3-8b-q4_k_m -NullRun -Name null-8b
  pwsh bench.ps1 -Model qwen3-8b-q4_k_m -BDebug gpu-layers-per-submit=8 -Name lps8-8b
.EXAMPLE
  # What speculation as shipped (auto) adds over plain decoding, on a model with an MTP layer:
  pwsh bench.ps1 -Model qwen4-35b-a3b-q4_k_m -BArgs "--speculative auto" -BLabel "speculative auto" -Name spec-35b
.EXAMPLE
  # Final confirmation, two binaries built the same way:
  pwsh bench.ps1 -Model qwen3-8b-q4_k_m -A .tune\baseline\src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe `
      -B src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe -Name final-8b
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory)] [string]$Model,
    [ValidateSet('chat', 'ctx')] [string]$Mode = 'chat',
    [string]$A,
    [string]$ADebug = '',
    [string]$AArgs = '',
    [string]$ALabel = 'baseline',
    [string]$B,
    [string]$BDebug = '',
    [string]$BArgs = '',
    [string]$BLabel = 'candidate',
    # Arguments for both arms, e.g. "--device gpu:1" or "--vram-limit 6G".
    [string]$CommonArgs = '',
    # --speculative for every arm whose own arguments do not set it.
    [ValidateSet('off', 'auto', 'on')] [string]$Speculative = 'off',
    [switch]$NullRun,
    [ValidateRange(3, 21)] [int]$Runs = 5,
    [int]$Tokens = 128,
    [string]$Points = '1K,4K,8K',
    [int]$Decode = 32,
    [string]$Text = 'docs/design.md',
    [string]$Out = '.tune/results',
    [string]$Name,
    [int]$TimeoutMinutes = 20,
    # A difference counts only above this (percent) and with separated ranges.
    [double]$MinGainPercent = 3,
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
$inv = [Globalization.CultureInfo]::InvariantCulture
$repo = (& git rev-parse --show-toplevel 2>$null)
if (-not $repo) { throw 'Run this inside a DirectLLM checkout.' }
$repo = (Resolve-Path $repo).Path

# The fixed chat prompt (do not edit: results are compared across machines). One line, no quotes.
$ChatPrompt = 'Read the following passage and then answer the question after it. ' +
    'A heat pump moves heat instead of making it. A refrigerant circulates through four parts: an evaporator, a compressor, a condenser and an expansion valve. ' +
    'In the evaporator the refrigerant is colder than the outside air, so heat flows from the air into it and the liquid boils into a gas at low pressure. ' +
    'The compressor then squeezes this gas, which raises both its pressure and its temperature well above the temperature of the room. ' +
    'In the condenser the hot gas gives its heat to the water or air of the heating system and turns back into a liquid. ' +
    'The expansion valve drops the pressure of the liquid, which cools it below the outside temperature again, and the cycle repeats. ' +
    'The electricity a heat pump uses drives the compressor and the fans; it does not become the heat directly. ' +
    'For each unit of electricity, a typical air source heat pump delivers between two and four units of heat, a ratio called the coefficient of performance. ' +
    'The ratio falls as the outside air gets colder, because the compressor has to lift the heat across a larger temperature difference. ' +
    'Ground source heat pumps draw from soil a few metres down, whose temperature changes little over the year, so their ratio stays higher in winter, but they need boreholes or long trenches and cost more to install. ' +
    'Running the cycle in reverse turns the same machine into an air conditioner: the indoor coil becomes the evaporator and the outdoor coil the condenser. ' +
    'Frost is a practical problem in damp weather near freezing: ice forms on the outdoor coil and blocks the air flow, so the unit reverses for a few minutes from time to time to melt it, which costs some heat. ' +
    'Heat pumps work best with low flow temperatures, which is why they are paired with underfloor heating or large radiators, and why a well insulated house matters more with them than with a boiler. ' +
    'Sizing matters as well: a unit that is too large switches on and off often, which wears the compressor and lowers the efficiency, while a unit that is too small needs a backup heater on the coldest days. ' +
    'Question: explain in detail, step by step and in your own words, how a heat pump can deliver more heat than the electricity it uses, why its efficiency drops in cold weather, and what a homeowner should check before installing one.'

function Resolve-Exe([string]$Path) {
    if (-not $Path) { $Path = Join-Path $repo 'src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe' }
    if (-not (Test-Path $Path)) { throw "dllm.exe not found at $Path (build first: dotnet build -c Release)" }
    (Resolve-Path $Path).Path
}

function Quote([string]$Arg) {
    if ($Arg -match '[\s"]') { '"' + ($Arg -replace '"', '\"') + '"' } else { $Arg }
}

function Num([string]$Text) { [double]::Parse(($Text -replace ',', '.'), $inv) }

$started = New-Object System.Collections.Generic.List[System.Diagnostics.Process]

# Runs dllm, returns exit code, stdout, stderr and seconds. Kills it at the timeout.
function Invoke-Dllm([string]$Exe, [string]$Arguments, [string]$DebugKeys, [int]$TimeoutSeconds) {
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $Exe
    $psi.Arguments = $Arguments
    $psi.WorkingDirectory = $repo
    $psi.UseShellExecute = $false
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.StandardOutputEncoding = [Text.Encoding]::UTF8
    $psi.StandardErrorEncoding = [Text.Encoding]::UTF8
    $psi.CreateNoWindow = $true
    $psi.EnvironmentVariables['DLLM_DEBUG'] = $DebugKeys
    $psi.EnvironmentVariables['NO_COLOR'] = '1'
    $p = New-Object System.Diagnostics.Process
    $p.StartInfo = $psi
    $sw = [Diagnostics.Stopwatch]::StartNew()
    [void]$p.Start()
    $started.Add($p)
    $outTask = $p.StandardOutput.ReadToEndAsync()
    $errTask = $p.StandardError.ReadToEndAsync()
    $timedOut = -not $p.WaitForExit($TimeoutSeconds * 1000)
    if ($timedOut) {
        try { $p.Kill() } catch { }
        $p.WaitForExit()
    }
    $p.WaitForExit()
    $code = if ($timedOut) { -1 } else { $p.ExitCode }
    [pscustomobject]@{ ExitCode = $code; TimedOut = $timedOut; StdOut = $outTask.Result; StdErr = $errTask.Result; Seconds = $sw.Elapsed.TotalSeconds }
}

# What everything else on the machine holds right now (no dllm of ours is running at this point).
function Get-Idle([string]$Exe) {
    $r = Invoke-Dllm $Exe 'dev memory' '' 60
    $o = [ordered]@{ OtherVramGiB = $null; VramGiB = $null; FreeRamGiB = $null }
    if ($r.StdOut -match 'adapter ([\d.,]+)/([\d.,]+) GiB used by all processes') {
        $o.OtherVramGiB = Num $Matches[1]; $o.VramGiB = Num $Matches[2]
    }
    if ($r.StdOut -match 'RAM ([\d.,]+)/([\d.,]+) GiB free') { $o.FreeRamGiB = Num $Matches[1] }
    [pscustomobject]$o
}

# The metrics of one run, from dllm's JSON: `run --json` writes the reply's statistics as one JSON line on stderr
# (stdout keeps the answer, which is hashed), `dev ctxbench --json` writes its points to stdout. Empty when unreadable.
function Get-Metrics([string]$ModeName, $Result) {
    $m = [ordered]@{}
    try {
        if ($ModeName -eq 'chat') {
            $line = @($Result.StdErr -split "`r?`n" | Where-Object { $_ -like '{*}' }) | Select-Object -Last 1
            if ($line) {
                $s = $line | ConvertFrom-Json
                $m['prefill tok/s'] = [double]$s.prefillTokensPerSecond
                $m['decode tok/s'] = [double]$s.decodeTokensPerSecond
                $m['_prompt'] = [int]$s.promptTokens
                $m['_decoded'] = [int]$s.generatedTokens
                if ($s.speculative) {
                    $m['_drafted'] = [int]$s.speculative.drafted
                    $m['_accepted'] = [int]$s.speculative.accepted
                }
            }
        } else {
            $doc = $Result.StdOut | ConvertFrom-Json
            foreach ($p in @($doc.points)) {
                $m["prefill tok/s to $($p.point)"] = [double]$p.prefillTokensPerSecond
                $m["decode tok/s at $($p.point)"] = [double]$p.decodeTokensPerSecond
            }
        }
    } catch {
        $m.Clear()
    }
    $m
}

function Median([double[]]$Values) {
    $s = @($Values | Sort-Object)
    if ($s.Count % 2) { $s[($s.Count - 1) / 2] } else { ($s[$s.Count / 2 - 1] + $s[$s.Count / 2]) / 2 }
}

function Fmt([double]$Value) {
    if ($Value -ge 100) { $Value.ToString('F0', $inv) } else { $Value.ToString('F1', $inv) }
}

# --- Arms ---------------------------------------------------------------------
$exeA = Resolve-Exe $A
$twoArms = $NullRun -or $B -or $BDebug -or $BArgs
$arms = @([pscustomobject]@{ Label = $ALabel; Exe = $exeA; DebugKeys = $ADebug; Args = $AArgs })
if ($NullRun) {
    $arms += [pscustomobject]@{ Label = "$ALabel (again)"; Exe = $exeA; DebugKeys = $ADebug; Args = $AArgs }
} elseif ($twoArms) {
    $exeB = if ($B) { Resolve-Exe $B } else { $exeA }
    $arms += [pscustomobject]@{ Label = $BLabel; Exe = $exeB; DebugKeys = $BDebug; Args = $BArgs }
}
if (-not $Name) { $Name = "$Mode-" + (Get-Date -Format 'yyyyMMdd-HHmmss') }

if ($Mode -eq 'chat') {
    $modeArgs = "run -m $(Quote $Model) -p $(Quote $ChatPrompt) -n $Tokens --temperature 0 --reasoning-effort off --json"
} else {
    $modeArgs = "dev ctxbench -m $(Quote $Model) --text $(Quote $Text) --points $Points --decode $Decode --json"
}
if ($CommonArgs -match '(^|\s)--speculative(?!-)') { throw 'Set speculation with -Speculative or per arm (-AArgs / -BArgs), not in -CommonArgs.' }
foreach ($arm in $arms) {
    $spec = if ($arm.Args -match '(^|\s)--speculative(?!-)') { '' } else { "--speculative $Speculative" }
    # `run` preloads the experts an earlier run left in the expert cache's list: every run would then depend on the
    # one before it. Off, where the arm's dllm has the switch (ctxbench, a measurement command, is off by default).
    $hot = ''
    if ($Mode -eq 'chat' -and "$CommonArgs $($arm.Args)" -notmatch '--hot-experts' -and
        ((& $arm.Exe run --help 2>&1 | Out-String) -match '--hot-experts')) {
        $hot = '--hot-experts off'
    }
    $arm | Add-Member Arguments ((@($modeArgs, $CommonArgs, $spec, $hot, $arm.Args) | Where-Object { $_ }) -join ' ')
}

# --- Preconditions --------------------------------------------------------------
$others = @(Get-Process dllm -ErrorAction SilentlyContinue)
if ($others.Count -gt 0 -and -not $Force) {
    throw "Another dllm is running (pid $($others.Id -join ', ')): its load would be in every number. Stop it, or pass -Force."
}
if ($env:DLLM_DEBUG) { Write-Warning "DLLM_DEBUG=$($env:DLLM_DEBUG) is set in this shell; each arm replaces it with its own keys." }
$idle0 = Get-Idle $exeA
if ($null -ne $idle0.OtherVramGiB -and $idle0.OtherVramGiB -gt [math]::Max(2.0, 0.15 * $idle0.VramGiB)) {
    Write-Warning ("Other processes hold {0:F1} of {1:F1} GiB VRAM. Close browsers, games and launchers, or record it as a condition." -f $idle0.OtherVramGiB, $idle0.VramGiB)
}

# --- Runs: warm each arm once (discarded), then A B A B ... -------------------------
$timeout = $TimeoutMinutes * 60
$log = New-Object System.Collections.Generic.List[object]
$failed = $false
$sha = [Security.Cryptography.SHA256]::Create()
try {
    for ($i = 0; $i -le $Runs -and -not $failed; $i++) {
        for ($ai = 0; $ai -lt $arms.Count; $ai++) {
            $arm = $arms[$ai]
            $idle = Get-Idle $exeA
            $phase = if ($i -eq 0) { 'warm' } else { "run $i/$Runs" }
            Write-Host ("[{0}] {1,-10} {2} ..." -f (Get-Date -Format 'HH:mm:ss'), $phase, $arm.Label) -NoNewline
            $r = Invoke-Dllm $arm.Exe $arm.Arguments $arm.DebugKeys $timeout
            $metrics = Get-Metrics $Mode $r
            $ok = $r.ExitCode -eq 0 -and $metrics.Count -gt 0
            $hash = [BitConverter]::ToString($sha.ComputeHash([Text.Encoding]::UTF8.GetBytes($r.StdOut.Trim()))).Replace('-', '').Substring(0, 16).ToLowerInvariant()
            $shown = ($metrics.Keys | Where-Object { $_ -notlike '_*' } | ForEach-Object { "$_ $(Fmt $metrics[$_])" }) -join ', '
            Write-Host (" {0:F0}s  {1}" -f $r.Seconds, $(if ($ok) { $shown } else { "FAILED (exit $($r.ExitCode))" }))
            $log.Add([pscustomobject]@{
                Arm = $ai; Warm = ($i -eq 0); Index = $i; Ok = $ok; ExitCode = $r.ExitCode; Seconds = [math]::Round($r.Seconds, 1)
                Metrics = $metrics; OutputHash = $hash
                OtherVramGiB = $idle.OtherVramGiB; FreeRamGiB = $idle.FreeRamGiB
            })
            if (-not $ok) {
                $failed = $true
                $tail = (($r.StdErr -split "`r?`n") | Where-Object { $_ } | Select-Object -Last 15) -join "`n"
                Write-Warning "$($arm.Label) failed$(if ($r.TimedOut) { ' (timeout)' }):`n$tail"
                break
            }
        }
    }
} finally {
    foreach ($p in $started) {
        try { if (-not $p.HasExited) { $p.Kill() } } catch { }
        $p.Dispose()
    }
}

function Write-Utf8([string]$Path, [string[]]$Lines) {
    [IO.File]::WriteAllLines($ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Path), $Lines, (New-Object Text.UTF8Encoding $false))
}
New-Item -ItemType Directory -Force $Out | Out-Null
$jsonPath = Join-Path $Out "$Name.json"
$mdPath = Join-Path $Out "$Name.md"
$commit = (& git -C $repo rev-parse --short=12 HEAD).Trim()
if (@($log | Where-Object { -not $_.Warm -and $_.Ok }).Count -eq 0) {
    Write-Utf8 $jsonPath @(([ordered]@{ Name = $Name; Mode = $Mode; Model = $Model; Commit = $commit; Complete = $false; AllRuns = $log } | ConvertTo-Json -Depth 8))
    Write-Output "wrote $jsonPath"
    Write-Error 'No measured run succeeded: there is no result.'
    exit 1
}

# --- Statistics -------------------------------------------------------------------
$measured = @($log | Where-Object { -not $_.Warm -and $_.Ok })
$names = @()
foreach ($r in $measured) { foreach ($k in $r.Metrics.Keys) { if ($k -notlike '_*' -and $names -notcontains $k) { $names += $k } } }
$stats = @()
foreach ($n in $names) {
    $row = [ordered]@{ Metric = $n; Arms = @() }
    for ($ai = 0; $ai -lt $arms.Count; $ai++) {
        $v = [double[]]@($measured | Where-Object { $_.Arm -eq $ai -and $_.Metrics.Contains($n) } | ForEach-Object { $_.Metrics[$n] })
        if ($v.Count -eq 0) { $row.Arms += $null; continue }
        $min = ($v | Measure-Object -Minimum).Minimum; $max = ($v | Measure-Object -Maximum).Maximum
        $row.Arms += [pscustomobject]@{ Median = (Median $v); Min = $min; Max = $max; Spread = ($max - $min) / 2; N = $v.Count; Values = $v }
    }
    if ($arms.Count -eq 2 -and $row.Arms[0] -and $row.Arms[1]) {
        $x = $row.Arms[0]; $y = $row.Arms[1]
        $gain = ($y.Median / $x.Median - 1) * 100
        $row.GainPercent = [math]::Round($gain, 1)
        $row.Verdict = if ($y.Min -gt $x.Max -and $gain -ge $MinGainPercent) { 'faster' }
                       elseif ($y.Max -lt $x.Min -and $gain -le -$MinGainPercent) { 'slower' }
                       else { 'noise' }
    }
    $stats += [pscustomobject]$row
}

$hashes = @()
for ($ai = 0; $ai -lt $arms.Count; $ai++) { $hashes += , @($measured | Where-Object { $_.Arm -eq $ai } | ForEach-Object { $_.OutputHash } | Sort-Object -Unique) }
$sameOutput = $null
if ($Mode -eq 'chat' -and $arms.Count -eq 2 -and $measured.Count -gt 0) {
    $sameOutput = (@($hashes[0] + $hashes[1] | Sort-Object -Unique).Count -eq 1)
}
$vram = @($log | Where-Object { $null -ne $_.OtherVramGiB } | ForEach-Object { $_.OtherVramGiB })
$vramRange = if ($vram.Count) { '{0}-{1} GiB' -f (Fmt ($vram | Measure-Object -Minimum).Minimum), (Fmt ($vram | Measure-Object -Maximum).Maximum) } else { 'unknown' }
$short = @($measured | Where-Object { $Mode -eq 'chat' -and $_.Metrics['_decoded'] -lt $Tokens })

# --- Report -------------------------------------------------------------------------
function Rel([string]$Path) {
    if ($Path.StartsWith($repo, [StringComparison]::OrdinalIgnoreCase)) { $Path.Substring($repo.Length).TrimStart('\') } else { Split-Path $Path -Leaf }
}
$pm = [char]0xB1   # plus-minus; the script stays ASCII for Windows PowerShell 5.1
$md = @()
$what = if ($Mode -eq 'chat') {
    $pt = ($measured | Select-Object -First 1).Metrics['_prompt']
    "chat: $pt-token prompt, $Tokens greedy tokens"
} else { "ctx: ``$Text`` to $Points, $Decode greedy tokens per point" }
$md += "**$Model**, $what"
$md += ''
if ($arms.Count -eq 2) {
    $md += "| Metric | $($arms[0].Label) | $($arms[1].Label) | Change | Verdict |"
    $md += '|---|---|---|---|---|'
    foreach ($s in $stats) {
        $x = $s.Arms[0]; $y = $s.Arms[1]
        $sign = if ($s.GainPercent -ge 0) { '+' } else { '' }
        $md += "| $($s.Metric) | $(Fmt $x.Median) $pm $(Fmt $x.Spread) | $(Fmt $y.Median) $pm $(Fmt $y.Spread) | $sign$($s.GainPercent.ToString('F1', $inv))% | $($s.Verdict) |"
    }
} else {
    $md += "| Metric | $($arms[0].Label) |"
    $md += '|---|---|'
    foreach ($s in $stats) { $x = $s.Arms[0]; $md += "| $($s.Metric) | $(Fmt $x.Median) $pm $(Fmt $x.Spread) |" }
}
$md += ''
$note = "Median $pm half the min-max range of $Runs runs, alternating after one discarded warm run per arm; other processes held $vramRange of VRAM."
if ($null -ne $sameOutput) { $note += " Greedy outputs identical across arms: $(if ($sameOutput) { 'yes' } else { 'NO' })." }
if ($short.Count) { $note += " $($short.Count) run(s) ended before $Tokens tokens." }
for ($ai = 0; $ai -lt $arms.Count; $ai++) {
    $specRuns = @($measured | Where-Object { $_.Arm -eq $ai -and $_.Metrics.Contains('_drafted') })
    if ($specRuns.Count) {
        $drafted = ($specRuns | ForEach-Object { $_.Metrics['_drafted'] } | Measure-Object -Sum).Sum
        $accepted = ($specRuns | ForEach-Object { $_.Metrics['_accepted'] } | Measure-Object -Sum).Sum
        $note += " $($arms[$ai].Label) speculated: $accepted of $drafted drafts accepted."
    }
}
$md += $note
$md += ''
$md += '```'
foreach ($arm in $arms) {
    $dbg = if ($arm.DebugKeys) { "DLLM_DEBUG=$($arm.DebugKeys) " } else { '' }
    $shownArgs = if ($Mode -eq 'chat') { $arm.Arguments.Replace((Quote $ChatPrompt), '<bench.ps1 chat prompt>') } else { $arm.Arguments }
    $md += "# $($arm.Label)"
    $md += "$dbg$(Rel $arm.Exe) $shownArgs"
}
$md += '```'

$json = [ordered]@{
    Name = $Name; Mode = $Mode; Model = $Model; Commit = $commit; Runs = $Runs; Tokens = $Tokens; Points = $Points
    MinGainPercent = $MinGainPercent; Complete = (-not $failed)
    MeasuredUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    Arms = @($arms | ForEach-Object { [ordered]@{ Label = $_.Label; Exe = (Rel $_.Exe); DebugKeys = $_.DebugKeys; Arguments = $_.Arguments } })
    Stats = $stats; SameOutput = $sameOutput; OtherVramGiB = $vram; AllRuns = $log
} | ConvertTo-Json -Depth 8
Write-Utf8 $jsonPath @($json)
Write-Utf8 $mdPath $md

Write-Output ''
$md | ForEach-Object { Write-Output $_ }
Write-Output ''
Write-Output "wrote $jsonPath and $mdPath"
if ($failed) { Write-Error 'A run failed: the result is incomplete and does not count.'; exit 1 }
