<#
.SYNOPSIS
  Collects the hardware and software environment of this PC for a DirectLLM tuning PR or hardware report.

.DESCRIPTION
  Writes env.json (exact values) and env.md (the compact table of the PR template) into -Out.
  Read-only. It records no host name, user name, serial number or path: only the drive letter of -ModelDir.
  Runs on Windows PowerShell 5.1 and PowerShell 7.

.EXAMPLE
  pwsh .claude/skills/tune-for-my-hardware/scripts/collect-env.ps1 -ModelDir $env:USERPROFILE\DirectLLM\models
#>
[CmdletBinding()]
param(
    # Folder that holds the models; its drive is the disk reported.
    [string]$ModelDir = (Join-Path $env:USERPROFILE 'DirectLLM\models'),
    # Output folder (git-ignored by default).
    [string]$Out = '.claude/tune'
)

$ErrorActionPreference = 'Stop'
$repo = (& git rev-parse --show-toplevel 2>$null)
if (-not $repo) { throw 'Run this inside a DirectLLM checkout.' }
$repo = (Resolve-Path $repo).Path

function Try-Get([scriptblock]$Block, $Default = $null) {
    try { & $Block } catch { $Default }
}

function GiB($Bytes) { if ($null -eq $Bytes) { $null } else { [math]::Round([double]$Bytes / 1GB, 1) } }

# --- Windows ---------------------------------------------------------------
$os = Get-CimInstance Win32_OperatingSystem
$cv = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
# Locale-independent name: the caption is translated, and ProductName still says "Windows 10" on Windows 11.
$build = [int]$cv.CurrentBuildNumber
$windows = [ordered]@{
    Name    = "Windows $(if ($build -ge 22000) { 11 } else { 10 }) $($cv.EditionID)"
    Version = $cv.DisplayVersion
    Build   = "$build.$($cv.UBR)"
}

# --- CPU -------------------------------------------------------------------
if (-not ('DllmEnv.Native' -as [type])) {
    Add-Type -Namespace DllmEnv -Name Native -MemberDefinition @'
[DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);
'@
}
$fma = $null
if ('System.Runtime.Intrinsics.X86.Fma' -as [type]) { $fma = [System.Runtime.Intrinsics.X86.Fma]::IsSupported }
$procs = @(Get-CimInstance Win32_Processor)
$cpu = [ordered]@{
    Name    = ($procs[0].Name -replace '\s+', ' ').Trim()
    Sockets = $procs.Count
    Cores   = ($procs | Measure-Object NumberOfCores -Sum).Sum
    Threads = ($procs | Measure-Object NumberOfLogicalProcessors -Sum).Sum
    Avx     = [DllmEnv.Native]::IsProcessorFeaturePresent(39)
    Avx2    = [DllmEnv.Native]::IsProcessorFeaturePresent(40)
    Avx512F = [DllmEnv.Native]::IsProcessorFeaturePresent(41)
    Fma     = $fma   # null: not readable from Windows PowerShell 5.1
}

# --- RAM -------------------------------------------------------------------
$dimms = @(Try-Get { Get-CimInstance Win32_PhysicalMemory } @())
$ram = [ordered]@{
    TotalGiB = GiB ($os.TotalVisibleMemorySize * 1KB)
    FreeGiB  = GiB ($os.FreePhysicalMemory * 1KB)
    Modules  = $dimms.Count
    SpeedMHz = Try-Get { ($dimms | Measure-Object ConfiguredClockSpeed -Minimum).Minimum }
}

# --- GPUs (display class registry keys: exact 64-bit VRAM, unlike Win32_VideoController) ---
$vendors = @{ '1002' = 'AMD'; '10DE' = 'NVIDIA'; '8086' = 'Intel'; '5143' = 'Qualcomm'; '1414' = 'Microsoft' }
$class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
$gpus = @()
foreach ($key in @(Get-ChildItem $class -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -match '^\d{4}$' })) {
    $p = Try-Get { Get-ItemProperty $key.PSPath }
    if (-not $p -or -not $p.DriverDesc -or $p.DriverDesc -match 'Basic (Render|Display)|Remote Display|Virtual|Parsec|Citrix') { continue }
    $id = [string]$p.MatchingDeviceId
    $ven = $null; $dev = $null
    if ($id -match 'VEN_([0-9A-Fa-f]{4})') { $ven = $Matches[1].ToUpperInvariant() }
    if ($id -match 'DEV_([0-9A-Fa-f]{4})') { $dev = $Matches[1].ToUpperInvariant() }
    $vendor = $vendors[[string]$ven]
    if (-not $vendor -and $id -match 'QCOM') { $vendor = 'Qualcomm' }
    if (-not $vendor) { $vendor = [string]$p.ProviderName }
    $vram = $p.'HardwareInformation.qwMemorySize'
    if ($null -eq $vram) { $vram = $p.'HardwareInformation.MemorySize' }
    if ($vram -is [byte[]]) { $vram = if ($vram.Length -ge 8) { [BitConverter]::ToUInt64($vram, 0) } else { [BitConverter]::ToUInt32($vram, 0) } }
    $gpus += [ordered]@{
        Name          = ($p.DriverDesc -replace '\s+', ' ').Trim()
        Vendor        = $vendor
        VendorId      = $ven
        DeviceId      = $dev
        HardwareId    = $id
        DriverVersion = $p.DriverVersion
        DriverDate    = Try-Get { [datetime]::ParseExact($p.DriverDate, 'M-d-yyyy', [Globalization.CultureInfo]::InvariantCulture).ToString('yyyy-MM-dd') } $p.DriverDate
        VramGiB       = GiB $vram
    }
}

# --- Disk that holds the models ---------------------------------------------
$disk = [ordered]@{ Drive = $null }
$root = Try-Get { [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($ModelDir)) }
if ($root -and $root -match '^([A-Za-z]):') {
    $letter = $Matches[1].ToUpperInvariant()
    $disk.Drive = "${letter}:"
    $vol = Try-Get { Get-Volume -DriveLetter $letter }
    $pd = Try-Get { Get-Partition -DriveLetter $letter | Get-Disk | Get-PhysicalDisk | Select-Object -First 1 }
    $disk.Model = Try-Get { ($pd.FriendlyName -replace '\s+', ' ').Trim() }
    $disk.Media = Try-Get { [string]$pd.MediaType }     # SSD / HDD / Unspecified
    $disk.Bus = Try-Get { [string]$pd.BusType }         # NVMe / SATA / USB ...
    $disk.SizeGiB = Try-Get { GiB $pd.Size }
    $disk.FreeGiB = Try-Get { GiB $vol.SizeRemaining }
}

# --- Power (laptops on battery and power-saver plans throttle) ---------------
$battery = @(Try-Get { Get-CimInstance Win32_Battery } @())
$power = [ordered]@{
    Battery = $battery.Count -gt 0
    OnAc    = if ($battery.Count -gt 0) { $battery[0].BatteryStatus -ne 1 } else { $true }
    Plan    = Try-Get {
        # The plan's name is translated; map the well-known GUIDs and keep any other GUID as it is.
        $plans = @{ '381b4222-f694-41f0-9685-ff5bb260df2e' = 'Balanced'; '8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c' = 'High performance'
                    'a1841308-3541-4fab-bc81-f71556f20b4a' = 'Power saver'; 'e9a42b02-d5df-448d-aa00-03f14749eb61' = 'Ultimate performance' }
        $guid = [regex]::Match((& powercfg /getactivescheme | Out-String), '[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}').Value
        if ($plans[$guid]) { $plans[$guid] } else { $guid }
    }
}

# --- Toolchain and sources ---------------------------------------------------
$vortice = Join-Path (Split-Path $repo -Parent) 'Vortice.Windows'
$dllmExe = Join-Path $repo 'src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe'
$dml = Join-Path (Split-Path $dllmExe -Parent) 'DirectML.dll'
$software = [ordered]@{
    DotnetSdk       = Try-Get { (& dotnet --version).Trim() }
    PowerShell      = $PSVersionTable.PSVersion.ToString()
    DirectLlmCommit = (& git -C $repo rev-parse --short=12 HEAD).Trim()
    DirectLlmBranch = (& git -C $repo rev-parse --abbrev-ref HEAD).Trim()
    DirectLlmDirty  = [bool](& git -C $repo status --porcelain --untracked-files=no)
    VorticeCommit   = Try-Get { if (Test-Path $vortice) { (& git -C $vortice rev-parse --short=12 HEAD).Trim() } }
    DirectMl        = Try-Get { if (Test-Path $dml) { (Get-Item $dml).VersionInfo.FileVersion } }
    DllmBuilt       = Test-Path $dllmExe
}

# --- The engine's own view: the latest calibration (adapter id, driver, measured rates) ---
$calibration = $null
$calDir = Join-Path $env:LOCALAPPDATA 'DirectLLM\calibration'
if (Test-Path $calDir) {
    $file = Get-ChildItem $calDir -Filter *.json | Where-Object { $_.Name -notlike 'ssd-*' } |
        Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
    if ($file) { $calibration = Try-Get { Get-Content $file.FullName -Raw | ConvertFrom-Json } }
}

# --- Slug for docs/hardware/<slug>.md: the adapter the engine calibrated on, else the largest ---
$main = $null
if ($calibration -and $calibration.Key) {
    $main = $gpus | Where-Object { $calibration.Key -like "$($_.Name)*" } | Select-Object -First 1
}
if (-not $main) { $main = $gpus | Sort-Object { $_.VramGiB } -Descending | Select-Object -First 1 }
$slug = 'cpu-only'
if ($main) {
    $name = $main.Name -replace '\((R|TM|C)\)', '' -replace '(?i)\b(graphics|series)\b', ''
    if ($main.Vendor -and $name -notmatch "(?i)^\s*$([regex]::Escape($main.Vendor))") { $name = "$($main.Vendor) $name" }
    $slug = ($name.ToLowerInvariant() -replace '[^a-z0-9]+', '-').Trim('-')
}

$envInfo = [ordered]@{
    Slug        = $slug
    CollectedUtc = (Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ssZ')
    Windows     = $windows
    Cpu         = $cpu
    Ram         = $ram
    Gpus        = $gpus
    Disk        = $disk
    Power       = $power
    Software    = $software
    Calibration = $calibration
}

New-Item -ItemType Directory -Force $Out | Out-Null
$jsonPath = Join-Path $Out 'env.json'
$mdPath = Join-Path $Out 'env.md'
$utf8 = New-Object Text.UTF8Encoding $false
$full = { param($p) $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($p) }
[IO.File]::WriteAllText((& $full $jsonPath), ($envInfo | ConvertTo-Json -Depth 6), $utf8)

# --- The compact table of the PR template -----------------------------------
function Rate($BytesPerSecond) {
    if (-not $BytesPerSecond) { return 'n/a' }
    $inv = [Globalization.CultureInfo]::InvariantCulture
    if ($BytesPerSecond -lt 1e9) { return [string]::Format($inv, '{0:F0} MB/s', $BytesPerSecond / 1e6) }
    [string]::Format($inv, '{0:F1} GB/s', $BytesPerSecond / 1e9)
}
function Tflops($Flops, $Digits) { [string]::Format([Globalization.CultureInfo]::InvariantCulture, "{0:F$Digits}", $Flops / 1e12) }
$isa = @()
if ($cpu.Avx2) { $isa += 'AVX2' } elseif ($cpu.Avx) { $isa += 'AVX' }
if ($cpu.Fma) { $isa += 'FMA' }
if ($cpu.Avx512F) { $isa += 'AVX-512F' }
if ($isa.Count -eq 0) { $isa += 'no AVX' }
$rows = @()
foreach ($g in $gpus) {
    $rows += "| GPU | $($g.Name), $($g.VramGiB) GB, ``$($g.VendorId):$($g.DeviceId)``, driver $($g.DriverVersion) ($($g.DriverDate)) |"
}
if ($gpus.Count -eq 0) { $rows += '| GPU | none |' }
$rows += "| CPU | $($cpu.Name), $($cpu.Cores) cores / $($cpu.Threads) threads, $($isa -join ' ') |"
$ramSpeed = if ($ram.SpeedMHz) { ", $($ram.SpeedMHz) MHz" } else { '' }
$rows += "| RAM | $($ram.TotalGiB) GB$ramSpeed |"
$diskRate = ''
if ($calibration -and $calibration.SsdCalibrated) {
    $diskRate = ", $(Rate $calibration.SsdSequentialBandwidth) sequential / $(Rate $calibration.SsdRandomBandwidth) random (calibrated on $($calibration.SsdVolume))"
}
$rows += "| Disk | $($disk.Model), $($disk.Bus) $($disk.Media)$diskRate |"
$powerText = if ($power.Battery) { if ($power.OnAc) { 'laptop on AC' } else { 'laptop ON BATTERY' } } else { 'desktop' }
$rows += "| OS | $($windows.Name) $($windows.Version) (build $($windows.Build)), $powerText, power plan $($power.Plan) |"
$dirty = if ($software.DirectLlmDirty) { ' (dirty)' } else { '' }
$rows += "| Software | .NET SDK $($software.DotnetSdk), DirectML $($software.DirectMl), DirectLLM ``$($software.DirectLlmCommit)``$dirty, Vortice ``$($software.VorticeCommit)`` |"
if ($calibration) {
    $rows += "| Calibration | VRAM $(Rate $calibration.VramBandwidth), CPU $(Rate $calibration.CpuBandwidth), upload $(Rate $calibration.UploadBandwidth), GEMM $(Tflops $calibration.GpuGemmFlops 1) TFLOPS, CPU prefill $(Tflops $calibration.CpuPrefillFlops 2) TFLOPS |"
} else {
    $rows += '| Calibration | none yet: run `dllm calibrate -m <model>` and collect again |'
}
$md = @('| | |', '|---|---|') + $rows
[IO.File]::WriteAllLines((& $full $mdPath), [string[]]$md, $utf8)

$md | ForEach-Object { Write-Output $_ }
Write-Output ''
Write-Output "slug: $slug"
Write-Output "wrote $jsonPath and $mdPath"
if (-not $cpu.Avx2) { Write-Warning 'This CPU has no AVX2: DirectLLM does not run on it.' }
if ($power.Battery -and -not $power.OnAc) { Write-Warning 'On battery: plug in before benchmarking.' }
if (-not $calibration) { Write-Warning 'No calibration found: build, run dllm calibrate -m <model>, then collect again.' }
