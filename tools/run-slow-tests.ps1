<#
.SYNOPSIS
Runs the whole test suite with the slow tests (DLLM_SLOW_TESTS=1) in chunks, one test process at a time.

.DESCRIPTION
Each chunk is one `dotnet test` with a trait filter, so its test host exits (and gives back the models it mapped)
before the next chunk starts. The chunks, in order:

  fast         Category!=Slow on the whole solution, one test project at a time: the usual suite
  slow         Category=Slow, neither Huge, Warp nor DiskWrite: 8B/9B parity, long context, the 3072-token tiny Qwen4 parity
  warp         Category=Warp: kernel and small-model tests on WARP (4-lane waves, UMA); takes every CPU core
  huge-qwen3   Category=Huge, Qwen3-30B-A3B (expert cache, device loss, governor)
  huge-qwen35  Category=Huge, Qwen3.5-35B-A3B
  huge-qwen4   Category=Huge, Qwen4-35B-A3B
  huge-muse    Category=Huge, Muse Glimmer 1.5 30B
  disk-write   Category=DiskWrite: real models' KV written to disk and restored (DLLM_DISK_WRITE_TESTS=1);
               only when -Chunk names it, to spare the SSD

The Huge tests (30B/35B) are in the gpu collection, which runs one class at a time, so a chunk maps one big model
at a time; the slow chunk fits in 16 GB of RAM.

The script stops at the first chunk that fails. Every process a chunk starts runs in a job object that is closed
when the chunk ends, on Ctrl+C or on an error, so no test host is left behind holding a model. Each chunk's output
goes to <Results>\<chunk>.log; the script prints one line per chunk and the failed tests.

.EXAMPLE
pwsh tools\run-slow-tests.ps1
pwsh tools\run-slow-tests.ps1 -Chunk huge-qwen4 -NoBuild
pwsh tools\run-slow-tests.ps1 -Chunk slow,huge-qwen3 -Continue
pwsh tools\run-slow-tests.ps1 -Chunk huge-qwen35 -Filter FullyQualifiedName~Session
pwsh tools\run-slow-tests.ps1 -List
#>
param(
    # The chunks to run, by name (default: all but disk-write, in order).
    [string[]]$Chunk,
    # Run the chunks after a failed one too.
    [switch]$Continue,
    # Skip the build (the Release binaries must be current).
    [switch]$NoBuild,
    # Narrow every chunk further: an extra dotnet test filter, joined with &.
    [string]$Filter,
    # Print the chunks and their filters, and run nothing.
    [switch]$List,
    [string]$Configuration = 'Release',
    # Where the chunk logs go.
    [string]$Results = $(Join-Path ([IO.Path]::GetTempPath()) 'dllm-slow-tests')
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$RepoRoot = Split-Path $PSScriptRoot -Parent
$Solution = Join-Path $RepoRoot 'DirectLLM.slnx'
$EngineTests = Join-Path $RepoRoot 'tests\DirectLLM.Tests'

$Chunks = @(
    [pscustomobject]@{ Name = 'fast'; Target = $Solution; Filter = 'Category!=Slow' }
    [pscustomobject]@{ Name = 'slow'; Target = $EngineTests; Filter = 'Category=Slow&Category!=Huge&Category!=Warp&Category!=DiskWrite' }
    [pscustomobject]@{ Name = 'warp'; Target = $EngineTests; Filter = 'Category=Warp' }
    # The Huge tests by the Model trait they carry (TestSupport/Slow.cs, HugeModel; TestModelsTests checks every one has it).
    [pscustomobject]@{ Name = 'huge-qwen3'; Target = $EngineTests; Filter = 'Category=Huge&Model=Qwen3-30B-A3B&Category!=DiskWrite' }
    [pscustomobject]@{ Name = 'huge-qwen35'; Target = $EngineTests; Filter = 'Category=Huge&Model=Qwen3.5-35B-A3B&Category!=DiskWrite' }
    [pscustomobject]@{ Name = 'huge-qwen4'; Target = $EngineTests; Filter = 'Category=Huge&Model=Qwen4-35B-A3B&Category!=DiskWrite' }
    [pscustomobject]@{ Name = 'huge-muse'; Target = $EngineTests; Filter = 'Category=Huge&Model=Muse-Glimmer-30B&Category!=DiskWrite' }
    # Writes real models' KV to disk: run only when -Chunk names it, to spare the SSD.
    [pscustomobject]@{ Name = 'disk-write'; Target = $EngineTests; Filter = 'Category=DiskWrite' }
)

if ($Filter) {
    foreach ($c in $Chunks) { $c.Filter = "($($c.Filter))&($Filter)" }
}
if ($List) {
    $Chunks | Format-Table Name, Filter, @{ n = 'Target'; e = { Split-Path $_.Target -Leaf } } -AutoSize
    return
}
if ($Chunk) {
    # pwsh -File passes "a,b" as one string.
    $Chunk = @($Chunk | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
    $unknown = @($Chunk | Where-Object { $_ -notin $Chunks.Name })
    if ($unknown) {
        throw "Unknown chunk(s): $($unknown -join ', '). Chunks: $($Chunks.Name -join ', ')"
    }
    $Chunks = @($Chunks | Where-Object { $_.Name -in $Chunk })
}
else {
    $Chunks = @($Chunks | Where-Object Name -ne 'disk-write')
}

# A job object that kills its processes when it is closed or terminated: a chunk's dotnet test, its test hosts and
# any llama.cpp reference tool they start.
Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public sealed class DllmTestJob : IDisposable
{
    [StructLayout(LayoutKind.Sequential)]
    struct BasicLimits
    {
        public long PerProcessUserTimeLimit, PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize, MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass, SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    struct ExtendedLimits
    {
        public BasicLimits Basic;
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount, ReadTransferCount, WriteTransferCount, OtherTransferCount;
        public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
    }

    const int ExtendedLimitInformation = 9, BasicProcessIdList = 3;
    const uint KillOnJobClose = 0x2000;

    [DllImport("kernel32.dll", SetLastError = true)] static extern IntPtr CreateJobObject(IntPtr attributes, string name);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool SetInformationJobObject(IntPtr job, int cls, ref ExtendedLimits info, int size);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool QueryInformationJobObject(IntPtr job, int cls, ref ExtendedLimits info, int size, IntPtr ret);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool QueryInformationJobObject(IntPtr job, int cls, IntPtr info, int size, IntPtr ret);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool TerminateJobObject(IntPtr job, uint exitCode);
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool CloseHandle(IntPtr handle);

    IntPtr _job;

    public DllmTestJob()
    {
        _job = CreateJobObject(IntPtr.Zero, null);
        if (_job == IntPtr.Zero) throw new Win32Exception();
        var info = new ExtendedLimits();
        info.Basic.LimitFlags = KillOnJobClose;
        if (!SetInformationJobObject(_job, ExtendedLimitInformation, ref info, Marshal.SizeOf<ExtendedLimits>())) throw new Win32Exception();
    }

    public void Add(IntPtr process)
    {
        if (!AssignProcessToJobObject(_job, process)) throw new Win32Exception();
    }

    /// <summary>The highest commit charge of any one process in the job so far.</summary>
    public ulong PeakProcessCommit
    {
        get
        {
            var info = new ExtendedLimits();
            if (!QueryInformationJobObject(_job, ExtendedLimitInformation, ref info, Marshal.SizeOf<ExtendedLimits>(), IntPtr.Zero)) throw new Win32Exception();
            return info.PeakProcessMemoryUsed.ToUInt64();
        }
    }

    /// <summary>The ids of the processes alive in the job.</summary>
    public int[] ProcessIds()
    {
        const int max = 1024;
        IntPtr buffer = Marshal.AllocHGlobal(8 + IntPtr.Size * max);
        try
        {
            if (!QueryInformationJobObject(_job, BasicProcessIdList, buffer, 8 + IntPtr.Size * max, IntPtr.Zero)) return new int[0];
            int count = Marshal.ReadInt32(buffer, 4);
            var ids = new int[count];
            for (int i = 0; i < count; i++) ids[i] = (int)Marshal.ReadIntPtr(buffer, 8 + i * IntPtr.Size);
            return ids;
        }
        finally
        {
            Marshal.FreeHGlobal(buffer);
        }
    }

    public void Kill()
    {
        if (_job != IntPtr.Zero) TerminateJobObject(_job, 1);
    }

    public void Dispose()
    {
        if (_job != IntPtr.Zero)
        {
            TerminateJobObject(_job, 1);
            CloseHandle(_job);
            _job = IntPtr.Zero;
        }
    }
}
'@

function Format-GB([double]$bytes) { '{0:N1} GB' -f ($bytes / 1GB) }

# Test hosts no running dotnet owns any more, from an earlier run that was killed: report them, they hold memory.
function Show-OrphanedTestHosts {
    $all = @(Get-CimInstance Win32_Process -Filter "Name = 'testhost.exe' OR Name = 'dotnet.exe'")
    $alive = @{}
    foreach ($p in $all) { $alive[[int]$p.ProcessId] = $true }
    foreach ($p in $all | Where-Object { $_.Name -eq 'testhost.exe' -and -not $alive.ContainsKey([int]$_.ParentProcessId) }) {
        Write-Warning ("Orphaned testhost {0} holds {1} (not started by this script; Stop-Process -Id {0} if it is yours)" -f
            $p.ProcessId, (Format-GB $p.WorkingSetSize))
    }
}

# One chunk: dotnet test in a fresh job; returns its result line.
function Invoke-Chunk($c) {
    $log = Join-Path $Results "$($c.Name).log"
    # -m:1: the test projects of the solution one after the other, so two projects' model tests never share the GPU.
    $arguments = @('test', $c.Target, '-c', $Configuration, '--no-build', '-m:1', '--filter', $c.Filter,
        '--logger', 'console;verbosity=normal')
    $job = [DllmTestJob]::new()
    $start = Get-Date
    $peakWs = 0L
    $diskWrite = $env:DLLM_DISK_WRITE_TESTS
    $env:DLLM_DISK_WRITE_TESTS = if ($c.Name -eq 'disk-write') { '1' } else { $null }
    try {
        $p = Start-Process dotnet -ArgumentList $arguments -NoNewWindow -PassThru -RedirectStandardOutput $log `
            -RedirectStandardError "$log.err"
        $job.Add($p.Handle)
        while (-not $p.WaitForExit(1000)) {
            foreach ($id in $job.ProcessIds()) {
                $h = Get-Process -Id $id -ErrorAction SilentlyContinue
                if ($h -and $h.ProcessName -eq 'testhost') {
                    $peakWs = [Math]::Max($peakWs, $h.PeakWorkingSet64)
                }
            }
        }
        $p.WaitForExit()
        $exit = $p.ExitCode
        $peakCommit = $job.PeakProcessCommit
    }
    finally {
        $env:DLLM_DISK_WRITE_TESTS = $diskWrite
        # The test host normally exits with dotnet test; whatever is left (a host whose parent was killed, a
        # llama.cpp tool) goes now.
        $job.Dispose()
    }

    $text = Get-Content $log -Raw -ErrorAction SilentlyContinue
    if (-not $text) { $text = '' }
    # One line per test at normal verbosity: "  Passed DirectLLM.Tests.X.Y [33 s]".
    $outcomes = @([regex]::Matches($text, '(?m)^\s*(Passed|Failed|Skipped) (\S+)') |
        ForEach-Object { [pscustomobject]@{ Outcome = $_.Groups[1].Value; Test = $_.Groups[2].Value } })
    $count = { param($o) @($outcomes | Where-Object Outcome -eq $o).Count }
    $passed = & $count 'Passed'; $failed = & $count 'Failed'; $skipped = & $count 'Skipped'
    $failures = @($outcomes | Where-Object Outcome -eq 'Failed' | ForEach-Object Test | Select-Object -Unique)
    [pscustomobject]@{
        Chunk = $c.Name
        Result = if ($exit -eq 0) { 'ok' } else { "FAILED ($exit)" }
        Passed = $passed
        Failed = $failed
        Skipped = $skipped
        Minutes = [Math]::Round(((Get-Date) - $start).TotalMinutes, 1)
        PeakWorkingSet = Format-GB $peakWs
        PeakCommit = Format-GB $peakCommit
        Failures = $failures
        Log = $log
        ExitCode = $exit
    }
}

New-Item -ItemType Directory -Force $Results | Out-Null
Show-OrphanedTestHosts

if (-not $NoBuild) {
    Write-Host "Building ($Configuration)..."
    dotnet build $Solution -c $Configuration --disable-build-servers -v q -nologo | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Build failed ($LASTEXITCODE)" }
}

$saved = @{}
# The summary parses the English console logger.
$overrides = @{ DLLM_SLOW_TESTS = '1'; DOTNET_CLI_UI_LANGUAGE = 'en'; VSLANG = '1033' }
foreach ($k in $overrides.Keys) {
    $saved[$k] = [Environment]::GetEnvironmentVariable($k)
    [Environment]::SetEnvironmentVariable($k, $overrides[$k])
}
$summary = [System.Collections.Generic.List[object]]::new()
$failedAny = $false
try {
    foreach ($c in $Chunks) {
        Write-Host ("[{0}] {1}  ({2})" -f (Get-Date -Format 'HH:mm:ss'), $c.Name, $c.Filter)
        $r = Invoke-Chunk $c
        $summary.Add($r)
        Write-Host ("    {0}: {1} passed, {2} failed, {3} skipped, {4} min, peak testhost {5} working set / {6} commit" -f
            $r.Result, $r.Passed, $r.Failed, $r.Skipped, $r.Minutes, $r.PeakWorkingSet, $r.PeakCommit)
        if ($r.ExitCode -ne 0) {
            $failedAny = $true
            $r.Failures | ForEach-Object { Write-Host "    failed: $_" -ForegroundColor Red }
            Write-Host "    log: $($r.Log)"
            if (-not $Continue) { break }
        }
    }
}
finally {
    foreach ($k in $saved.Keys) { [Environment]::SetEnvironmentVariable($k, $saved[$k]) }
    Write-Host ''
    $summary | Format-Table Chunk, Result, Passed, Failed, Skipped, Minutes, PeakWorkingSet, PeakCommit -AutoSize | Out-Host
    $notRun = @($Chunks.Name | Where-Object { $_ -notin $summary.Chunk })
    if ($notRun) { Write-Host "Not run: $($notRun -join ', ')" }
}
if ($failedAny) { exit 1 }
