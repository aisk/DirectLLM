<#
.SYNOPSIS
  Runs one code agent non-interactively against a local `dllm serve` and records every request it sends
  (docs/design-app.md, phase 0).

.DESCRIPTION
  Starts `dllm serve` on a free 127.0.0.1 port with --dump-requests (unless -BaseUrl names a running server), then
  runs the agent in a scratch folder with an isolated configuration: its settings, state and credentials live under
  the probe's output folder, so the user's own agent configuration is neither read nor written. Variables of the
  calling shell that would steer an agent (ANTHROPIC_*, CLAUDE*, OPENAI_*, CODEX_*, OPENCODE_*, CRUSH_*) are removed
  from the agent's environment. Claude Code gets a dummy token and CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1.

  Output folder: work\ (the agent's working folder), dump\ (request bodies and requests.log), home\ (the agent's
  isolated configuration), agent.out.txt / agent.err.txt, server.err.txt.

.EXAMPLE
  pwsh tools/agent-probe.ps1 -Agent claude -Model D:\models\Qwen3.5-9B-Q4_K_M.gguf
#>
param(
    [Parameter(Mandatory)][ValidateSet('claude', 'codex', 'opencode', 'crush')] [string]$Agent,
    [string]$Model,
    [int]$Ctx = 65536,
    [string]$Task = 'Create a file named hello.txt in the current folder containing exactly the text: hi',
    [string]$OutDir,
    [string]$BaseUrl,          # reuse a running server (e.g. http://127.0.0.1:3556); then no dump is written here
    [string]$Dllm,             # dllm.exe (default: the Release build of this checkout)
    [int]$TimeoutSeconds = 900,
    [string[]]$ExtraArgs = @(),
    [hashtable]$ExtraEnv = @{},
    # opencode, Crush: point the agent's small model (titles) at a second model entry that asks for no thinking, so a
    # thinking model does not reason at length over a title (docs/design-app.md 12, S6).
    [switch]$FastSmallModel
)
$ErrorActionPreference = 'Stop'
$repo = Split-Path $PSScriptRoot -Parent
if (-not $OutDir) { $OutDir = Join-Path ([IO.Path]::GetTempPath()) "dllm-agent-probe\$Agent-$(Get-Date -Format yyyyMMdd-HHmmss)" }
$work = New-Item -ItemType Directory -Force (Join-Path $OutDir 'work')
$dump = Join-Path $OutDir 'dump'
$home_ = New-Item -ItemType Directory -Force (Join-Path $OutDir 'home')
$alias = 'directllm'
$token = 'directllm'

$server = $null
if (-not $BaseUrl) {
    if (-not $Model) { throw 'Give -Model (a GGUF) or -BaseUrl' }
    if (-not $Dllm) { $Dllm = Join-Path $repo 'src\DirectLLM.Cli\bin\Release\net10.0\dllm.exe' }
    $l = [Net.Sockets.TcpListener]::new([Net.IPAddress]::Loopback, 0); $l.Start(); $port = $l.LocalEndpoint.Port; $l.Stop()
    $BaseUrl = "http://127.0.0.1:$port"
    $server = Start-Process -FilePath $Dllm -PassThru -NoNewWindow -RedirectStandardError (Join-Path $OutDir 'server.err.txt') `
        -RedirectStandardOutput (Join-Path $OutDir 'server.out.txt') `
        -ArgumentList @('serve', '-m', $Model, '--port', $port, '--context', $Ctx, '--alias', $alias, '--dump-requests', $dump)
    $deadline = (Get-Date).AddMinutes(5)
    while ($true) {
        if ($server.HasExited) { throw "dllm serve exited: $(Get-Content (Join-Path $OutDir 'server.err.txt') -Raw)" }
        try { if ((Invoke-RestMethod "$BaseUrl/health" -TimeoutSec 2).status -eq 'ok') { break } } catch { }
        if ((Get-Date) -gt $deadline) { throw 'dllm serve did not become ready' }
        Start-Sleep -Milliseconds 500
    }
}

# The agent's environment: ours without the variables that steer agents, plus the agent's own.
$psi = [Diagnostics.ProcessStartInfo]::new()
foreach ($k in @($psi.Environment.Keys)) {
    if ($k -match '^(ANTHROPIC_|CLAUDE|OPENAI_|CODEX_|OPENCODE_|CRUSH_|XDG_)') { [void]$psi.Environment.Remove($k) }
}
$envs = @{}
$args_ = @()
switch ($Agent) {
    'claude' {
        $envs = @{
            CLAUDE_CONFIG_DIR = "$home_\claude"
            ANTHROPIC_BASE_URL = $BaseUrl
            ANTHROPIC_AUTH_TOKEN = $token
            ANTHROPIC_MODEL = $alias
            ANTHROPIC_DEFAULT_OPUS_MODEL = $alias
            ANTHROPIC_DEFAULT_SONNET_MODEL = $alias
            ANTHROPIC_DEFAULT_HAIKU_MODEL = $alias
            CLAUDE_CODE_SUBAGENT_MODEL = $alias
            CLAUDE_CODE_MAX_CONTEXT_TOKENS = "$Ctx"
            CLAUDE_CODE_MAX_OUTPUT_TOKENS = '8192'
            CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC = '1'
            CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS = '1'
            CLAUDE_CODE_ATTRIBUTION_HEADER = '0'
        }
        $exe = 'claude'
        $args_ = @('-p', $Task, '--output-format', 'stream-json', '--verbose', '--dangerously-skip-permissions')
    }
    'codex' {
        $envs = @{ CODEX_HOME = "$home_\codex"; DIRECTLLM_API_KEY = $token }
        New-Item -ItemType Directory -Force "$home_\codex" | Out-Null
        $exe = 'codex'
        # -c overrides only: no configuration file is written.
        $args_ = @('exec', '--skip-git-repo-check', '--dangerously-bypass-approvals-and-sandbox', '--json',
            '-m', $alias, '-c', 'model_provider="directllm"',
            '-c', "model_providers.directllm={name=`"DirectLLM`",base_url=`"$BaseUrl/v1`",wire_api=`"responses`",env_key=`"DIRECTLLM_API_KEY`"}",
            '-c', "model_context_window=$Ctx", $Task)
    }
    'opencode' {
        $config = @{
            '$schema' = 'https://opencode.ai/config.json'
            model = "directllm/$alias"
            small_model = if ($FastSmallModel) { "directllm/$alias-fast" } else { "directllm/$alias" }
            provider = @{
                directllm = @{
                    npm = '@ai-sdk/openai-compatible'; name = 'DirectLLM'
                    options = @{ baseURL = "$BaseUrl/v1"; apiKey = $token }
                    models = @{
                        $alias = @{ name = 'DirectLLM'; tool_call = $true; limit = @{ context = $Ctx; output = 8192 } }
                        "$alias-fast" = @{ name = 'DirectLLM (no thinking)'; tool_call = $true; limit = @{ context = $Ctx; output = 1024 }; options = @{ reasoningEffort = 'off' } }
                    }
                }
            }
        } | ConvertTo-Json -Depth 8 -Compress
        $envs = @{
            OPENCODE_CONFIG_CONTENT = $config
            XDG_CONFIG_HOME = "$home_\config"; XDG_DATA_HOME = "$home_\data"; XDG_STATE_HOME = "$home_\state"; XDG_CACHE_HOME = "$home_\cache"
            OPENCODE_DISABLE_AUTOUPDATE = '1'; OPENCODE_DISABLE_MODELS_FETCH = '1'; OPENCODE_DISABLE_CLAUDE_CODE = '1'
        }
        $exe = 'opencode'
        # --standalone: a private server with this environment, not the user's background service.
        $args_ = @('run', '--standalone', '--auto', '--format', 'json', '-m', "directllm/$alias", $Task)
    }
    'crush' {
        $cfgDir = New-Item -ItemType Directory -Force "$home_\crush-config"
        @{
            '$schema' = 'https://charm.land/crush.json'
            providers = @{
                directllm = @{
                    type = 'openai-compat'; name = 'DirectLLM'; base_url = "$BaseUrl/v1"; api_key = $token
                    models = @(
                        @{ id = $alias; name = 'DirectLLM'; context_window = $Ctx; default_max_tokens = 8192 },
                        @{ id = "$alias-fast"; name = 'DirectLLM (no thinking)'; context_window = $Ctx; default_max_tokens = 1024
                           can_reason = $true; reasoning_levels = @('off', 'low', 'high'); default_reasoning_effort = 'off' })
                }
            }
            models = @{
                large = @{ model = $alias; provider = 'directllm' }
                small = @{ model = $(if ($FastSmallModel) { "$alias-fast" } else { $alias }); provider = 'directllm' }
            }
            options = @{ disable_metrics = $true; disable_provider_auto_update = $true }
        } | ConvertTo-Json -Depth 8 | Set-Content (Join-Path $cfgDir 'crush.json')
        $envs = @{
            CRUSH_GLOBAL_CONFIG = "$cfgDir"; CRUSH_GLOBAL_DATA = "$home_\crush-data"
            CRUSH_DISABLE_METRICS = '1'; CRUSH_DISABLE_PROVIDER_AUTO_UPDATE = '1'; DO_NOT_TRACK = '1'
        }
        $exe = 'crush'
        $args_ = @('run', '--quiet', '-y', '-m', "directllm/$alias", $Task)
    }
}
foreach ($k in $envs.Keys) { $psi.Environment[$k] = $envs[$k] }
foreach ($k in $ExtraEnv.Keys) { $psi.Environment[$k] = [string]$ExtraEnv[$k] }
$psi.FileName = (Get-Command $exe -CommandType Application | Select-Object -First 1).Source
foreach ($a in $args_ + $ExtraArgs) { $psi.ArgumentList.Add([string]$a) }
$psi.WorkingDirectory = $work
$psi.UseShellExecute = $false
$psi.RedirectStandardOutput = $true
$psi.RedirectStandardError = $true
$psi.RedirectStandardInput = $true

Write-Host "probe: $Agent against $BaseUrl in $work"
$sw = [Diagnostics.Stopwatch]::StartNew()
$p = [Diagnostics.Process]::Start($psi)
$p.StandardInput.Close()
$out = $p.StandardOutput.ReadToEndAsync()
$err = $p.StandardError.ReadToEndAsync()
if (-not $p.WaitForExit($TimeoutSeconds * 1000)) { $p.Kill($true); Write-Host "probe: timed out after $TimeoutSeconds s" }
Set-Content (Join-Path $OutDir 'agent.out.txt') $out.Result
Set-Content (Join-Path $OutDir 'agent.err.txt') $err.Result
if ($server) { Stop-Process -Id $server.Id -ErrorAction SilentlyContinue }

$hello = Join-Path $work 'hello.txt'
[pscustomobject]@{
    Agent = $Agent
    ExitCode = if ($p.HasExited) { $p.ExitCode } else { 'timeout' }
    Seconds = [math]::Round($sw.Elapsed.TotalSeconds)
    HelloTxt = if (Test-Path $hello) { (Get-Content $hello -Raw).Trim() } else { '(missing)' }
    Requests = if (Test-Path "$dump\requests.log") { (Get-Content "$dump\requests.log").Count } else { 0 }
    OutDir = $OutDir
} | Format-List
if (Test-Path "$dump\requests.log") { Get-Content "$dump\requests.log" }
