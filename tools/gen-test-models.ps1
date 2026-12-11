<#
.SYNOPSIS
Builds the generated Qwen4 test models (TestModels.Qwen4Tiny/TinyNoPle/Wide/WideNoPle/WideF32) in
<ModelsDir>\tiny-qwen4-moe.

.DESCRIPTION
1. Downloads tiny-random/qwen4-moe (random weights, about 16 MB) into <ModelsDir>\tiny-qwen4-moe, pinned to the
   revision the tests were measured on, unless config.json and model.safetensors are already there.
2. Converts it to F32 with llama.cpp's convert_hf_to_gguf.py (tiny-qwen4-moe-f32.gguf).
3. tests\DirectLLM.Tests\Data\gen_qwen4_tiny.py: tiny-qwen4-moe-x64.gguf and tiny-qwen4-moe-x64-nople.gguf (31 MB each).
4. tests\DirectLLM.Tests\Data\gen_qwen4_wide.py: tiny-qwen4-wide.gguf, -nople.gguf (185 MB each) and -f32.gguf (476 MB).
Steps whose outputs exist are skipped unless -Force. The outputs are deterministic (fixed seeds).

The other generated models need no script: tests\DirectLLM.Tests\TestSupport\SyntheticModels.cs writes tiny Qwen3,
Qwen3 MoE, Qwen3.5 MoE, Qwen2, Llama and Granite models (and one with a matrix of every quant type) on first use, with
no download and no Python. Only Qwen4 comes from here: its tiny model starts from tiny-random/qwen4-moe's weights and
tokenizer, which llama.cpp's converter (torch) turns into GGUF.

Python: with uv on the PATH, the scripts run in a throwaway environment with torch, numpy, sentencepiece, protobuf
and transformers 5 (the model's tokenizer-compat\tokenizer_config.json names TokenizersBackend, which the
transformers 4.57 of llama.cpp's requirements-convert_hf_to_gguf.txt lacks); otherwise -Python (default "python")
must already have those packages. llama.cpp must be a checkout with the qwen4exp architecture.

.EXAMPLE
pwsh tools\gen-test-models.ps1
pwsh tools\gen-test-models.ps1 -ModelsDir e:\models -LlamaCpp e:\src\llama.cpp -Force
#>
param(
    # Where the tests look for models (DLLM_MODELS_DIR, default d:\downloads).
    [string]$ModelsDir = $(if ($env:DLLM_MODELS_DIR) { $env:DLLM_MODELS_DIR } else { 'd:\downloads' }),
    # A llama.cpp checkout; default: llama.cpp next to the repository or next to one of its parent folders.
    [string]$LlamaCpp,
    # A Python with the converter's packages, used instead of uv.
    [string]$Python,
    # Rebuild every output, even those that exist.
    [switch]$Force
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$Repo = 'tiny-random/qwen4-moe'
$Revision = '63b032856688b3841b0d968ef6ff6a2fab6c48dc'
$RepoRoot = Split-Path $PSScriptRoot -Parent
$DataDir = Join-Path $RepoRoot 'tests\DirectLLM.Tests\Data'

function Find-LlamaCpp {
    for ($dir = $RepoRoot; $dir; $dir = Split-Path $dir -Parent) {
        $parent = Split-Path $dir -Parent
        if (-not $parent) { break }
        $candidate = Join-Path $parent 'llama.cpp'
        if (Test-Path (Join-Path $candidate 'convert_hf_to_gguf.py')) { return $candidate }
    }
    return $null
}

if (-not $LlamaCpp) { $LlamaCpp = Find-LlamaCpp }
if (-not $LlamaCpp -or -not (Test-Path (Join-Path $LlamaCpp 'convert_hf_to_gguf.py'))) {
    throw "llama.cpp checkout not found: pass -LlamaCpp, or clone it next to the repository"
}
$LlamaCpp = (Resolve-Path $LlamaCpp).Path
$Convert = Join-Path $LlamaCpp 'convert_hf_to_gguf.py'
$GgufPy = Join-Path $LlamaCpp 'gguf-py'
if (-not (Select-String -Path (Join-Path $GgufPy 'gguf\constants.py') -Pattern 'qwen4exp' -SimpleMatch -Quiet)) {
    throw "$LlamaCpp has no qwen4exp architecture: update the checkout"
}

$UseUv = -not $Python -and (Get-Command uv -ErrorAction SilentlyContinue)
if (-not $Python) { $Python = 'python' }
$Packages = @('torch', 'numpy', 'sentencepiece', 'protobuf', 'pyyaml', 'transformers>=5.22,<6')

# Runs a Python script; $Isolated adds -I (the generators read GGUF files that are data, not code).
function Invoke-Python([string[]]$Arguments, [switch]$Isolated) {
    $all = [System.Collections.Generic.List[string]]::new()
    if ($Isolated) { $all.Add('-I') }
    $all.AddRange($Arguments)
    if ($UseUv) {
        $with = foreach ($p in $Packages) { '--with'; $p }
        & uv run --no-project @with -- python @all
    } else {
        & $Python @all
    }
    if ($LASTEXITCODE -ne 0) { throw "python $($Arguments[0]) failed with exit code $LASTEXITCODE" }
}

function Test-Outputs([string[]]$Names) {
    if ($Force) { return $false }
    foreach ($n in $Names) {
        if (-not (Test-Path (Join-Path $OutDir $n))) { return $false }
    }
    return $true
}

$OutDir = Join-Path $ModelsDir 'tiny-qwen4-moe'
New-Item -ItemType Directory -Force $OutDir | Out-Null
Write-Host "Models: $OutDir"
Write-Host "llama.cpp: $LlamaCpp"

# 1. The Hugging Face model.
if (-not (Test-Path (Join-Path $OutDir 'config.json')) -or -not (Test-Path (Join-Path $OutDir 'model.safetensors'))) {
    Write-Host "Downloading $Repo@$Revision"
    # Without README.md: the converter would copy its model card (base model, tags) into the GGUF metadata, and the
    # models the tests were measured on were converted without it.
    $download = 'import sys; from huggingface_hub import snapshot_download; ' +
        'snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], ignore_patterns=["README.md"])'
    Invoke-Python @('-c', $download, $Repo, $Revision, $OutDir)
}

# 2. F32 GGUF.
$F32 = Join-Path $OutDir 'tiny-qwen4-moe-f32.gguf'
if (-not (Test-Outputs @('tiny-qwen4-moe-f32.gguf'))) {
    Write-Host 'Converting to tiny-qwen4-moe-f32.gguf'
    Invoke-Python @($Convert, $OutDir, '--outtype', 'f32', '--outfile', $F32)
}

# 3. The tiny models.
if (-not (Test-Outputs @('tiny-qwen4-moe-x64.gguf', 'tiny-qwen4-moe-x64-nople.gguf'))) {
    Write-Host 'Writing tiny-qwen4-moe-x64.gguf, tiny-qwen4-moe-x64-nople.gguf'
    Invoke-Python @((Join-Path $DataDir 'gen_qwen4_tiny.py'), $GgufPy, $F32) -Isolated
}

# 4. The GPU-sized models.
if (-not (Test-Outputs @('tiny-qwen4-wide.gguf', 'tiny-qwen4-wide-nople.gguf', 'tiny-qwen4-wide-f32.gguf'))) {
    Write-Host 'Writing tiny-qwen4-wide.gguf, tiny-qwen4-wide-nople.gguf, tiny-qwen4-wide-f32.gguf'
    Invoke-Python @((Join-Path $DataDir 'gen_qwen4_wide.py'), $GgufPy, (Join-Path $OutDir 'tiny-qwen4-moe-x64.gguf')) -Isolated
}

Get-ChildItem $OutDir -Filter *.gguf | ForEach-Object { '{0,-36} {1,12:N0}' -f $_.Name, $_.Length }
