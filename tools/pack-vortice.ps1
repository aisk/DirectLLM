<#
.SYNOPSIS
Rebuilds the Vortice.Windows packages of the local feed (packages\) from an upstream commit (docs/reference.md,
"Vortice").

.DESCRIPTION
DirectLLM uses DirectML operators that no Vortice release on nuget.org has yet, so it restores Vortice from
packages\, packed from an upstream amerkoleci/Vortice.Windows commit. This script clones that commit into a temporary
folder, packs Vortice.DirectX, Vortice.DXGI, Vortice.Direct3D12, Vortice.DirectML and Vortice.Dxc as
3.8.4-dllm.<short commit>, replaces the Vortice.*.nupkg files in packages\ and deletes the clone.

Vortice.DirectML is packed without its DirectML.dll binaries (about 75 MB for four architectures): DirectLLM takes
DirectML.dll from the Microsoft.AI.DirectML package instead (src/DirectLLM/DirectLLM.csproj).

After a run, set VorticeVersion in Directory.Build.props to the printed version, build and run the DML checks.

.EXAMPLE
& tools\pack-vortice.ps1
& tools\pack-vortice.ps1 -Commit 0d16289be9a6572225a6e0514daa9eb7c61a4d54
& tools\pack-vortice.ps1 -Source C:\src\Vortice.Windows -Commit HEAD
#>
param(
    # The commit to pack; the default is upstream PR #539 (DirectML MultiheadAttention1).
    [string]$Commit = '0d16289be9a6572225a6e0514daa9eb7c61a4d54',
    # The repository to clone: a URL or a local checkout.
    [string]$Source = 'https://github.com/amerkoleci/Vortice.Windows.git',
    # The version before the -dllm suffix; one above the last nuget.org release the packed commit builds on.
    [string]$BaseVersion = '3.8.4',
    [string]$Out = (Join-Path $PSScriptRoot '..\packages')
)

$ErrorActionPreference = 'Stop'
$projects = 'Vortice.DirectX', 'Vortice.DXGI', 'Vortice.Direct3D12', 'Vortice.DirectML', 'Vortice.Dxc'

$work = Join-Path ([IO.Path]::GetTempPath()) "pack-vortice-$([guid]::NewGuid().ToString('N').Substring(0, 8))"
try {
    git clone --quiet --no-checkout $Source $work
    if ($LASTEXITCODE -ne 0) { throw "git clone $Source failed" }
    git -C $work checkout --quiet $Commit
    if ($LASTEXITCODE -ne 0) { throw "git checkout $Commit failed" }
    $sha = (git -C $work rev-parse --short=7 HEAD).Trim()
    $version = "$BaseVersion-dllm.$sha"

    # Drop the DirectML.dll binaries and the build props that copies them from the Vortice.DirectML package.
    $csproj = Join-Path $work 'src\Vortice.DirectML\Vortice.DirectML.csproj'
    $lines = Get-Content $csproj | Where-Object { $_ -notmatch '<Content Include="(runtimes|build)\\' }
    Set-Content -Path $csproj -Value $lines -Encoding utf8

    $staging = Join-Path $work 'nupkg'
    foreach ($p in $projects) {
        dotnet pack (Join-Path $work "src\$p\$p.csproj") -c Release -o $staging --nologo -v quiet `
            -p:VersionPrefix=$BaseVersion -p:VersionSuffix=dllm.$sha -p:ContinuousIntegrationBuild=true
        if ($LASTEXITCODE -ne 0) { throw "dotnet pack $p failed" }
    }
    dotnet build-server shutdown | Out-Null

    New-Item -ItemType Directory -Force $Out | Out-Null
    Get-ChildItem $Out -Filter 'Vortice.*.nupkg' | Remove-Item
    Get-ChildItem $staging -Filter '*.nupkg' | Copy-Item -Destination $Out
    Get-ChildItem $Out -Filter 'Vortice.*.nupkg' | ForEach-Object { '{0,-45} {1,8:N0} KB' -f $_.Name, ($_.Length / 1KB) }
    "Packed $Source at $sha as $version. Set VorticeVersion in Directory.Build.props to $version."
}
finally {
    if (Test-Path $work) { Remove-Item -Recurse -Force $work }
}
