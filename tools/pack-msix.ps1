<#
.SYNOPSIS
Builds DirectLLM.App as an MSIX package from the dotnet CLI (docs/reference.md, "MSIX package").

.DESCRIPTION
Publishes src/DirectLLM.App with WindowsPackageType=MSIX: self-contained .NET (ASP.NET Core included, for the
server), the Windows App SDK app-local, Package.appxmanifest (runFullTrust, a startup task that is off until the
user turns on Start at sign-in). Unsigned by default; -CertificateThumbprint signs it with a certificate from the
current user's store (a test certificate must be trusted in TrustedPeople to install the package).

-Register registers the package layout instead (developer mode, no signature needed) for a local test; remove it
afterwards with: Get-AppxPackage DirectLLM.App | Remove-AppxPackage

The MSIX build writes into the same bin folder as the development build; run `dotnet build -c Release` afterwards
to get the unpackaged build back.

.EXAMPLE
& tools\pack-msix.ps1 -Out artifacts\msix
& tools\pack-msix.ps1 -Register
#>
param(
    [string] $Out = (Join-Path $PSScriptRoot '..\artifacts\msix'),
    [string] $CertificateThumbprint,
    [switch] $Register
)
$ErrorActionPreference = 'Stop'
$project = Join-Path $PSScriptRoot '..\src\DirectLLM.App\DirectLLM.App.csproj'
$out = [IO.Path]::GetFullPath($Out).TrimEnd('\') + '\'
$args = @('publish', $project, '-c', 'Release', '-p:WindowsPackageType=MSIX', '-p:GenerateAppxPackageOnBuild=true',
    '-p:AppxBundle=Never', '-p:AppxSymbolPackageEnabled=false', "-p:AppxPackageDir=$out")
if ($CertificateThumbprint) {
    $args += @('-p:AppxPackageSigningEnabled=true', "-p:PackageCertificateThumbprint=$CertificateThumbprint")
} else {
    $args += '-p:AppxPackageSigningEnabled=false'
}
dotnet @args
if ($LASTEXITCODE -ne 0) { throw 'dotnet publish failed' }
$msix = Get-ChildItem $out -Recurse -Filter *.msix | Sort-Object LastWriteTime | Select-Object -Last 1
"package: $($msix.FullName) ($([math]::Round($msix.Length / 1MB)) MB)"

if ($Register) {
    $layout = Join-Path $PSScriptRoot '..\src\DirectLLM.App\bin\Release\net10.0-windows10.0.19041.0\win-x64\AppxManifest.xml'
    Add-AppxPackage -Register (Resolve-Path $layout)
    $pkg = Get-AppxPackage DirectLLM.App
    "registered $($pkg.PackageFullName); start it with: explorer shell:AppsFolder\$($pkg.PackageFamilyName)!App"
}
