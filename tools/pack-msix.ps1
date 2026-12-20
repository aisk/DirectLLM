<#
.SYNOPSIS
Builds DirectLLM.App as an MSIX package from the dotnet CLI (docs/reference.md, "MSIX package").

.DESCRIPTION
Publishes src/DirectLLM.App with WindowsPackageType=MSIX: self-contained .NET (ASP.NET Core included, for the
server), the Windows App SDK app-local, Package.appxmanifest (runFullTrust, a startup task that is off until the
user turns on Start at sign-in). Unsigned by default; -CertificateThumbprint signs it with a certificate from the
current user's store (a test certificate must be trusted in TrustedPeople to install the package).

-TestSign signs it with a self-signed test certificate whose subject is the manifest's publisher
(the Store-assigned CN=818DF042-...). The first run creates the certificate and keeps it next to the package as
DirectLLM-TestSign.pfx (the key, with the password in -CertificatePassword) and DirectLLM-TestSign.cer (the public
certificate); later runs reuse it while its subject still equals the publisher, and create a new one otherwise. The certificate is created in the current user's personal store only long enough
to export it, then removed from there: the script trusts nothing and installs nothing. To install the package, an
administrator trusts the .cer once (docs/reference.md, "MSIX package"):
    Import-Certificate -FilePath artifacts\msix\DirectLLM-TestSign.cer -CertStoreLocation Cert:\LocalMachine\TrustedPeople

-Store builds the package for Partner Center (StoreUpload mode: a .msixupload in the output folder; the SDK still
writes the _Test sideload folder beside it). The Store signs it. Upload the .msixupload.

-Register registers the package layout instead (developer mode, no signature needed) for a local test; remove it
afterwards with: Get-AppxPackage 63575stdlib.DirectLLM | Remove-AppxPackage

The package version is the VersionPrefix of Directory.Build.props with a fourth part 0 (the Store requires it):
the script writes it into Package.appxmanifest for the build and puts the file back afterwards.

The script fails if the package lacks LICENSE, THIRD-PARTY-NOTICES.md or the licenses folder (the license and notice
files of the bundled Microsoft binaries), which Directory.Build.targets adds to the app's output.

The MSIX build writes into the same bin folder as the development build; run `dotnet build -c Release` afterwards
to get the unpackaged build back.

.EXAMPLE
& tools\pack-msix.ps1 -Out artifacts\msix
& tools\pack-msix.ps1 -TestSign
& tools\pack-msix.ps1 -Register
& tools\pack-msix.ps1 -Store -Out artifacts\msix-store
#>
param(
    [string] $Out = (Join-Path $PSScriptRoot '..\artifacts\msix'),
    [string] $CertificateThumbprint,
    [switch] $TestSign,
    [string] $CertificatePassword = 'DirectLLM-test',
    [switch] $Register,
    [switch] $Store
)
$ErrorActionPreference = 'Stop'
$project = Join-Path $PSScriptRoot '..\src\DirectLLM.App\DirectLLM.App.csproj'
$out = [IO.Path]::GetFullPath($Out).TrimEnd('\') + '\'
New-Item -ItemType Directory -Force $out | Out-Null
if ($TestSign -and $CertificateThumbprint) { throw '-TestSign and -CertificateThumbprint exclude each other' }
if ($Store -and ($TestSign -or $CertificateThumbprint -or $Register)) { throw '-Store builds an unsigned upload for Partner Center: no signing, no -Register' }

# The publisher of the package; a signing certificate's subject must equal it.
$manifestPath = Join-Path $PSScriptRoot '..\src\DirectLLM.App\Package.appxmanifest'
$manifestText = [IO.File]::ReadAllText($manifestPath)
$manifest = [xml]$manifestText
$publisher = $manifest.Package.Identity.Publisher
$packageName = $manifest.Package.Identity.Name

# The one version source: Directory.Build.props (major.minor.patch), plus the fourth part 0.
$versionPrefix = (dotnet msbuild $project -getProperty:VersionPrefix).Trim()
if ($LASTEXITCODE -ne 0 -or $versionPrefix -notmatch '^\d+\.\d+\.\d+$') { throw "no VersionPrefix in Directory.Build.props ($versionPrefix)" }
$packageVersion = "$versionPrefix.0"
"package version: $packageVersion"

$publishArgs = @('publish', $project, '-c', 'Release', '-p:WindowsPackageType=MSIX', '-p:GenerateAppxPackageOnBuild=true',
    '-p:AppxBundle=Never', '-p:VersionSuffix=', "-p:UapAppxPackageBuildMode=$(if ($Store) { 'StoreUpload' } else { 'SideloadOnly' })", '-p:AppxSymbolPackageEnabled=false', "-p:AppxPackageDir=$out")
if ($TestSign) {
    $pfx = Join-Path $out 'DirectLLM-TestSign.pfx'
    $cer = Join-Path $out 'DirectLLM-TestSign.cer'
    $password = ConvertTo-SecureString $CertificatePassword -AsPlainText -Force
    if (Test-Path $pfx) {
        # A certificate made for an earlier publisher cannot sign this package: make a new one.
        $old = [Security.Cryptography.X509Certificates.X509Certificate2]::new($cer)
        if ($old.Subject -ne $publisher) { Remove-Item $pfx, $cer; "the test certificate was for $($old.Subject): creating a new one" }
    }
    if (-not (Test-Path $pfx)) {
        # Code signing (1.3.6.1.5.5.7.3.3), not a CA (basic constraints empty), as MSIX signing requires.
        $cert = New-SelfSignedCertificate -Type Custom -Subject $publisher -KeyUsage DigitalSignature `
            -FriendlyName 'DirectLLM test signing' -CertStoreLocation 'Cert:\CurrentUser\My' -NotAfter (Get-Date).AddYears(2) `
            -TextExtension @('2.5.29.37={text}1.3.6.1.5.5.7.3.3', '2.5.29.19={text}')
        try {
            Export-PfxCertificate -Cert $cert -FilePath $pfx -Password $password | Out-Null
            Export-Certificate -Cert $cert -FilePath $cer | Out-Null
        } finally {
            Remove-Item "Cert:\CurrentUser\My\$($cert.Thumbprint)" -DeleteKey
        }
        "created the test certificate $($cert.Thumbprint) ($publisher): $pfx, $cer"
    }
    # Built unsigned and signed with signtool afterwards: the packaging targets' own signing first imports the
    # .pfx into the user's store, which fails for a password-protected key (warnings APPX0105 and APPX0107).
    $publishArgs += '-p:AppxPackageSigningEnabled=false'
} elseif ($CertificateThumbprint) {
    $publishArgs += @('-p:AppxPackageSigningEnabled=true', "-p:PackageCertificateThumbprint=$CertificateThumbprint")
} else {
    $publishArgs += '-p:AppxPackageSigningEnabled=false'
}
$identity = '(<Identity\b[^>]*\bVersion=")[^"]*(")'
if ($manifestText -notmatch $identity) { throw 'no Identity Version in Package.appxmanifest' }
[IO.File]::WriteAllText($manifestPath, ($manifestText -replace $identity, "`${1}$packageVersion`${2}"))
try {
    dotnet @publishArgs
    if ($LASTEXITCODE -ne 0) { throw 'dotnet publish failed' }
} finally {
    [IO.File]::WriteAllText($manifestPath, $manifestText)
}
$msix = Get-ChildItem $out -Recurse -Filter *.msix | Sort-Object LastWriteTime | Select-Object -Last 1
"package: $($msix.FullName) ($([math]::Round($msix.Length / 1MB)) MB)"

# The license and the third-party notices must be in the package (Directory.Build.targets adds them as Content).
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead($msix.FullName)
try {
    $entries = $zip.Entries | ForEach-Object { [Uri]::UnescapeDataString($_.FullName) }
} finally {
    $zip.Dispose()
}
$required = @('LICENSE', 'THIRD-PARTY-NOTICES.md', 'licenses/DirectML-LICENSE.txt', 'licenses/DirectML-NOTICE.txt', 'licenses/dxil-LICENSE.txt',
    'licenses/dxcompiler-LICENSE.txt', 'licenses/WindowsAppSDK-LICENSE.txt', 'licenses/WindowsAppSDK-NOTICE.txt',
    'licenses/WinUI-NOTICE.txt', 'licenses/WebView2-LICENSE.txt', 'licenses/WebView2-NOTICE.txt')
$missing = @($required | Where-Object { $entries -notcontains $_ })
if ($missing) { throw "the package lacks: $($missing -join ', ')" }
"license and notices: $($required.Count) files in the package"
if ($Store) {
    $upload = Get-ChildItem $out -Filter *.msixupload | Sort-Object LastWriteTime | Select-Object -Last 1
    if (-not $upload) { throw 'no .msixupload in the output folder' }
    "upload to Partner Center: $($upload.FullName)"
}
# The icon (assets/app-icon): the logos the manifest names, resolved by the resource index to their scale- and
# targetsize- files, the window icon and the tray glyphs. Every file of the app's Assets folder must be packed.
$assets = @(Get-ChildItem (Join-Path $PSScriptRoot '..\src\DirectLLM.App\Assets') -File | ForEach-Object { "Assets/$($_.Name)" })
$missing = @($assets | Where-Object { $entries -notcontains $_ })
if ($missing) { throw "the package lacks: $($missing -join ', ')" }
if ($entries -notcontains 'resources.pri') { throw 'the package lacks resources.pri' }
"icon: $($assets.Count) files in the package"
if ($TestSign) {
    # signtool from the Windows SDK build tools package the packaging targets restored (the newest version).
    $packages = if ($env:NUGET_PACKAGES) { $env:NUGET_PACKAGES } else { Join-Path $env:USERPROFILE '.nuget\packages' }
    $signtool = Get-ChildItem (Join-Path $packages 'microsoft.windows.sdk.buildtools\*\bin\*\x64\signtool.exe') |
        Sort-Object { [version]$_.Directory.Parent.Name } | Select-Object -Last 1
    if (-not $signtool) { throw 'signtool.exe not found in the NuGet package microsoft.windows.sdk.buildtools' }
    & $signtool.FullName sign /q /fd SHA256 /f $pfx /p $CertificatePassword $msix.FullName
    if ($LASTEXITCODE -ne 0) { throw 'signtool failed' }
    $signature = Get-AuthenticodeSignature $msix.FullName
    # The status is UnknownError until the certificate is trusted: its root (itself) is in no trusted store.
    "signed by $($signature.SignerCertificate.Subject) ($($signature.SignerCertificate.Thumbprint)); status: $($signature.Status)"
    "to install it, trust the certificate once as an administrator, then add the package:"
    "    Import-Certificate -FilePath `"$cer`" -CertStoreLocation Cert:\LocalMachine\TrustedPeople"
    "    Add-AppxPackage `"$($msix.FullName)`""
}

if ($Register) {
    $layout = Join-Path $PSScriptRoot '..\src\DirectLLM.App\bin\Release\net10.0-windows10.0.19041.0\win-x64\AppxManifest.xml'
    Add-AppxPackage -Register (Resolve-Path $layout)
    $pkg = Get-AppxPackage $packageName
    "registered $($pkg.PackageFullName); start it with: explorer shell:AppsFolder\$($pkg.PackageFamilyName)!App"
}
