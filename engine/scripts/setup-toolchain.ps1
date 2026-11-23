param(
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$ToolchainRoot = '',
    [string]$ArchivePath = 'D:\Toolchains\Warp32\downloads\llvmorg-20.1.8.tar.gz',
    [ValidateRange(1, 16)][int]$Jobs = 8
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path $PSScriptRoot -Parent
$lock = Get-Content (Join-Path $projectRoot 'compiler/toolchain.lock.json') -Raw | ConvertFrom-Json
if (!$ToolchainRoot) {
    $linuxHome = (& wsl.exe -d $Distribution --exec printenv HOME | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or !$linuxHome) { throw 'Cannot locate WSL user home' }
    $ToolchainRoot = "$linuxHome/warp32-toolchain/llvm-$($lock.llvm_version)"
}
$ArchivePath = [IO.Path]::GetFullPath($ArchivePath)
New-Item -ItemType Directory -Force (Split-Path $ArchivePath -Parent) | Out-Null
if (!(Test-Path -LiteralPath $ArchivePath)) {
    & curl.exe --fail --location --connect-timeout 20 --max-time 600 --retry 2 `
        --output $ArchivePath $lock.source_url
    if ($LASTEXITCODE -ne 0) { throw "LLVM archive download failed: $ArchivePath" }
}
$actualHash = (Get-FileHash -LiteralPath $ArchivePath -Algorithm SHA256).Hash.ToLowerInvariant()
if ($actualHash -ne $lock.source_sha256) { throw "LLVM archive SHA256 mismatch: $ArchivePath" }
$bootstrap = (& wsl.exe -d $Distribution --exec wslpath -a -u ((Join-Path $PSScriptRoot 'bootstrap-llvm.sh').Replace('\', '/')) | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot map bootstrap script into WSL' }
$archive = (& wsl.exe -d $Distribution --exec wslpath -a -u $ArchivePath.Replace('\', '/') | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot map LLVM archive into WSL' }
& wsl.exe -d $Distribution --exec bash $bootstrap $archive $ToolchainRoot $Jobs
if ($LASTEXITCODE -ne 0) { throw 'LLVM configure/build failed; rerun after resolving the reported error' }
& (Join-Path $PSScriptRoot 'check-toolchain.ps1') -Distribution $Distribution -ToolchainRoot $ToolchainRoot
