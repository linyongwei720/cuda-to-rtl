# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
param(
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$ToolchainRoot = '',
    [string]$ArchivePath = '',
    [ValidateRange(1,16)][int]$Jobs = 4
)
$ErrorActionPreference = 'Stop'
$project = Split-Path $PSScriptRoot -Parent
if (!$ToolchainRoot) {
    $linuxUserHome = (& wsl.exe -d $Distribution --exec printenv HOME | Out-String).Trim()
    if ($LASTEXITCODE -ne 0 -or !$linuxUserHome) { throw 'Cannot locate WSL user home' }
    $ToolchainRoot = "$linuxUserHome/cuda-to-rtl-toolchain/llvm-20.1.8"
}
if (!$ArchivePath) { $ArchivePath = Join-Path $project 'downloads/llvmorg-20.1.8.tar.gz' }
$parameters = @{Distribution=$Distribution;ToolchainRoot=$ToolchainRoot;Jobs=$Jobs}
& (Join-Path $project 'engine/scripts/setup-toolchain.ps1') @parameters -ArchivePath $ArchivePath
& (Join-Path $project 'engine/scripts/build-warp32-llvm.ps1') @parameters
& (Join-Path $project 'engine/scripts/build-warp32-cuda.ps1') @parameters -ArchivePath $ArchivePath
Write-Output "Ready. python scripts/lesson.py cuda --toolchain-root $ToolchainRoot"
