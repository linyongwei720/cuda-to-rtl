param(
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$ToolchainRoot = '',
    [ValidateRange(1, 16)][int]$Jobs = 8
)
$ErrorActionPreference = 'Stop'
$script = (& wsl.exe -d $Distribution --exec wslpath -a -u ((Join-Path $PSScriptRoot 'build-warp32-llvm.sh').Replace('\','/')) | Out-String).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot map Warp32 build script into WSL' }
if (!$ToolchainRoot) {
    $linuxHome = (& wsl.exe -d $Distribution --exec printenv HOME | Out-String).Trim()
    if ($LASTEXITCODE -ne 0) { throw 'Cannot determine WSL home directory' }
    $ToolchainRoot = "$linuxHome/warp32-toolchain/llvm-20.1.8"
}
& wsl.exe -d $Distribution --exec bash $script $ToolchainRoot $Jobs
if ($LASTEXITCODE -ne 0) { throw 'Warp32 LLVM configure/build failed' }
