param([string]$Distribution='Ubuntu-24.04',[string]$ToolchainRoot='',
      [string]$ArchivePath='D:\Toolchains\Warp32\downloads\llvmorg-20.1.8.tar.gz',
      [ValidateRange(1,16)][int]$Jobs=8)
$ErrorActionPreference='Stop'
$project=Split-Path $PSScriptRoot -Parent
if(!$ToolchainRoot) {
    $linuxUserHome=(& wsl.exe -d $Distribution --exec printenv HOME | Out-String).Trim()
    if($LASTEXITCODE -ne 0) {throw 'Cannot locate WSL home'}
    $ToolchainRoot="$linuxUserHome/warp32-toolchain/llvm-20.1.8"
}
$prepare=(& wsl.exe -d $Distribution --exec wslpath -a -u ((Join-Path $PSScriptRoot 'prepare-clang.py').Replace('\','/')) | Out-String).Trim()
$archive=(& wsl.exe -d $Distribution --exec wslpath -a -u ([IO.Path]::GetFullPath($ArchivePath).Replace('\','/')) | Out-String).Trim()
& wsl.exe -d $Distribution --exec python3 $prepare --toolchain-root $ToolchainRoot --archive $archive
if($LASTEXITCODE -ne 0) {throw 'Pinned Clang source preparation failed'}
$linuxProject=(& wsl.exe -d $Distribution --exec wslpath -a -u $project.Replace('\','/') | Out-String).Trim()
& wsl.exe -d $Distribution --exec python3 "$linuxProject/tools/apply_llvm_overlay.py" --project $linuxProject --toolchain-root $ToolchainRoot
if($LASTEXITCODE -ne 0) {throw 'Warp32 overlay preparation failed'}
& wsl.exe -d $Distribution --exec cmake -S "$ToolchainRoot/source/llvm" -B "$ToolchainRoot/build" `
    -DLLVM_ENABLE_PROJECTS=clang '-DLLVM_TARGETS_TO_BUILD=RISCV;X86;NVPTX' -DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD=Warp32 `
    "-DLLVM_PARALLEL_COMPILE_JOBS=$Jobs" -DLLVM_PARALLEL_LINK_JOBS=1
if($LASTEXITCODE -ne 0) {throw 'Clang CMake configuration failed'}
& wsl.exe -d $Distribution --exec cmake --build "$ToolchainRoot/build" --parallel $Jobs --target clang llc
if($LASTEXITCODE -ne 0) {throw 'Clang build failed'}
& wsl.exe -d $Distribution --exec "$ToolchainRoot/build/bin/clang++" --target=x86_64-unknown-linux-gnu --version
if($LASTEXITCODE -ne 0) {throw 'Clang verification failed'}
