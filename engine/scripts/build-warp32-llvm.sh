#!/usr/bin/env bash
set -euo pipefail
project=$(cd -- "$(dirname -- "$0")/.." && pwd)
root=${1:-$HOME/warp32-toolchain/llvm-20.1.8}
jobs=${2:-8}
python3 "$project/tools/apply_llvm_overlay.py" --project "$project" --toolchain-root "$root"
[[ -f "$root/build/CMakeCache.txt" ]] || { echo 'Run setup-toolchain.ps1 first' >&2; exit 1; }
targets=RISCV
if [[ -f "$root/source/.warp32-clang-source-sha256" ]]; then targets="RISCV;X86;NVPTX"; fi
cmake -S "$root/source/llvm" -B "$root/build" \
  -DLLVM_TARGETS_TO_BUILD="$targets" -DLLVM_EXPERIMENTAL_TARGETS_TO_BUILD=Warp32 \
  -DLLVM_PARALLEL_COMPILE_JOBS="$jobs" -DLLVM_PARALLEL_LINK_JOBS=1
cmake --build "$root/build" --parallel "$jobs" --target llc llvm-tblgen FileCheck llvm-config llvm-as not
echo "Warp32 llc ready: $root/build/bin/llc"
