#!/usr/bin/env bash
set -euo pipefail
archive=${1:?Usage: bootstrap-llvm.sh ARCHIVE [TOOLCHAIN_ROOT] [JOBS]}
root=${2:-$HOME/warp32-toolchain/llvm-20.1.8}
jobs=${3:-8}
source_dir="$root/source"
build_dir="$root/build"
expected=a6cbad9b2243b17e87795817cfff2107d113543a12486586f8a055a2bb044963
for tool in cmake ninja g++ gcc python3 tar sha256sum; do
    command -v "$tool" >/dev/null || { echo "Missing required tool: $tool" >&2; exit 1; }
done
printf '%s  %s\n' "$expected" "$archive" | sha256sum -c -
mkdir -p "$root"
if [[ ! -f "$source_dir/.warp32-source-sha256" ]]; then
    if [[ -e "$source_dir" ]]; then
        echo "Unverified source directory exists: $source_dir; use a new root" >&2
        exit 1
    fi
    mkdir -p "$source_dir"
    tar -xzf "$archive" --strip-components=1 --no-same-owner -C "$source_dir" \
        llvm-project-llvmorg-20.1.8/llvm \
        llvm-project-llvmorg-20.1.8/cmake \
        llvm-project-llvmorg-20.1.8/third-party
    printf '%s\n' "$expected" > "$source_dir/.warp32-source-sha256"
fi
[[ $(cat "$source_dir/.warp32-source-sha256") == "$expected" ]] || {
    echo "Source identity mismatch" >&2; exit 1;
}
cmake -S "$source_dir/llvm" -B "$build_dir" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/gcc \
    -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
    '-DCMAKE_C_FLAGS_RELEASE=-O2 -DNDEBUG' '-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG' \
    -DLLVM_ENABLE_ASSERTIONS=ON -DLLVM_TARGETS_TO_BUILD=RISCV \
    -DLLVM_ENABLE_PROJECTS= -DLLVM_INCLUDE_TESTS=ON \
    -DLLVM_INCLUDE_BENCHMARKS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
    -DLLVM_ENABLE_ZLIB=OFF -DLLVM_ENABLE_ZSTD=OFF -DLLVM_ENABLE_LIBXML2=OFF \
    -DLLVM_PARALLEL_COMPILE_JOBS="$jobs" -DLLVM_PARALLEL_LINK_JOBS=1
cmake --build "$build_dir" --parallel "$jobs" \
    --target llvm-tblgen llc FileCheck llvm-config llvm-as
echo "LLVM build ready: $build_dir/bin"
