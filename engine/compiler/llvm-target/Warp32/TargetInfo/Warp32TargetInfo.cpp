// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32TargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
using namespace llvm;
Target &llvm::getTheWarp32Target() {
  static Target T;
  return T;
}
extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeWarp32TargetInfo() {
  RegisterTarget<Triple::warp32> X(getTheWarp32Target(), "warp32",
                                 "Warp32 32-lane SIMD [experimental]", "Warp32");
}
