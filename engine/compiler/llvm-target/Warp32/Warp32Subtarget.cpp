// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32Subtarget.h"
using namespace llvm;
#define DEBUG_TYPE "warp32-subtarget"
#define GET_SUBTARGETINFO_TARGET_DESC
#define GET_SUBTARGETINFO_CTOR
#include "Warp32GenSubtargetInfo.inc"
#define GET_INSTRINFO_CTOR_DTOR
#include "Warp32GenInstrInfo.inc"
Warp32InstrInfo::Warp32InstrInfo() : Warp32GenInstrInfo() {}
Warp32Subtarget::Warp32Subtarget(const Triple &TT, StringRef CPU, StringRef FS,
                               const TargetMachine &TM)
    : Warp32GenSubtargetInfo(TT, CPU, CPU, FS), TLInfo(TM, *this) {
  ParseSubtargetFeatures(CPU, CPU, FS);
}
