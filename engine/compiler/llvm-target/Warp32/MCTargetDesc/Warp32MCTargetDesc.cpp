// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32MCTargetDesc.h"
#include "Warp32InstPrinter.h"
#include "TargetInfo/Warp32TargetInfo.h"
#include "llvm/MC/MCAsmInfoELF.h"
#include "llvm/MC/MCInstrInfo.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/MC/MCSubtargetInfo.h"
#include "llvm/MC/TargetRegistry.h"
using namespace llvm;
#define GET_INSTRINFO_MC_DESC
#include "Warp32GenInstrInfo.inc"
#define GET_REGINFO_MC_DESC
#include "Warp32GenRegisterInfo.inc"
#define GET_SUBTARGETINFO_MC_DESC
#include "Warp32GenSubtargetInfo.inc"
namespace {
class Warp32MCAsmInfo : public MCAsmInfoELF {
public:
  Warp32MCAsmInfo() {
    CodePointerSize = 4;
    CalleeSaveStackSlotSize = 128;
    CommentString = "#";
    SupportsDebugInformation = false;
  }
};
MCAsmInfo *asmInfo(const MCRegisterInfo &, const Triple &, const MCTargetOptions &) {
  return new Warp32MCAsmInfo();
}
MCInstrInfo *instrInfo() {
  auto *I = new MCInstrInfo(); InitWarp32MCInstrInfo(I); return I;
}
MCRegisterInfo *regInfo(const Triple &) {
  auto *R = new MCRegisterInfo(); InitWarp32MCRegisterInfo(R, 0); return R;
}
MCSubtargetInfo *subtarget(const Triple &T, StringRef CPU, StringRef FS) {
  if(CPU.empty()) CPU = "generic";
  return createWarp32MCSubtargetInfoImpl(T, CPU, CPU, FS);
}
MCInstPrinter *printer(const Triple &, unsigned Variant, const MCAsmInfo &A,
                       const MCInstrInfo &I, const MCRegisterInfo &R) {
  return Variant == 0 ? new Warp32InstPrinter(A, I, R) : nullptr;
}
}
extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeWarp32TargetMC() {
  auto &T = getTheWarp32Target();
  TargetRegistry::RegisterMCAsmInfo(T, asmInfo);
  TargetRegistry::RegisterMCInstrInfo(T, instrInfo);
  TargetRegistry::RegisterMCRegInfo(T, regInfo);
  TargetRegistry::RegisterMCSubtargetInfo(T, subtarget);
  TargetRegistry::RegisterMCInstPrinter(T, printer);
}
