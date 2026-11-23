// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32FrameLowering.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ErrorHandling.h"
using namespace llvm;
static cl::opt<uint64_t> ScratchBase("warp32-scratch-base", cl::init(0),
    cl::desc("Warp32 private scratch base in 32-bit words"));
static cl::opt<uint64_t> ScratchWords("warp32-scratch-words", cl::init(0),
    cl::desc("Warp32 private scratch capacity in 32-bit words"));
static cl::opt<uint64_t> DataWords("warp32-data-words", cl::init(0),
    cl::desc("Warp32 RAM word capacity (zero means unspecified if no scratch)"));
Warp32ScratchLayout llvm::getWarp32ScratchLayout() {
  Warp32ScratchLayout L{ScratchBase, ScratchWords, DataWords};
  if(L.DataWords > (1ULL << 32))
    report_fatal_error("Warp32: invalid data RAM capacity", false);
  if(!L.Words) {
    if(L.Base) report_fatal_error("Warp32: scratch base requires nonzero scratch capacity", false);
    return L;
  }
  if(!L.DataWords || L.Base % 32 || L.Words % 32 || L.Base >= L.DataWords ||
     L.Words > L.DataWords-L.Base || L.Base >= (1ULL<<19) ||
     L.Words > (1ULL<<19)-L.Base)
    report_fatal_error("Warp32: scratch must be vector-aligned, within RAM and 19-bit word range", false);
  return L;
}
void llvm::checkWarp32UserMemory(uint64_t Address) {
  auto L=getWarp32ScratchLayout();
  if(L.DataWords && (L.DataWords < 32 || Address > L.DataWords-32))
    report_fatal_error("Warp32: complete vector access exceeds data RAM capacity", false);
  if(L.Words && Address < L.Base+L.Words && L.Base < Address+32)
    report_fatal_error("Warp32: user memory access overlaps compiler-private scratch", false);
}
static unsigned countSlots(const MachineFrameInfo &MFI, int Wanted, unsigned &Ordinal) {
  unsigned Count=0;
  bool Found=false;
  for(int FI=MFI.getObjectIndexBegin(); FI<MFI.getObjectIndexEnd(); ++FI) {
    if(MFI.isDeadObjectIndex(FI)) continue;
    if(FI < 0 || !MFI.isSpillSlotObjectIndex(FI) || MFI.getObjectSize(FI)!=128 ||
       MFI.getObjectAlign(FI)>Align(128))
      report_fatal_error("Warp32: only fixed-size 128-byte vector spill objects are supported", false);
    if(FI==Wanted) { Ordinal=Count; Found=true; }
    ++Count;
  }
  if(Wanted>=0 && !Found)
    report_fatal_error("Warp32: invalid or dead spill frame index", false);
  return Count;
}
static void checkCapacity(unsigned Slots) {
  auto L=getWarp32ScratchLayout();
  if(Slots && !L.Words)
    report_fatal_error("Warp32: scratch is not configured for register spilling", false);
  if(uint64_t(Slots)*32>L.Words)
    report_fatal_error("Warp32: scratch capacity exhausted by vector spill slots", false);
}
void Warp32FrameLowering::processFunctionBeforeFrameFinalized(MachineFunction &MF,
                                                              RegScavenger *) const {
  unsigned Unused=0;
  if(MF.getFrameInfo().hasVarSizedObjects())
    report_fatal_error("Warp32: variable-size frames are unsupported", false);
  checkCapacity(countSlots(MF.getFrameInfo(), -1, Unused));
}
uint64_t llvm::getWarp32SpillAddress(const MachineFunction &MF, int FrameIndex) {
  unsigned Ordinal=0;
  checkCapacity(countSlots(MF.getFrameInfo(), FrameIndex, Ordinal));
  return getWarp32ScratchLayout().Base+uint64_t(Ordinal)*32;
}
