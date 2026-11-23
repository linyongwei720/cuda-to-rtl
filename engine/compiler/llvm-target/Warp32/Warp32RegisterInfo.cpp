// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32RegisterInfo.h"
#include "Warp32FrameLowering.h"
#include "Warp32Subtarget.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/Support/ErrorHandling.h"
using namespace llvm;
#define GET_REGINFO_TARGET_DESC
#include "Warp32GenRegisterInfo.inc"
Warp32RegisterInfo::Warp32RegisterInfo() : Warp32GenRegisterInfo(0) {}
const MCPhysReg *Warp32RegisterInfo::getCalleeSavedRegs(const MachineFunction *) const {
  static const MCPhysReg Empty[] = {0};
  return Empty;
}
BitVector Warp32RegisterInfo::getReservedRegs(const MachineFunction &) const {
  BitVector Reserved(getNumRegs());
  Reserved.set(Warp32::V0);
  return Reserved;
}
Register Warp32RegisterInfo::getFrameRegister(const MachineFunction &) const {
  return Warp32::V0; // Placeholder only: static scratch never uses a base register.
}
bool Warp32RegisterInfo::eliminateFrameIndex(MachineBasicBlock::iterator I, int SPAdj,
                                            unsigned Operand, RegScavenger *) const {
  MachineInstr &MI=*I;
  if(SPAdj || !((MI.getOpcode()==Warp32::LOAD && Operand==1) ||
                (MI.getOpcode()==Warp32::STORE && Operand==0)))
    report_fatal_error("Warp32: unsupported frame-index instruction", false);
  auto &MO=MI.getOperand(Operand);
  uint64_t Address=getWarp32SpillAddress(*MI.getParent()->getParent(), MO.getIndex());
  MO.ChangeToImmediate(Address); // Absolute WORD address, not LLVM's byte stack offset.
  return false;
}
