// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "MCTargetDesc/Warp32MCTargetDesc.h"
#include "llvm/CodeGen/TargetRegisterInfo.h"
#define GET_REGINFO_HEADER
#include "Warp32GenRegisterInfo.inc"
namespace llvm {
class Warp32RegisterInfo : public Warp32GenRegisterInfo {
public:
  Warp32RegisterInfo();
  const MCPhysReg *getCalleeSavedRegs(const MachineFunction *) const override;
  BitVector getReservedRegs(const MachineFunction &) const override;
  Register getFrameRegister(const MachineFunction &) const override;
  bool eliminateFrameIndex(MachineBasicBlock::iterator, int, unsigned,
                           RegScavenger * = nullptr) const override;
};
}
