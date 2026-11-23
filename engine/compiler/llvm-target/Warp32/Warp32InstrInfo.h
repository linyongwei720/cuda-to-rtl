// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "Warp32RegisterInfo.h"
#include "llvm/CodeGen/TargetInstrInfo.h"
#define GET_INSTRINFO_HEADER
#include "Warp32GenInstrInfo.inc"
namespace llvm {
class Warp32InstrInfo : public Warp32GenInstrInfo {
  Warp32RegisterInfo RI;
public:
  Warp32InstrInfo();
  bool expandPostRAPseudo(MachineInstr &) const override;
  const Warp32RegisterInfo &getRegisterInfo() const { return RI; }
  bool analyzeBranch(MachineBasicBlock &, MachineBasicBlock *&, MachineBasicBlock *&,
      SmallVectorImpl<MachineOperand> &, bool = false) const override;
  unsigned removeBranch(MachineBasicBlock &, int * = nullptr) const override;
  unsigned insertBranch(MachineBasicBlock &, MachineBasicBlock *, MachineBasicBlock *,
      ArrayRef<MachineOperand>, const DebugLoc &, int * = nullptr) const override;
  bool reverseBranchCondition(SmallVectorImpl<MachineOperand> &) const override;
  void copyPhysReg(MachineBasicBlock &, MachineBasicBlock::iterator, const DebugLoc &,
                   MCRegister, MCRegister, bool, bool = false, bool = false) const override;
  void storeRegToStackSlot(MachineBasicBlock &, MachineBasicBlock::iterator, Register,
      bool, int, const TargetRegisterClass *, const TargetRegisterInfo *, Register,
      MachineInstr::MIFlag = MachineInstr::NoFlags) const override;
  void loadRegFromStackSlot(MachineBasicBlock &, MachineBasicBlock::iterator, Register,
      int, const TargetRegisterClass *, const TargetRegisterInfo *, Register,
      MachineInstr::MIFlag = MachineInstr::NoFlags) const override;
};
}
