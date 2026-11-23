// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "llvm/CodeGen/TargetFrameLowering.h"
namespace llvm {
struct Warp32ScratchLayout {
  uint64_t Base, Words, DataWords;
};
Warp32ScratchLayout getWarp32ScratchLayout();
void checkWarp32UserMemory(uint64_t Address);
uint64_t getWarp32SpillAddress(const MachineFunction &, int FrameIndex);
class Warp32FrameLowering : public TargetFrameLowering {
public:
  Warp32FrameLowering() : TargetFrameLowering(StackGrowsDown, Align(128), 0) {}
  void emitPrologue(MachineFunction &, MachineBasicBlock &) const override {}
  void emitEpilogue(MachineFunction &, MachineBasicBlock &) const override {}
  void processFunctionBeforeFrameFinalized(MachineFunction &,
                                           RegScavenger * = nullptr) const override;
protected:
  bool hasFPImpl(const MachineFunction &) const override { return false; }
};
}
