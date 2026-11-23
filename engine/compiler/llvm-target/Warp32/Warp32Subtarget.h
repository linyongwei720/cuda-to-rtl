// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "Warp32FrameLowering.h"
#include "Warp32InstrInfo.h"
#include "Warp32ISelLowering.h"
#include "llvm/CodeGen/SelectionDAGTargetInfo.h"
#include "llvm/CodeGen/TargetSubtargetInfo.h"
#define GET_SUBTARGETINFO_HEADER
#include "Warp32GenSubtargetInfo.inc"
namespace llvm {
class Warp32SelectionDAGInfo : public SelectionDAGTargetInfo {
public:
  bool isTargetMemoryOpcode(unsigned Opcode) const override {
    return Opcode == Warp32ISD::LOAD || Opcode == Warp32ISD::STORE ||
           Opcode == Warp32ISD::LOADR || Opcode == Warp32ISD::STORER ||
           Opcode == Warp32ISD::MASKED_LOAD || Opcode == Warp32ISD::MASKED_STORE ||
           Opcode == Warp32ISD::GLOBAL_LOAD || Opcode == Warp32ISD::GLOBAL_STORE ||
           Opcode == Warp32ISD::SHARED_LOAD || Opcode == Warp32ISD::SHARED_STORE ||
           Opcode == Warp32ISD::GATHER_GLOBAL || Opcode == Warp32ISD::SCATTER_GLOBAL ||
           Opcode == Warp32ISD::GATHER_SHARED || Opcode == Warp32ISD::SCATTER_SHARED ||
           Opcode == Warp32ISD::ATOMIC_ADD_GLOBAL;
  }
};
class Warp32Subtarget : public Warp32GenSubtargetInfo {
  Warp32InstrInfo InstrInfo;
  Warp32FrameLowering FrameLowering;
  Warp32TargetLowering TLInfo;
  Warp32SelectionDAGInfo TSInfo;
public:
  Warp32Subtarget(const Triple &, StringRef, StringRef, const TargetMachine &);
  void ParseSubtargetFeatures(StringRef CPU, StringRef TuneCPU, StringRef FS);
  const Warp32InstrInfo *getInstrInfo() const override { return &InstrInfo; }
  const Warp32RegisterInfo *getRegisterInfo() const override { return &InstrInfo.getRegisterInfo(); }
  const Warp32FrameLowering *getFrameLowering() const override { return &FrameLowering; }
  const Warp32TargetLowering *getTargetLowering() const override { return &TLInfo; }
  const SelectionDAGTargetInfo *getSelectionDAGInfo() const override { return &TSInfo; }
};
}
