// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "llvm/CodeGen/TargetLowering.h"
namespace llvm {
class Warp32Subtarget;
namespace Warp32ISD {
enum NodeType : unsigned {
  HALT = ISD::BUILTIN_OP_END, LOAD, STORE, LANE0, BEQ, BNE, MOVI, LOADR, STORER, CMP, SELECT,
  LANEID, MASKED_LOAD, MASKED_STORE, CONTEXT, SPLAT, GLOBAL_LOAD, GLOBAL_STORE,
  SHARED_LOAD, SHARED_STORE, BARRIER,
  MMA_LOAD_A, MMA_LOAD_B, MMA_LOAD_C, MMA_ZERO, MMA_S8, MMA_READ, INT_MUL, INT_SHL, GATHER_GLOBAL, SCATTER_GLOBAL, GATHER_SHARED, SCATTER_SHARED,
  SIMT_SPLIT_TEST, SIMT_ELSE_TEST, SIMT_JOIN, BALLOT, ATOMIC_ADD_GLOBAL, FENCE_DEVICE, SHUFFLE_IDX, SHUFFLE_FULL
};
}
class Warp32TargetLowering : public TargetLowering {
public:
  Warp32TargetLowering(const TargetMachine &, const Warp32Subtarget &);
  const char *getTargetNodeName(unsigned) const override;
  EVT getSetCCResultType(const DataLayout &, LLVMContext &, EVT) const override;
  bool getTgtMemIntrinsic(IntrinsicInfo &, const CallInst &, MachineFunction &,
                          unsigned) const override;
  SDValue LowerOperation(SDValue, SelectionDAG &) const override;
  SDValue LowerFormalArguments(SDValue, CallingConv::ID, bool,
      const SmallVectorImpl<ISD::InputArg> &, const SDLoc &, SelectionDAG &,
      SmallVectorImpl<SDValue> &) const override;
  SDValue LowerReturn(SDValue, CallingConv::ID, bool,
      const SmallVectorImpl<ISD::OutputArg> &, const SmallVectorImpl<SDValue> &,
      const SDLoc &, SelectionDAG &) const override;
};
}
