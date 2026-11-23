// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32TargetMachine.h"
#include "llvm/CodeGen/SelectionDAGISel.h"
#include "llvm/InitializePasses.h"
using namespace llvm;
namespace llvm { void initializeWarp32DAGToDAGISelLegacyPass(PassRegistry &); }
namespace {
class Warp32DAGToDAGISel : public SelectionDAGISel {
public:
  Warp32DAGToDAGISel(Warp32TargetMachine &TM, CodeGenOptLevel OL)
      : SelectionDAGISel(TM, OL) {}
  void Select(SDNode *N) override {
    if(N->isMachineOpcode()) { N->setNodeId(-1); return; }
    if(N->getOpcode()==ISD::BITCAST &&
       (N->getValueType(0)==MVT::v32f32 || N->getOperand(0).getValueType()==MVT::v32f32)) {
      CurDAG->SelectNodeTo(N,TargetOpcode::COPY,N->getValueType(0),N->getOperand(0));return;
    }
    if(N->getOpcode()==Warp32ISD::LANE0) {
      // A folded zero vector is the physical V0 register. Alias its scalar
      // view directly; COPY_TO_REGCLASS expects a virtual-register DAG value
      // and cannot ask InstrEmitter for a VR mapping of a physical register.
      if(auto *R=dyn_cast<RegisterSDNode>(N->getOperand(0))) {
        ReplaceNode(N,CurDAG->getRegister(R->getReg(),MVT::i32).getNode());return;
      }
    }
    if(N->getOpcode()==Warp32ISD::SPLAT) {
      CurDAG->SelectNodeTo(N,TargetOpcode::COPY,MVT::v32i32,N->getOperand(0));return;
    }
    if(N->getOpcode()==ISD::Constant && N->getValueType(0)==MVT::i32) {
      auto V=cast<ConstantSDNode>(N)->getAPIntValue();SDLoc DL(N);
      if(V.isZero()) { ReplaceNode(N,CurDAG->getRegister(Warp32::V0,MVT::i32).getNode());return; }
      auto Movi=[&](APInt Bits) {
        return SDValue(CurDAG->getMachineNode(Warp32::MOVI,DL,MVT::i32,
            CurDAG->getTargetConstant(Bits,DL,MVT::i32)),0);
      };
      SDValue Value;
      if(V.isSignedIntN(25)) Value=Movi(V);
      else {
        Value=Movi(V.ashr(7));
        for(unsigned I=0;I<7;++I) Value=SDValue(CurDAG->getMachineNode(Warp32::ADD,DL,MVT::i32,Value,Value),0);
        APInt Low=V&APInt(32,127);
        if(!Low.isZero()) Value=SDValue(CurDAG->getMachineNode(Warp32::ADD,DL,MVT::i32,Value,Movi(Low)),0);
      }
      ReplaceNode(N,Value.getNode());return;
    }
    SelectCode(N);
  }
#include "Warp32GenDAGISel.inc"
};
class Warp32DAGToDAGISelLegacy : public SelectionDAGISelLegacy {
public:
  static char ID;
  Warp32DAGToDAGISelLegacy(Warp32TargetMachine &TM, CodeGenOptLevel OL)
      : SelectionDAGISelLegacy(ID, std::make_unique<Warp32DAGToDAGISel>(TM, OL)) {}
};
char Warp32DAGToDAGISelLegacy::ID;
}
INITIALIZE_PASS(Warp32DAGToDAGISelLegacy, "warp32-isel",
                "Warp32 DAG-to-DAG instruction selection", false, false)
FunctionPass *llvm::createWarp32ISelDag(Warp32TargetMachine &TM, CodeGenOptLevel OL) {
  return new Warp32DAGToDAGISelLegacy(TM, OL);
}
