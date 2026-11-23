// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32ISelLowering.h"
#include "Warp32Subtarget.h"
#include "llvm/CodeGen/SelectionDAG.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineRegisterInfo.h"
#include "llvm/IR/IntrinsicsWarp32.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
using namespace llvm;
static cl::opt<bool> CompactIndex("warp32-compact-index",cl::init(false),
    cl::desc("Use native shifts for long constant index scaling"));
Warp32TargetLowering::Warp32TargetLowering(const TargetMachine &TM,
                                          const Warp32Subtarget &ST)
    : TargetLowering(TM) {
  // computeRegisterProperties requires an integer legality class. General scalar
  // IR operations are not admitted by the pre-optimization kernel validator.
  addRegisterClass(MVT::i32, &Warp32::VRRegClass);
  addRegisterClass(MVT::v32i32, &Warp32::VRRegClass);
  addRegisterClass(MVT::v32f32, &Warp32::VRRegClass);
  // Internal legality for scalar ConstantFP operands of SPLAT_VECTOR. This is
  // a representation view; the kernel validator still rejects scalar FP IR.
  addRegisterClass(MVT::f32, &Warp32::VRRegClass);
  computeRegisterProperties(ST.getRegisterInfo());
  for(unsigned Op : {ISD::FADD,ISD::FMUL,ISD::FMA,ISD::BITCAST})
    setOperationAction(Op,MVT::v32f32,Legal);
  // DAG combining may reform fadd(x,fneg(y)) into fsub even when the
  // input IR uses only supported primitives. Expand back through exact fneg;
  // declaring FSUB illegal prevents the combiner from recreating it afterward.
  setOperationAction(ISD::FSUB,MVT::v32f32,Expand);
  for(unsigned Op : {ISD::BUILD_VECTOR,ISD::SPLAT_VECTOR,ISD::VSELECT,ISD::FNEG})
    setOperationAction(Op,MVT::v32f32,Custom);
  setOperationAction(ISD::VECTOR_SHUFFLE,MVT::v32f32,Expand);
  setBooleanContents(ZeroOrOneBooleanContent);
  setBooleanVectorContents(ZeroOrNegativeOneBooleanContent);
  setOperationAction(ISD::SETCC, MVT::v32i32, Custom);
  setOperationAction(ISD::VSELECT, MVT::v32i32, Custom);
  setOperationAction(ISD::ADD, MVT::v32i32, Legal);
  setOperationAction(ISD::SUB, MVT::v32i32, Legal);
  setOperationAction(ISD::AND, MVT::v32i32, Legal);
  setOperationAction(ISD::OR, MVT::v32i32, Legal);
  setOperationAction(ISD::XOR, MVT::v32i32, Legal);
  for(unsigned Op : {ISD::MUL,ISD::SHL,ISD::SRL,ISD::SRA})
    setOperationAction(Op,MVT::v32i32,Legal);
  for(unsigned Op : {ISD::ADD,ISD::SUB,ISD::AND,ISD::OR,ISD::XOR,ISD::SRL,ISD::SRA})
    setOperationAction(Op,MVT::i32,Legal);
  setOperationAction(ISD::SHL,MVT::i32,Custom);
  setOperationAction(ISD::MUL,MVT::i32,Custom);
  setOperationAction(ISD::BUILD_VECTOR, MVT::v32i32, Custom);
  setOperationAction(ISD::SPLAT_VECTOR, MVT::v32i32, Custom);
  setOperationAction(ISD::INTRINSIC_WO_CHAIN, MVT::Other, Custom);
  setOperationAction(ISD::INTRINSIC_VOID, MVT::Other, Custom);
  setOperationAction(ISD::INTRINSIC_W_CHAIN, MVT::Other, Custom);
  setOperationAction(ISD::BRCOND, MVT::Other, Expand);
  setOperationAction(ISD::BR_CC, MVT::i32, Custom);
  setOperationAction(ISD::SETCC, MVT::i32, Expand);
  setOperationAction(ISD::VECREDUCE_OR,MVT::i32,Custom);
  setOperationAction(ISD::VECREDUCE_OR,MVT::v32i32,Custom);
  for(unsigned Op : {ISD::VECREDUCE_ADD,ISD::VECREDUCE_XOR}) {
    setOperationAction(Op,MVT::i32,Custom);
    setOperationAction(Op,MVT::v32i32,Custom);
  }
  // Keep sext(mask)->wide OR intact. A default-legal narrow OR lets the
  // pre-legalization combiner move sext after an unsupported i1 reduction.
  setOperationAction(ISD::VECREDUCE_OR,MVT::i1,Expand);
  setOperationAction(ISD::VECREDUCE_OR,MVT::v32i1,Expand);
  setOperationAction(ISD::VECTOR_SHUFFLE, MVT::v32i32, Expand);
}
EVT Warp32TargetLowering::getSetCCResultType(const DataLayout &, LLVMContext &, EVT VT) const {
  return VT.isVector() ? EVT(MVT::v32i32) : EVT(MVT::i32);
}
const char *Warp32TargetLowering::getTargetNodeName(unsigned Opcode) const {
  switch(Opcode) {
    case Warp32ISD::SIMT_SPLIT_TEST: return "Warp32ISD::SIMT_SPLIT_TEST";
    case Warp32ISD::SIMT_ELSE_TEST: return "Warp32ISD::SIMT_ELSE_TEST";
    case Warp32ISD::SIMT_JOIN: return "Warp32ISD::SIMT_JOIN";
    case Warp32ISD::BALLOT: return "Warp32ISD::BALLOT";
    case Warp32ISD::SHUFFLE_IDX: return "Warp32ISD::SHUFFLE_IDX";
    case Warp32ISD::SHUFFLE_FULL: return "Warp32ISD::SHUFFLE_FULL";
    case Warp32ISD::ATOMIC_ADD_GLOBAL: return "Warp32ISD::ATOMIC_ADD_GLOBAL";
    case Warp32ISD::FENCE_DEVICE: return "Warp32ISD::FENCE_DEVICE";
    case Warp32ISD::HALT: return "Warp32ISD::HALT";
    case Warp32ISD::LOAD: return "Warp32ISD::LOAD";
    case Warp32ISD::STORE: return "Warp32ISD::STORE";
    case Warp32ISD::LANE0: return "Warp32ISD::LANE0";
    case Warp32ISD::BEQ: return "Warp32ISD::BEQ";
    case Warp32ISD::BNE: return "Warp32ISD::BNE";
    case Warp32ISD::MOVI: return "Warp32ISD::MOVI";
    case Warp32ISD::LOADR: return "Warp32ISD::LOADR";
    case Warp32ISD::STORER: return "Warp32ISD::STORER";
    case Warp32ISD::CMP: return "Warp32ISD::CMP";
    case Warp32ISD::SELECT: return "Warp32ISD::SELECT";
    case Warp32ISD::LANEID: return "Warp32ISD::LANEID";
    case Warp32ISD::MASKED_LOAD: return "Warp32ISD::MASKED_LOAD";
    case Warp32ISD::MASKED_STORE: return "Warp32ISD::MASKED_STORE";
    case Warp32ISD::CONTEXT: return "Warp32ISD::CONTEXT";
    case Warp32ISD::SPLAT: return "Warp32ISD::SPLAT";
    case Warp32ISD::GLOBAL_LOAD: return "Warp32ISD::GLOBAL_LOAD";
    case Warp32ISD::GLOBAL_STORE: return "Warp32ISD::GLOBAL_STORE";
    case Warp32ISD::SHARED_LOAD: return "Warp32ISD::SHARED_LOAD";
    case Warp32ISD::SHARED_STORE: return "Warp32ISD::SHARED_STORE";
    case Warp32ISD::BARRIER: return "Warp32ISD::BARRIER";
    case Warp32ISD::MMA_LOAD_A: return "Warp32ISD::MMA_LOAD_A";
    case Warp32ISD::MMA_LOAD_B: return "Warp32ISD::MMA_LOAD_B";
    case Warp32ISD::MMA_LOAD_C: return "Warp32ISD::MMA_LOAD_C";
    case Warp32ISD::MMA_ZERO: return "Warp32ISD::MMA_ZERO";
    case Warp32ISD::MMA_S8: return "Warp32ISD::MMA_S8";
    case Warp32ISD::MMA_READ: return "Warp32ISD::MMA_READ";
    case Warp32ISD::INT_MUL: return "Warp32ISD::INT_MUL";
    case Warp32ISD::INT_SHL: return "Warp32ISD::INT_SHL";
    case Warp32ISD::GATHER_GLOBAL: return "Warp32ISD::GATHER_GLOBAL";
    case Warp32ISD::SCATTER_GLOBAL: return "Warp32ISD::SCATTER_GLOBAL";
    case Warp32ISD::GATHER_SHARED: return "Warp32ISD::GATHER_SHARED";
    case Warp32ISD::SCATTER_SHARED: return "Warp32ISD::SCATTER_SHARED";
    default: return nullptr;
  }
}
bool Warp32TargetLowering::getTgtMemIntrinsic(IntrinsicInfo &Info, const CallInst &,
                                             MachineFunction &, unsigned ID) const {
  if(ID==Intrinsic::warp32_atomic_add_global_masked) {
    Info.opc=Warp32ISD::ATOMIC_ADD_GLOBAL;Info.memVT=MVT::v32i32;Info.align=Align(4);
    // Target-specific atomic intrinsic, not a generic LLVM atomicrmw. Unknown
    // address plus volatile read/write MMO prevents unsafe memory motion/CSE.
    Info.flags=MachineMemOperand::MOLoad|MachineMemOperand::MOStore|MachineMemOperand::MOVolatile;
    return true;
  }
  bool LaneGlobal=ID==Intrinsic::warp32_gather_global_masked || ID==Intrinsic::warp32_scatter_global_masked;
  bool LaneShared=ID==Intrinsic::warp32_gather_shared_masked || ID==Intrinsic::warp32_scatter_shared_masked;
  bool LaneLoad=ID==Intrinsic::warp32_gather_global_masked || ID==Intrinsic::warp32_gather_shared_masked;
  bool IsDynamic=ID==Intrinsic::warp32_load_uniform || ID==Intrinsic::warp32_store_uniform;
  bool IsMasked=ID==Intrinsic::warp32_load_masked || ID==Intrinsic::warp32_store_masked;
  bool Global=ID==Intrinsic::warp32_load_global_masked || ID==Intrinsic::warp32_store_global_masked;
  bool Shared=ID==Intrinsic::warp32_load_shared_masked || ID==Intrinsic::warp32_store_shared_masked;
  if(ID != Intrinsic::warp32_load && ID != Intrinsic::warp32_store && !IsDynamic && !IsMasked && !Global && !Shared && !LaneGlobal && !LaneShared) return false;
  bool IsLoad = LaneLoad || ID == Intrinsic::warp32_load || ID==Intrinsic::warp32_load_uniform || ID==Intrinsic::warp32_load_masked || ID==Intrinsic::warp32_load_global_masked || ID==Intrinsic::warp32_load_shared_masked;
  Info.opc = LaneShared ? (IsLoad ? Warp32ISD::GATHER_SHARED : Warp32ISD::SCATTER_SHARED) :
             LaneGlobal ? (IsLoad ? Warp32ISD::GATHER_GLOBAL : Warp32ISD::SCATTER_GLOBAL) :
             Shared ? (IsLoad ? Warp32ISD::SHARED_LOAD : Warp32ISD::SHARED_STORE) :
             Global ? (IsLoad ? Warp32ISD::GLOBAL_LOAD : Warp32ISD::GLOBAL_STORE) :
             IsMasked ? (IsLoad ? Warp32ISD::MASKED_LOAD : Warp32ISD::MASKED_STORE) :
             IsDynamic ? (IsLoad ? Warp32ISD::LOADR : Warp32ISD::STORER) :
                        (IsLoad ? Warp32ISD::LOAD : Warp32ISD::STORE);
  Info.memVT = MVT::v32i32;
  Info.align = Align(4); // Arbitrary word base is legal, not only 128-byte alignment.
  Info.flags = IsLoad ? MachineMemOperand::MOLoad : MachineMemOperand::MOStore;
  // Null ptrVal deliberately aliases unknown global RAM. Size is 128 bytes.
  return true;
}
SDValue Warp32TargetLowering::LowerOperation(SDValue Op, SelectionDAG &DAG) const {
  SDLoc DL(Op);
  if(Op.getOpcode()==ISD::VECREDUCE_ADD || Op.getOpcode()==ISD::VECREDUCE_XOR) {
    // ABI validation proves full physical P/L, v32i32 and explicit mode here.
    // XOR partners stay in0..31; no shuffle fault or hidden mask dependency is
    // possible. Five butterfly stages leave the reduction in every lane.
    SDValue Value=Op.getOperand(0),Lane=DAG.getNode(Warp32ISD::LANEID,DL,MVT::v32i32);
    for(unsigned Step : {1u,2u,4u,8u,16u}) {
      SDValue Index=DAG.getNode(ISD::XOR,DL,MVT::v32i32,Lane,DAG.getConstant(APInt(32,Step),DL,MVT::v32i32));
      SDValue Peer=DAG.getNode(Warp32ISD::SHUFFLE_FULL,DL,MVT::v32i32,Value,Index);
      Value=DAG.getNode(Op.getOpcode()==ISD::VECREDUCE_ADD ? ISD::ADD : ISD::XOR,DL,MVT::v32i32,Value,Peer);
    }
    return DAG.getNode(Warp32ISD::LANE0,DL,MVT::i32,Value);
  }
  if(Op.getOpcode()==ISD::VECREDUCE_OR) {
    // The validator admits only0/-1 predicates and proves full P/L here.
    // Their bitwise OR is exactly0/-1, never the raw ballot bitmap.
    SDValue Ballot=DAG.getNode(Warp32ISD::BALLOT,DL,MVT::v32i32,Op.getOperand(0));
    SDValue Result=DAG.getNode(Warp32ISD::CMP,DL,MVT::v32i32,Ballot,
        DAG.getRegister(Warp32::V0,MVT::v32i32),DAG.getTargetConstant(1,DL,MVT::i32));
    return DAG.getNode(Warp32ISD::LANE0,DL,MVT::i32,Result);
  }
  if(Op.getOpcode()==ISD::FNEG) {
    SDValue Bits=DAG.getBitcast(MVT::v32i32,Op.getOperand(0));
    return DAG.getBitcast(MVT::v32f32,DAG.getNode(ISD::XOR,DL,MVT::v32i32,Bits,
        DAG.getConstant(APInt(32,0x80000000),DL,MVT::v32i32)));
  }
  if((Op.getOpcode()==ISD::BUILD_VECTOR || Op.getOpcode()==ISD::SPLAT_VECTOR) && Op.getValueType()==MVT::v32f32) {
    SDValue Splat=Op.getOpcode()==ISD::BUILD_VECTOR ? cast<BuildVectorSDNode>(Op.getNode())->getSplatValue() : Op.getOperand(0);
    auto *C=dyn_cast_or_null<ConstantFPSDNode>(Splat.getNode());
    if(!C) report_fatal_error("Warp32: floating constants must be uniform and defined",false);
    return DAG.getBitcast(MVT::v32f32,DAG.getConstant(C->getValueAPF().bitcastToAPInt(),DL,MVT::v32i32));
  }
  if(Op.getOpcode()==ISD::INTRINSIC_VOID || Op.getOpcode()==ISD::INTRINSIC_W_CHAIN) {
    unsigned ID=Op.getConstantOperandVal(1);
    if(ID==Intrinsic::warp32_shuffle_idx_i32 || ID==Intrinsic::warp32_shuffle_idx_f32) {
      bool Floating=ID==Intrinsic::warp32_shuffle_idx_f32;
      SDValue Source=Floating ? DAG.getBitcast(MVT::v32i32,Op.getOperand(2)) : Op.getOperand(2);
      SDValue Result=DAG.getNode(Warp32ISD::SHUFFLE_IDX,DL,DAG.getVTList(MVT::v32i32,MVT::Other),
                                Op.getOperand(0),Source,Op.getOperand(3));
      if(!Floating)return Result;
      return DAG.getMergeValues({DAG.getBitcast(MVT::v32f32,Result),Result.getValue(1)},DL);
    }
    if(ID==Intrinsic::warp32_simt_split)
      return DAG.getNode(Warp32ISD::SIMT_SPLIT_TEST,DL,Op->getVTList(),Op.getOperand(0),Op.getOperand(2));
    if(ID==Intrinsic::warp32_simt_else || ID==Intrinsic::warp32_simt_join)
      return DAG.getNode(ID==Intrinsic::warp32_simt_else ? Warp32ISD::SIMT_ELSE_TEST : Warp32ISD::SIMT_JOIN,DL,Op->getVTList(),Op.getOperand(0));
    unsigned Node;
    if(ID==Intrinsic::warp32_fence_device)
      return DAG.getNode(Warp32ISD::FENCE_DEVICE,DL,Op->getVTList(),Op.getOperand(0));
    switch(Op.getConstantOperandVal(1)) {
      case Intrinsic::warp32_barrier: Node=Warp32ISD::BARRIER; break;
      case Intrinsic::warp32_mma_load_a: Node=Warp32ISD::MMA_LOAD_A; break;
      case Intrinsic::warp32_mma_load_b: Node=Warp32ISD::MMA_LOAD_B; break;
      case Intrinsic::warp32_mma_load_c: Node=Warp32ISD::MMA_LOAD_C; break;
      case Intrinsic::warp32_mma_zero: Node=Warp32ISD::MMA_ZERO; break;
      case Intrinsic::warp32_mma_s8: Node=Warp32ISD::MMA_S8; break;
      case Intrinsic::warp32_mma_read: Node=Warp32ISD::MMA_READ; break;
      default: report_fatal_error("Warp32: unsupported chained intrinsic",false);
    }
    SmallVector<SDValue,3> Operands{Op.getOperand(0)};
    bool Load=Node==Warp32ISD::MMA_LOAD_A || Node==Warp32ISD::MMA_LOAD_B || Node==Warp32ISD::MMA_LOAD_C;
    if(Load) Operands.push_back(Op.getOperand(2));
    if(Load || Node==Warp32ISD::MMA_READ) {
      auto *Chunk=dyn_cast<ConstantSDNode>(Op.getOperand(Load ? 3 : 2));
      if(!Chunk || Chunk->getZExtValue()>(Node==Warp32ISD::MMA_LOAD_B ? 1u : 3u))
        report_fatal_error("Warp32: matrix chunk is outside the tile",false);
      Operands.push_back(DAG.getTargetConstant(Chunk->getZExtValue(),DL,MVT::i32));
    }
    return DAG.getNode(Node,DL,Op->getVTList(),Operands);
  }
  if(Op.getOpcode()==ISD::SHL || Op.getOpcode()==ISD::MUL) {
    auto BlockDim=[](SDValue V) {
      return (V.getOpcode()==Warp32ISD::CONTEXT && V.getConstantOperandVal(0)==10) ||
             (V.getOpcode()==ISD::INTRINSIC_WO_CHAIN && V.getConstantOperandVal(0)==Intrinsic::warp32_blockdim);
    };
    // Keep old index expansion and machine images; general operands use v1.9.
    if(Op.getOpcode()==ISD::MUL && (BlockDim(Op.getOperand(0)) || BlockDim(Op.getOperand(1)))) {
      SDValue V=BlockDim(Op.getOperand(0)) ? Op.getOperand(1) : Op.getOperand(0);
      bool Cooperative=DAG.getMachineFunction().getFunction().getFnAttribute("warp32-kernel").getValueAsString()=="v3";
      if(CompactIndex)
        return DAG.getNode(Warp32ISD::INT_SHL,DL,MVT::i32,V,DAG.getConstant(Cooperative ? 6 : 5,DL,MVT::i32));
      for(unsigned I=0;I<(Cooperative ? 6u : 5u);++I) V=DAG.getNode(ISD::ADD,DL,MVT::i32,V,V);
      return V;
    }
    auto *C=dyn_cast<ConstantSDNode>(Op.getOperand(1));
    if(!C || (Op.getOpcode()==ISD::MUL && !C->getAPIntValue().isPowerOf2()))
      return DAG.getNode(Op.getOpcode()==ISD::MUL ? Warp32ISD::INT_MUL : Warp32ISD::INT_SHL,
                         DL,MVT::i32,Op.getOperand(0),Op.getOperand(1));
    unsigned Shift=Op.getOpcode()==ISD::SHL ? C->getZExtValue() : C->getAPIntValue().exactLogBase2();
    if(Shift>=32) report_fatal_error("Warp32: constant shift count must be0..31",false);
    SDValue V=Op.getOperand(0);
    if(CompactIndex && Shift>2)
      return DAG.getNode(Warp32ISD::INT_SHL,DL,MVT::i32,V,DAG.getConstant(Shift,DL,MVT::i32));
    for(unsigned I=0;I<Shift;++I) V=DAG.getNode(ISD::ADD,DL,MVT::i32,V,V);
    return V;
  }
  if(Op.getOpcode()==ISD::INTRINSIC_WO_CHAIN) {
    unsigned ID=Op.getConstantOperandVal(0);
    unsigned Selector=ID==Intrinsic::warp32_blockid ? 8 : ID==Intrinsic::warp32_griddim ? 9 : ID==Intrinsic::warp32_warpid ? 11 : 10;
    if(ID==Intrinsic::warp32_blockid || ID==Intrinsic::warp32_griddim || ID==Intrinsic::warp32_blockdim || ID==Intrinsic::warp32_warpid)
      return DAG.getNode(Warp32ISD::CONTEXT,DL,MVT::i32,DAG.getTargetConstant(Selector,DL,MVT::i32));
    if(ID==Intrinsic::warp32_splat)
      return DAG.getNode(Warp32ISD::SPLAT,DL,MVT::v32i32,Op.getOperand(1));
  }
  if(Op.getOpcode()==ISD::INTRINSIC_WO_CHAIN &&
     Op.getConstantOperandVal(0)==Intrinsic::warp32_laneid)
    return DAG.getNode(Warp32ISD::LANEID, DL, MVT::v32i32);
  if(Op.getOpcode()==ISD::SETCC && Op.getOperand(0).getValueType()==MVT::v32i32) {
    unsigned Condition;
    switch(cast<CondCodeSDNode>(Op.getOperand(2))->get()) {
      case ISD::SETEQ: Condition=0; break;
      case ISD::SETNE: Condition=1; break;
      case ISD::SETLT: Condition=2; break;
      case ISD::SETLE: Condition=3; break;
      case ISD::SETGT: Condition=4; break;
      case ISD::SETGE: Condition=5; break;
      case ISD::SETULT: Condition=6; break;
      case ISD::SETULE: Condition=7; break;
      case ISD::SETUGT: Condition=8; break;
      case ISD::SETUGE: Condition=9; break;
      default: report_fatal_error("Warp32: unsupported vector integer predicate", false);
    }
    return DAG.getNode(Warp32ISD::CMP, DL, MVT::v32i32, Op.getOperand(0), Op.getOperand(1),
                       DAG.getTargetConstant(Condition, DL, MVT::i32));
  }
  if(Op.getOpcode()==ISD::VSELECT) {
    bool Floating=Op.getValueType()==MVT::v32f32;
    SDValue A=Floating ? DAG.getBitcast(MVT::v32i32,Op.getOperand(1)) : Op.getOperand(1);
    SDValue B=Floating ? DAG.getBitcast(MVT::v32i32,Op.getOperand(2)) : Op.getOperand(2);
    SDValue Result=DAG.getNode(Warp32ISD::SELECT,DL,MVT::v32i32,Op.getOperand(0),A,B);
    return Floating ? DAG.getBitcast(MVT::v32f32,Result) : Result;
  }
  if(Op.getOpcode()==ISD::INTRINSIC_WO_CHAIN &&
     Op.getConstantOperandVal(0)==Intrinsic::warp32_lane0)
    return DAG.getNode(Warp32ISD::LANE0, DL, MVT::i32, Op.getOperand(1));
  if(Op.getOpcode()==ISD::BR_CC) {
    auto CC=cast<CondCodeSDNode>(Op.getOperand(1))->get();
    if(CC!=ISD::SETEQ && CC!=ISD::SETNE)
      report_fatal_error("Warp32: only uniform eq/ne branches are supported", false);
    auto LHS=Op.getOperand(2), RHS=Op.getOperand(3);
    auto Zero=[&](SDValue V) {
      if(auto *C=dyn_cast<ConstantSDNode>(V)) {
        if(!C->isZero())
          report_fatal_error("Warp32: scalar branch constants must be zero", false);
        return DAG.getRegister(Warp32::V0, MVT::i32);
      }
      return V;
    };
    return DAG.getNode(CC==ISD::SETEQ ? Warp32ISD::BEQ : Warp32ISD::BNE,
        DL, MVT::Other, Op.getOperand(0), Zero(LHS), Zero(RHS), Op.getOperand(4));
  }
  if(Op.getOpcode()==ISD::BUILD_VECTOR || Op.getOpcode()==ISD::SPLAT_VECTOR) {
    SDValue Splat=Op.getOpcode()==ISD::BUILD_VECTOR ?
        cast<BuildVectorSDNode>(Op.getNode())->getSplatValue() : Op.getOperand(0);
    if(auto *C=dyn_cast_or_null<ConstantSDNode>(Splat.getNode())) {
      APInt Value=C->getAPIntValue().sextOrTrunc(32);
      if(Value.isZero()) return DAG.getRegister(Warp32::V0, MVT::v32i32);
      auto Movi=[&](const APInt &Bits) {
        return DAG.getNode(Warp32ISD::MOVI, DL, MVT::v32i32,
            DAG.getTargetConstant(Bits, DL, MVT::i32));
      };
      if(Value.isSignedIntN(25)) return Movi(Value);
      // Any 32-bit splat: signed upper 25 bits, seven doublings, low 7 bits.
      // These are explicit ADDs, so no new shift/logic ISA operation is needed.
      SDValue Result=Movi(Value.ashr(7));
      for(unsigned I=0; I<7; ++I)
        Result=DAG.getNode(ISD::ADD, DL, MVT::v32i32, Result, Result);
      APInt Low=Value & APInt(32, 127);
      if(!Low.isZero()) Result=DAG.getNode(ISD::ADD, DL, MVT::v32i32, Result, Movi(Low));
      return Result;
    }
  }
  Op.getNode()->print(errs(),&DAG);errs()<<"\n";
  report_fatal_error("Warp32: unsupported generated DAG operation or nonuniform vector constant", false);
}
SDValue Warp32TargetLowering::LowerFormalArguments(
    SDValue Chain, CallingConv::ID CC, bool VarArg,
    const SmallVectorImpl<ISD::InputArg> &Ins, const SDLoc &DL, SelectionDAG &DAG,
    SmallVectorImpl<SDValue> &InVals) const {
  if(CC != CallingConv::C || VarArg || Ins.size()>8)
    report_fatal_error("Warp32: invalid kernel arguments", false);
  for(unsigned I=0;I<Ins.size();++I) {
    if(Ins[I].VT!=MVT::i32) report_fatal_error("Warp32: argument must be i32 or 32-bit device pointer",false);
    InVals.push_back(DAG.getNode(Warp32ISD::CONTEXT,DL,MVT::i32,DAG.getTargetConstant(I,DL,MVT::i32)));
  }
  DAG.getMachineFunction().getRegInfo().addLiveIn(Warp32::V0);
  return Chain;
}
SDValue Warp32TargetLowering::LowerReturn(
    SDValue Chain, CallingConv::ID CC, bool VarArg,
    const SmallVectorImpl<ISD::OutputArg> &Outs,
    const SmallVectorImpl<SDValue> &OutVals, const SDLoc &DL, SelectionDAG &DAG) const {
  if(CC != CallingConv::C || VarArg || !Outs.empty() || !OutVals.empty())
    report_fatal_error("Warp32: kernel return must be void", false);
  return DAG.getNode(Warp32ISD::HALT, DL, MVT::Other, Chain);
}
