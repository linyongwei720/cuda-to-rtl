// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32SIMT.h"
#include "Warp32Subtarget.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/CodeGen/MachineFunctionPass.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/IntrinsicsWarp32.h"
#include "llvm/Support/ErrorHandling.h"
using namespace llvm;
namespace {
void requireSIMT(bool OK, const char *Message) {
  if(!OK) report_fatal_error(Twine("Warp32 structured SIMT: ")+Message,false);
}
unsigned intrinsic(const CallInst *C) {return C->getCalledFunction() ? C->getCalledFunction()->getIntrinsicID() : 0;}
const BranchInst *testBranch(const CallInst *Call) {
  requireSIMT(Call->hasOneUse(),"control result requires one local ne-zero branch");
  auto *Cmp=dyn_cast<ICmpInst>(*Call->user_begin());
  requireSIMT(Cmp && Cmp->getParent()==Call->getParent() && Cmp->hasOneUse() && Cmp->getPredicate()==CmpInst::ICMP_NE,
      "control result requires one local ne-zero branch");
  const Value *Other=Cmp->getOperand(Cmp->getOperand(0)==Call ? 1 : 0);
  auto *Zero=dyn_cast<ConstantInt>(Other);
  auto *Branch=dyn_cast<BranchInst>(*Cmp->user_begin());
  requireSIMT(Zero && Zero->isZero() && Branch && Branch->isConditional() && Branch->getParent()==Call->getParent(),
      "control result requires one local ne-zero branch");
  return Branch;
}
const BasicBlock *unconditionalTarget(const BasicBlock *BB) {
  auto *Branch=dyn_cast<BranchInst>(BB->getTerminator());
  requireSIMT(Branch && Branch->isUnconditional(),"paths and join require unconditional continuations");
  return Branch->getSuccessor(0);
}
bool mergeCondition(const Value *Condition,const Value *Predicate) {
  if(auto *Z=dyn_cast<ZExtInst>(Predicate)) if(Z->getOperand(0)==Condition) return true;
  auto *Cmp=dyn_cast<ICmpInst>(Condition);
  if(!Cmp || Cmp->getPredicate()!=CmpInst::ICMP_NE) return false;
  const Value *Other=Cmp->getOperand(Cmp->getOperand(0)==Predicate ? 1 : 0);
  auto *Zero=dyn_cast<Constant>(Other);
  return (Cmp->getOperand(0)==Predicate || Cmp->getOperand(1)==Predicate) && Zero && Zero->isNullValue();
}
}
bool llvm::isWarp32SIMTPhi(const PHINode &Phi,const Warp32SIMTRegion &R) {
  return Phi.getParent()==R.Else || Phi.getParent()==R.Join;
}
std::optional<Warp32SIMTRegion> llvm::getWarp32SIMTRegion(const Function &F) {
  const CallInst *Split=nullptr,*Else=nullptr,*Join=nullptr;
  for(const BasicBlock &BB:F) for(const Instruction &I:BB) if(auto *C=dyn_cast<CallInst>(&I)) {
    auto Set=[&](const CallInst *&Slot) {requireSIMT(!Slot,"only one finite region is supported in this slice");Slot=C;};
    switch(intrinsic(C)) {
      case Intrinsic::warp32_simt_split:Set(Split);break;
      case Intrinsic::warp32_simt_else:Set(Else);break;
      case Intrinsic::warp32_simt_join:Set(Join);break;
      default:break;
    }
  }
  if(!Split && !Else && !Join) return std::nullopt;
  requireSIMT(Split && Else && Join && F.size()==6,"requires entry/then/else-check/false/join/continuation blocks");
  requireSIMT(F.hasFnAttribute("warp32-simt") && F.getFnAttribute("warp32-simt").getValueAsString()=="simt-v1" &&
      !F.hasFnAttribute("warp32-uniform-loops"),"requires simt-v1 without loop extensions");
  requireSIMT(F.hasFnAttribute(Attribute::OptimizeNone) && F.hasFnAttribute(Attribute::NoInline),
      "initial structured vector-IR slice requires optnone/noinline; optimized path-domain motion is not implemented");
  auto *SB=testBranch(Split);auto *EB=testBranch(Else);
  Warp32SIMTRegion R{Split->getParent(),SB->getSuccessor(0),Else->getParent(),EB->getSuccessor(0),Join->getParent(),nullptr,Split,Else,Join};
  R.Continue=unconditionalTarget(R.Join);
  SmallPtrSet<const BasicBlock *,8> Blocks{R.Header,R.Then,R.Else,R.False,R.Join,R.Continue};
  requireSIMT(Blocks.size()==6 && R.Header==&F.getEntryBlock() && SB->getSuccessor(1)==R.Else && EB->getSuccessor(1)==R.Join &&
      unconditionalTarget(R.Then)==R.Else && unconditionalTarget(R.False)==R.Join && isa<ReturnInst>(R.Continue->getTerminator()),
      "invalid serialized region topology");
  requireSIMT(pred_empty(R.Header) && pred_size(R.Then)==1 && pred_size(R.Else)==2 && pred_size(R.False)==1 && pred_size(R.Join)==2 && pred_size(R.Continue)==1,
      "extra region predecessors or reentry are unsupported");
  auto *SplitCmp=cast<ICmpInst>(*Split->user_begin());auto *ElseCmp=cast<ICmpInst>(*Else->user_begin());
  bool SeenSplit=false;
  for(const Instruction &I:*R.Header) {
    if(&I==Split) SeenSplit=true;
    else if(SeenSplit) requireSIMT(&I==SplitCmp || &I==SB,"split must end its block");
  }
  for(const BasicBlock *BB:{R.Else,R.Join}) for(const Instruction &I:*BB) {
    if(auto *Phi=dyn_cast<PHINode>(&I)) {
      const BasicBlock *Skipped=BB==R.Else ? R.Header : R.Else;
      const BasicBlock *Produced=BB==R.Else ? R.Then : R.False;
      requireSIMT(Phi->getNumIncomingValues()==2 && Phi->getBasicBlockIndex(Skipped)>=0 && Phi->getBasicBlockIndex(Produced)>=0 &&
          isa<UndefValue>(Phi->getIncomingValueForBlock(Skipped)) && !isa<UndefValue>(Phi->getIncomingValueForBlock(Produced)),"skipped-path PHI input must be undef and produced input must be defined");
      for(const User *U:Phi->users()) {
        auto *Select=dyn_cast<SelectInst>(U);
        requireSIMT(Select && Select->getParent()==R.Continue && mergeCondition(Select->getCondition(),Split->getArgOperand(0)) &&
            (BB==R.Else ? Select->getTrueValue()==Phi && Select->getFalseValue()!=Phi : Select->getFalseValue()==Phi && Select->getTrueValue()!=Phi),"undefined path pieces require a matching per-lane SELECT after JOIN");
      }
    } else requireSIMT(&I==(BB==R.Else ? Else : Join) || &I==BB->getTerminator() || (BB==R.Else && &I==ElseCmp),
        "else-check/join anchors cannot contain user payload");
  }
  for(const BasicBlock *BB:{R.Then,R.False}) for(const Instruction &I:*BB) if(auto *C=dyn_cast<CallInst>(&I)) {
    auto *Callee=C->getCalledFunction();
    requireSIMT(!Callee || (intrinsic(C)!=Intrinsic::warp32_barrier && !Callee->getName().starts_with("llvm.warp32.mma")),
        "barrier and matrix operations require a full reconverged warp");
  }
  return R;
}
namespace {
MachineBasicBlock *machineBlock(MachineFunction &MF,const BasicBlock *IR) {
  MachineBasicBlock *Result=nullptr;
  for(auto &BB:MF) if(BB.getBasicBlock()==IR) {requireSIMT(!Result,"ambiguous pre-allocation block mapping");Result=&BB;}
  requireSIMT(Result,"missing pre-allocation region block");return Result;
}
void removeTerminators(MachineBasicBlock &BB) {
  for(auto I=BB.getFirstTerminator();I!=BB.end();) {
    auto &MI=*I++;
    requireSIMT(MI.isDebugInstr() || MI.getOpcode()==Warp32::JMP || MI.getOpcode()==Warp32::BEQ || MI.getOpcode()==Warp32::BNE ||
        MI.getOpcode()==Warp32::SIMT_SPLIT_BRANCH || MI.getOpcode()==Warp32::SIMT_ELSE_BRANCH || MI.getOpcode()==Warp32::SIMT_JOIN_BRANCH,
        "unexpected region terminator");
    MI.eraseFromParent();
  }
}
class Warp32SIMTPrepare : public MachineFunctionPass {
public:
  static char ID;Warp32SIMTPrepare():MachineFunctionPass(ID){}
  StringRef getPassName() const override{return "Warp32 structured SIMT branch preparation";}
  bool runOnMachineFunction(MachineFunction &MF) override {
    auto Region=getWarp32SIMTRegion(MF.getFunction());if(!Region)return false;
    auto &R=*Region;auto &TII=*MF.getSubtarget<Warp32Subtarget>().getInstrInfo();
    auto *H=machineBlock(MF,R.Header),*E=machineBlock(MF,R.Else),*T=machineBlock(MF,R.Then),*F=machineBlock(MF,R.False),*J=machineBlock(MF,R.Join);
    auto Fold=[&](MachineBasicBlock *BB,unsigned Test,unsigned Branch,MachineBasicBlock *Taken,MachineBasicBlock *Fallthrough) {
      MachineInstr *Control=nullptr;
      for(auto &MI:*BB)if(MI.getOpcode()==Test){requireSIMT(!Control,"duplicate machine control test");Control=&MI;}
      requireSIMT(Control,"missing chained machine control test");
      Register Predicate=Test==Warp32::SIMT_SPLIT_TEST ? Control->getOperand(1).getReg() : Register();auto DL=Control->getDebugLoc();
      removeTerminators(*BB);Control->eraseFromParent();
      auto MI=BuildMI(*BB,BB->end(),DL,TII.get(Branch));
      if(Predicate)MI.addReg(Predicate);
      MI.addMBB(Taken).addMBB(Fallthrough);
    };
    Fold(H,Warp32::SIMT_SPLIT_TEST,Warp32::SIMT_SPLIT_BRANCH,E,T);
    Fold(E,Warp32::SIMT_ELSE_TEST,Warp32::SIMT_ELSE_BRANCH,J,F);
    MachineInstr *Join=nullptr;
    for(auto &MI:*J)if(MI.getOpcode()==Warp32::SIMT_JOIN)Join=&MI;
    requireSIMT(Join,"missing chained JOIN marker");auto DL=Join->getDebugLoc();
    removeTerminators(*J);Join->eraseFromParent();
    BuildMI(*J,J->end(),DL,TII.get(Warp32::SIMT_JOIN_BRANCH)).addMBB(machineBlock(MF,R.Continue));
    return true;
  }
};
char Warp32SIMTPrepare::ID;
class Warp32SIMTLayout : public MachineFunctionPass {
public:
  static char ID;Warp32SIMTLayout():MachineFunctionPass(ID){}
  StringRef getPassName() const override{return "Warp32 structured SIMT final layout";}
  bool runOnMachineFunction(MachineFunction &MF) override {
    MachineInstr *Split=nullptr,*Else=nullptr,*Join=nullptr;
    for(auto &BB:MF)for(auto &MI:BB){
      if(MI.getOpcode()==Warp32::SIMT_SPLIT_BRANCH)Split=&MI;
      if(MI.getOpcode()==Warp32::SIMT_ELSE_BRANCH)Else=&MI;
      if(MI.getOpcode()==Warp32::SIMT_JOIN_BRANCH)Join=&MI;
    }
    if(!Split && !Else && !Join)return false;
    requireSIMT(Split && Else && Join,"lost structured machine anchor");
    auto *H=Split->getParent(),*E=Else->getParent(),*J=Join->getParent();
    auto *T=Split->getOperand(2).getMBB(),*F=Else->getOperand(1).getMBB();
    MachineBasicBlock *Continue=Join->getOperand(0).getMBB();
    SmallPtrSet<MachineBasicBlock *,8> Keep{H,T,E,F,J,Continue};SmallVector<MachineBasicBlock *,4> Bridges;
    for(auto &BB:MF)if(!Keep.contains(&BB)) {
      bool Bridge=BB.pred_size()==1 && BB.succ_size()==1 &&
          ((*BB.pred_begin()==H && *BB.succ_begin()==E) || (*BB.pred_begin()==E && *BB.succ_begin()==J));
      requireSIMT(Bridge,"unexpected block after allocation");Bridges.push_back(&BB);
    }
    auto &TII=*MF.getSubtarget<Warp32Subtarget>().getInstrInfo();auto DL=Split->getDebugLoc();Register Predicate=Split->getOperand(0).getReg();
    auto *ElseAnchor=MF.CreateMachineBasicBlock(),*JoinAnchor=MF.CreateMachineBasicBlock();
    MF.push_back(ElseAnchor);MF.push_back(JoinAnchor);
    removeTerminators(*H);BuildMI(*H,H->end(),DL,TII.get(Warp32::SIMT_SPLIT)).addReg(Predicate).addMBB(ElseAnchor);
    removeTerminators(*E);BuildMI(*ElseAnchor,ElseAnchor->end(),DL,TII.get(Warp32::SIMT_ELSE)).addMBB(JoinAnchor);
    // All real edge copies remain in the producing path before these transfers.
    for(auto *BB:{T,F}){removeTerminators(*BB);}
    removeTerminators(*J);BuildMI(*JoinAnchor,JoinAnchor->end(),DL,TII.get(Warp32::SIMT_JOIN));
    for(auto &BB:MF)while(!BB.succ_empty())BB.removeSuccessor(BB.succ_begin());
    H->addSuccessor(T);H->addSuccessor(ElseAnchor);T->addSuccessor(E);E->addSuccessor(ElseAnchor);
    ElseAnchor->addSuccessor(F);ElseAnchor->addSuccessor(JoinAnchor);F->addSuccessor(J);J->addSuccessor(JoinAnchor);JoinAnchor->addSuccessor(Continue);
    for(auto *BB:Bridges)MF.erase(BB);
    MF.splice(MF.begin(),H);T->moveAfter(H);E->moveAfter(T);ElseAnchor->moveAfter(E);F->moveAfter(ElseAnchor);
    J->moveAfter(F);JoinAnchor->moveAfter(J);Continue->moveAfter(JoinAnchor);
    MF.RenumberBlocks();
    // Edge-copy placement changes stale liveness annotations, never allocation.
    for(auto &BB:MF)for(auto &MI:BB)for(auto &MO:MI.operands())if(MO.isReg()){
      if(MO.isUse())MO.setIsKill(false);else if(MO.isDef())MO.setIsDead(false);
    }
    MF.getProperties().reset(MachineFunctionProperties::Property::TracksLiveness);
    return true;
  }
};
char Warp32SIMTLayout::ID;
}
FunctionPass *llvm::createWarp32SIMTPrepare(){return new Warp32SIMTPrepare();}
FunctionPass *llvm::createWarp32SIMTLayout(){return new Warp32SIMTLayout();}
