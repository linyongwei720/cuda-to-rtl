// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32TargetMachine.h"
#include "Warp32SIMT.h"
#include "TargetInfo/Warp32TargetInfo.h"
#include "llvm/CodeGen/TargetLoweringObjectFileImpl.h"
#include "llvm/CodeGen/TargetPassConfig.h"
#include "llvm/IR/Instructions.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IR/Constants.h"
#include "llvm/IR/IntrinsicsWarp32.h"
#include "llvm/Support/ModRef.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Pass.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Analysis/TargetTransformInfoImpl.h"
#include "llvm/IR/IntrinsicInst.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/ADT/SmallPtrSet.h"
using namespace llvm;
namespace llvm { void initializeWarp32DAGToDAGISelLegacyPass(PassRegistry &); }
namespace {
cl::opt<std::string> ABIReport("warp32-abi-report",cl::desc("Write the validated Warp32 kernel ABI signature"),cl::init(""));
cl::opt<std::string> StructuredRegAlloc("warp32-structured-regalloc",cl::desc("Conservative serialized SIMT register allocation contract"),cl::init("none"));
bool isDevicePointer(Type *T) {
  auto *P=dyn_cast<PointerType>(T);return P && P->getAddressSpace()==1;
}
bool isSharedPointer(Type *T) {
  auto *P=dyn_cast<PointerType>(T);return P && P->getAddressSpace()==3;
}
bool isUniformImpl(const Value *V, bool AllowPhi, SmallPtrSetImpl<const Value *> &Active) {
  if(isa<ConstantPointerNull>(V) && isSharedPointer(V->getType())) return true;
  if(isa<ConstantInt>(V)) return V->getType()->isIntegerTy(32);
  if(isa<Argument>(V)) return V->getType()->isIntegerTy(32) || isDevicePointer(V->getType());
  if(!Active.insert(V).second) return AllowPhi;
  // Coinductive cycle check: every external seed must be a uniform parameter,
  // constant or context value. Lane0, memory, undef/poison and other calls fail.
  // With shared control flow, closed PHI/arithmetic cycles preserve broadcasts.
  bool Result=[&]() {
  if(auto *G=dyn_cast<GetElementPtrInst>(V)) {
    return (isDevicePointer(G->getType()) || isSharedPointer(G->getType())) && isUniformImpl(G->getPointerOperand(),AllowPhi,Active) &&
           G->getNumIndices()==1 && isUniformImpl(G->getOperand(1),AllowPhi,Active);
  }
  if(auto *C=dyn_cast<PtrToIntInst>(V))
    return C->getType()->isIntegerTy(32) && isDevicePointer(C->getOperand(0)->getType()) &&
        isUniformImpl(C->getOperand(0),AllowPhi,Active);
  if(auto *B=dyn_cast<BinaryOperator>(V)) return B->getType()->isIntegerTy(32) &&
      isUniformImpl(B->getOperand(0),AllowPhi,Active) && isUniformImpl(B->getOperand(1),AllowPhi,Active);
  if(auto *P=dyn_cast<PHINode>(V)) {
    if(!AllowPhi || !P->getType()->isIntegerTy(32)) return false;
    for(const Value *I:P->incoming_values()) if(!isUniformImpl(I,AllowPhi,Active)) return false;
    return true;
  }
  if(auto *C=dyn_cast<CallInst>(V)) if(C->getCalledFunction()) {
    unsigned ID=C->getCalledFunction()->getIntrinsicID();
    return ID==Intrinsic::warp32_blockid || ID==Intrinsic::warp32_griddim || ID==Intrinsic::warp32_blockdim || ID==Intrinsic::warp32_warpid ||
        ((ID==Intrinsic::vector_reduce_add || ID==Intrinsic::vector_reduce_xor) && C->getFunction()->hasFnAttribute("warp32-int-reduction")) ||
        (ID==Intrinsic::vector_reduce_or && C->getFunction()->hasFnAttribute("warp32-predicate-reduction"));
  }
  return false;
  }();
  Active.erase(V);
  return Result;
}
bool isUniform(const Value *V, bool AllowPhi=false) {
  SmallPtrSet<const Value *,16> Active;
  return isUniformImpl(V,AllowPhi,Active);
}
bool isUniformVectorImpl(const Value *V,bool AllowPhi,SmallPtrSetImpl<const Value *> &Active) {
  auto *VT=dyn_cast<FixedVectorType>(V->getType());
  if(!VT || VT->getNumElements()!=32) return false;
  if(auto *C=dyn_cast<Constant>(V)) {
    const Constant *First=C->getAggregateElement(0u);
    if(!First || (!isa<ConstantInt>(First) && !isa<ConstantFP>(First))) return false;
    for(unsigned I=1;I<32;++I) if(C->getAggregateElement(I)!=First) return false;
    return true;
  }
  if(!Active.insert(V).second) return AllowPhi;
  bool Result=[&]() {
    if(auto *C=dyn_cast<CallInst>(V)) return C->getCalledFunction() &&
        C->getCalledFunction()->getIntrinsicID()==Intrinsic::warp32_splat &&
        isUniform(C->getArgOperand(0),AllowPhi);
    if(auto *P=dyn_cast<PHINode>(V)) {
      if(!AllowPhi) return false;
      for(const Value *Input:P->incoming_values()) if(!isUniformVectorImpl(Input,AllowPhi,Active)) return false;
      return true;
    }
    if(auto *B=dyn_cast<BinaryOperator>(V)) return isUniformVectorImpl(B->getOperand(0),AllowPhi,Active) && isUniformVectorImpl(B->getOperand(1),AllowPhi,Active);
    if(auto *C=dyn_cast<CastInst>(V)) return isUniformVectorImpl(C->getOperand(0),AllowPhi,Active);
    if(auto *U=dyn_cast<UnaryOperator>(V)) return isUniformVectorImpl(U->getOperand(0),AllowPhi,Active);
    if(auto *C=dyn_cast<CmpInst>(V)) return isUniformVectorImpl(C->getOperand(0),AllowPhi,Active) && isUniformVectorImpl(C->getOperand(1),AllowPhi,Active);
    if(auto *S=dyn_cast<SelectInst>(V)) return isUniformVectorImpl(S->getCondition(),AllowPhi,Active) &&
        isUniformVectorImpl(S->getTrueValue(),AllowPhi,Active) && isUniformVectorImpl(S->getFalseValue(),AllowPhi,Active);
    return false;
  }();
  Active.erase(V);return Result;
}
bool isUniformVector(const Value *V,bool AllowPhi) {
  SmallPtrSet<const Value *,16> Active;return isUniformVectorImpl(V,AllowPhi,Active);
}
bool dependsOnWarpIdentity(const Value *V, SmallPtrSetImpl<const Value *> &Seen) {
  if(!Seen.insert(V).second) return false;
  if(auto *C=dyn_cast<CallInst>(V)) {
    if(!C->getCalledFunction()) return true;
    unsigned ID=C->getCalledFunction()->getIntrinsicID();
    if(ID!=Intrinsic::warp32_blockid && ID!=Intrinsic::warp32_griddim && ID!=Intrinsic::warp32_blockdim && ID!=Intrinsic::warp32_splat) return true;
  }
  if(auto *I=dyn_cast<Instruction>(V)) for(const Value *Operand:I->operand_values())
    if(!isa<BasicBlock>(Operand) && dependsOnWarpIdentity(Operand,Seen)) return true;
  return false;
}
void checkUniform(const Value *V, bool AllowPhi=false) {
  if(!isUniform(V,AllowPhi)) report_fatal_error("Warp32: indexing requires a uniform i32/AS1 parameter value",false);
}
bool supportedInteger(unsigned Op) {
  switch(Op) {
    case Instruction::Add:case Instruction::Sub:case Instruction::And:case Instruction::Or:case Instruction::Xor:
    case Instruction::Mul:case Instruction::Shl:case Instruction::LShr:case Instruction::AShr:return true;
    default:return false;
  }
}
bool isVector32(Type *T) {
  auto *V = dyn_cast<FixedVectorType>(T);
  return V && V->getNumElements() == 32 && V->getElementType()->isIntegerTy(32);
}
bool isFloatVector(Type *T) {
  auto *V=dyn_cast<FixedVectorType>(T);
  return V && V->getNumElements()==32 && V->getElementType()->isFloatTy();
}
void checkFloatValue(const Value *V) {
  if(!isFloatVector(V->getType())) report_fatal_error("Warp32: expected <32 x float>",false);
  if(auto *C=dyn_cast<Constant>(V)) {
    const ConstantFP *First=nullptr;
    for(unsigned I=0;I<32;++I) {
      auto *E=dyn_cast_or_null<ConstantFP>(C->getAggregateElement(I));
      if(!E || (First && E->getValueAPF().bitcastToAPInt()!=First->getValueAPF().bitcastToAPInt()))
        report_fatal_error("Warp32: floating constants must be uniform and defined",false);
      First=E;
    }
  }
}
void checkVectorValue(const Value *V) {
  if(!isVector32(V->getType()))
    report_fatal_error("Warp32: expected <32 x i32> vector value", false);
  if(auto *C = dyn_cast<Constant>(V)) {
    const ConstantInt *First=nullptr;
    for(unsigned I=0; I<32; ++I) {
      auto *Element=dyn_cast_or_null<ConstantInt>(C->getAggregateElement(I));
      if(!Element || (First && Element->getValue()!=First->getValue()))
        report_fatal_error("Warp32: only uniform defined integer vector constants are supported; load other constants from RAM", false);
      First=Element;
    }
  }
}
bool isLane0Value(const Value *V) {
  if(auto *C=dyn_cast<ConstantInt>(V)) return C->isZero();
  auto *Call=dyn_cast<CallInst>(V);
  return Call && Call->getCalledFunction() &&
         Call->getCalledFunction()->getIntrinsicID()==Intrinsic::warp32_lane0;
}
bool isVectorCondition(Type *T) {
  auto *V=dyn_cast<FixedVectorType>(T);
  return V && V->getNumElements()==32 && V->getElementType()->isIntegerTy(1);
}
bool canonicalPredicateMaskImpl(const Value *V,SmallPtrSetImpl<const Value *> &Active) {
  if(!isVector32(V->getType()))return false;
  if(auto *C=dyn_cast<Constant>(V)) {
    for(unsigned I=0;I<32;++I) {
      auto *Element=dyn_cast_or_null<ConstantInt>(C->getAggregateElement(I));
      if(!Element || (!Element->isZero() && !Element->isMinusOne()))return false;
    }
    return true;
  }
  if(!Active.insert(V).second)return true;
  bool OK=[&]() {
    if(auto *Cast=dyn_cast<SExtInst>(V))return isVectorCondition(Cast->getOperand(0)->getType());
    if(auto *B=dyn_cast<BinaryOperator>(V))return
        (B->getOpcode()==Instruction::And || B->getOpcode()==Instruction::Or || B->getOpcode()==Instruction::Xor) &&
        canonicalPredicateMaskImpl(B->getOperand(0),Active) && canonicalPredicateMaskImpl(B->getOperand(1),Active);
    if(auto *Phi=dyn_cast<PHINode>(V)) {
      for(const Value *Input:Phi->incoming_values())if(!canonicalPredicateMaskImpl(Input,Active))return false;
      return true;
    }
    return false;
  }();
  Active.erase(V);return OK;
}
bool canonicalPredicateMask(const Value *V) {
  SmallPtrSet<const Value *,16> Active;return canonicalPredicateMaskImpl(V,Active);
}
void checkVectorCondition(const Value *V) {
  if(!isVectorCondition(V->getType()))
    report_fatal_error("Warp32: SELECT requires <32 x i1> condition", false);
  if(isa<ICmpInst>(V)) return;
  if(auto *C=dyn_cast<Constant>(V)) {
    const ConstantInt *First=nullptr;
    for(unsigned I=0; I<32; ++I) {
      auto *E=dyn_cast_or_null<ConstantInt>(C->getAggregateElement(I));
      if(!E || (First && E->getValue()!=First->getValue()))
        report_fatal_error("Warp32: condition constants must be uniform and defined", false);
      First=E;
    }
    return;
  }
  report_fatal_error("Warp32: vector condition must come from integer comparison", false);
}
class Warp32ValidateKernel : public ModulePass {
public:
  static char ID;
  Warp32ValidateKernel() : ModulePass(ID) {}
  StringRef getPassName() const override { return "Warp32 uniform kernel validation"; }
  bool runOnModule(Module &M) override {
    getWarp32ScratchLayout(); // Reject invalid configuration even if no spills occur.
    if(!M.global_empty() || !M.alias_empty() || !M.ifunc_empty() || !M.getModuleInlineAsm().empty())
      report_fatal_error("Warp32: globals/aliases/inline assembly are unsupported", false);
    unsigned Kernels = 0;
    for(const Function &F : M) {
      if(F.isDeclaration()) continue;
      bool V3=F.getFnAttribute("warp32-kernel").getValueAsString()=="v3";
      bool V2=V3 || F.getFnAttribute("warp32-kernel").getValueAsString()=="v2";
      unsigned SharedWords=0;
      if(V3 && (F.getFnAttribute("warp32-shared-words").getValueAsString().getAsInteger(10,SharedWords) ||
          SharedWords<32 || SharedWords>4096 || SharedWords%32))
        report_fatal_error("Warp32: kernel v3 requires warp32-shared-words, aligned in 32..4096",false);
      bool Elastic=F.hasFnAttribute("warp32-memory");
      if(Elastic && F.getFnAttribute("warp32-memory").getValueAsString()!="elastic-v1")
        report_fatal_error("Warp32: unsupported warp32-memory contract",false);
      bool Atomic=F.hasFnAttribute("warp32-atomic");
      if(Atomic && (!Elastic || !V2 || F.hasFnAttribute("warp32-fp") ||
          F.getFnAttribute("warp32-atomic").getValueAsString()!="global-add-v1"))
        report_fatal_error("Warp32: atomics require global-add-v1, elastic-v1 and integer kernel ABI2/3",false);
      bool FP=F.hasFnAttribute("warp32-fp");
      bool SIMT=F.hasFnAttribute("warp32-simt");
      bool Shuffle=F.hasFnAttribute("warp32-shuffle");
      if(Shuffle && (!Elastic || !V2 || V3 || SIMT ||
          F.getFnAttribute("warp32-shuffle").getValueAsString()!="idx-v1"))
        report_fatal_error("Warp32: shuffle requires idx-v1, elastic-v1 and full-warp kernel ABI2 without structured SIMT",false);
      bool IntReduction=F.hasFnAttribute("warp32-int-reduction");
      if(IntReduction && (!Shuffle || FP ||
          F.getFnAttribute("warp32-int-reduction").getValueAsString()!="full-warp-v1"))
        report_fatal_error("Warp32: integer reduction requires full-warp-v1, idx-v1 and integer full-warp ABI2",false);
      if(SIMT && (!Elastic || F.getFnAttribute("warp32-simt").getValueAsString()!="simt-v1"))
        report_fatal_error("Warp32: SIMT requires warp32-simt=simt-v1 and elastic-v1 memory",false);
      if(FP && (!Elastic || F.getFnAttribute("warp32-fp").getValueAsString()!="fp32-rne-v1"))
        report_fatal_error("Warp32: FP32 requires warp32-fp=fp32-rne-v1 and elastic-v1 memory",false);
      if(FP && (F.hasFnAttribute(Attribute::StrictFP) ||
          (F.hasFnAttribute("denormal-fp-math") && F.getFnAttribute("denormal-fp-math").getValueAsString()!="ieee,ieee") ||
          (F.hasFnAttribute("denormal-fp-math-f32") && F.getFnAttribute("denormal-fp-math-f32").getValueAsString()!="ieee,ieee")))
        report_fatal_error("Warp32: unsupported strict/denormal floating contract",false);
      if(FP) for(StringRef Name : {"unsafe-fp-math","no-nans-fp-math","no-infs-fp-math",
                                   "no-signed-zeros-fp-math","approx-func-fp-math"})
        if(F.hasFnAttribute(Name) && F.getFnAttribute(Name).getValueAsString()!="false")
          report_fatal_error("Warp32: unsafe floating function attributes are unsupported",false);
      auto CheckData=[&](const Value *V) {
        if(isFloatVector(V->getType())) {
          if(!FP) report_fatal_error("Warp32: floating values require fp32-rne-v1",false);
          checkFloatValue(V);
        } else checkVectorValue(V);
      };
      bool HasBarrier=false;
      for(const BasicBlock &BB:F) for(const Instruction &I:BB)
        if(auto *C=dyn_cast<CallInst>(&I)) if(C->getCalledFunction() && C->getCalledFunction()->getIntrinsicID()==Intrinsic::warp32_barrier) HasBarrier=true;
      bool UniformLoops=F.hasFnAttribute("warp32-uniform-loops");
      auto SIMTRegion=getWarp32SIMTRegion(F);
      if(Atomic && SIMTRegion)
        report_fatal_error("Warp32: atomic compiler contract requires full physical warp, not structured partial-path allocation",false);
      bool PredicateReduction=F.hasFnAttribute("warp32-predicate-reduction");
      if(PredicateReduction && (!SIMT || !Elastic || !V2 || V3 || FP || SIMTRegion ||
          F.getFnAttribute("warp32-predicate-reduction").getValueAsString()!="full-warp-v1"))
        report_fatal_error("Warp32: predicate reduction requires full-warp-v1 integer SIMD without structured regions or cooperative64",false);
      if(SIMTRegion && StructuredRegAlloc!="fast-v1")
        report_fatal_error("Warp32: structured SIMT requires -warp32-structured-regalloc=fast-v1; optimized spill placement is not mask-aware",false);
      if(StructuredRegAlloc!="none" && StructuredRegAlloc!="fast-v1")
        report_fatal_error("Warp32: unknown structured register allocation contract",false);
      if(UniformLoops && (!V2 || F.getFnAttribute("warp32-uniform-loops").getValueAsString()!="v1"))
        report_fatal_error("Warp32: uniform loops require kernel v2 and warp32-uniform-loops=v1",false);
      if(!V2 && (!F.hasFnAttribute("warp32-kernel") ||
         F.getFnAttribute("warp32-kernel").getValueAsString() != "v1"))
        report_fatal_error("Warp32: each definition must have warp32-kernel=v1", false);
      ++Kernels;
      if(!F.getReturnType()->isVoidTy() || (!V2 && !F.arg_empty()) || F.arg_size()>8 || F.isVarArg() ||
         F.getCallingConv() != CallingConv::C)
        report_fatal_error("Warp32: expected no-argument void kernel with C calling convention", false);
      json::Array Arguments;
      for(const Argument &A:F.args()) {
        if((!A.getType()->isIntegerTy(32) && !isDevicePointer(A.getType())) || A.hasByValAttr() || A.hasStructRetAttr())
          report_fatal_error("Warp32: v2 parameters must be plain i32 or ptr addrspace(1)",false);
        Arguments.push_back(json::Object{{"slot",int64_t(A.getArgNo())},{"name",A.getName().str()},
            {"kind",isDevicePointer(A.getType()) ? "pointer" : "i32"}});
      }
      if(!ABIReport.empty()) {
        std::error_code EC;raw_fd_ostream OS(ABIReport,EC,sys::fs::OF_Text);
        if(EC) report_fatal_error("Warp32: cannot write kernel ABI report",false);
        json::Object Report{{"abi",V3 ? "warp32-kernel-v3" : V2 ? "warp32-kernel-v2" : "warp32-kernel-v1"},
            {"entry",F.getName().str()},{"pointer_bits",32},{"pointer_unit","byte"},
            {"memory_mode",Elastic ? "elastic-v1" : "legacy"},{"fp_mode",FP ? "fp32-rne-v1" : "none"},{"simt_mode",SIMT ? "simt-v1" : "none"},{"atomic_mode",Atomic ? "global-add-v1" : "none"},{"block_dim",V3 ? 64 : 32},{"shared_words",SharedWords},{"arguments",std::move(Arguments)}};
        if(Shuffle)Report["shuffle_mode"]="idx-v1";
        if(IntReduction)Report["integer_reduction"]="full-warp-v1";
        OS<<json::Value(std::move(Report))<<'\n';
      }
      for(const BasicBlock &BB : F) for(const Instruction &I : BB) {
        if(isa<ReturnInst>(I)) continue;
        if(auto *G=dyn_cast<GetElementPtrInst>(&I)) {
          if(!V2 || !(G->getSourceElementType()->isIntegerTy(32) || (FP && G->getSourceElementType()->isFloatTy())) || G->getNumIndices()!=1 ||
              !(isDevicePointer(G->getType()) || (V3 && isSharedPointer(G->getType()))))
            report_fatal_error("Warp32: only v2 AS1 i32-element uniform GEP is supported",false);
          checkUniform(G,UniformLoops);continue;
        }
        if(auto *B=dyn_cast<BranchInst>(&I)) {
          if(B->isConditional() && !isa<ConstantInt>(B->getCondition())) {
            if(V3 && HasBarrier) {
              SmallPtrSet<const Value *,16> Seen;
              if(dependsOnWarpIdentity(B->getCondition(),Seen))
                report_fatal_error("Warp32: barrier control must be uniform across the entire block",false);
            }
            auto *Cmp=dyn_cast<ICmpInst>(B->getCondition());
            if(!Cmp || Cmp->getParent()!=&BB)
              report_fatal_error("Warp32: branch requires a local lane0 eq/ne comparison", false);
          }
          continue;
        }
        if(auto *Phi=dyn_cast<PHINode>(&I)) {
          if(UniformLoops && Phi->getType()->isIntegerTy(32)) {
            checkUniform(Phi,true);
            continue;
          }
          CheckData(Phi);
          for(const Value *V : Phi->incoming_values()) {
            if(SIMTRegion && isWarp32SIMTPhi(*Phi,*SIMTRegion) && isa<UndefValue>(V))continue;
            CheckData(V);
          }
          continue;
        }
        if(auto *Cmp=dyn_cast<ICmpInst>(&I)) {
          if(isVectorCondition(Cmp->getType())) {
            checkVectorValue(Cmp->getOperand(0)); checkVectorValue(Cmp->getOperand(1));
            for(const User *U : Cmp->users()) {
              if(auto *S=dyn_cast<SelectInst>(U)) {
                if(S->getCondition()==Cmp) continue;
              }
              if(auto *C=dyn_cast<CastInst>(U)) {
                if((C->getOpcode()==Instruction::SExt || C->getOpcode()==Instruction::ZExt) && isVector32(C->getType())) continue;
              }
              report_fatal_error("Warp32: divergent comparisons are unsupported for control flow; use vector SELECT or mask extension", false);
            }
            continue;
          }
          auto UniformBranchOperand=[&](const Value *V) {
            if(auto *C=dyn_cast<ConstantInt>(V)) return C->isZero();
            if(SIMTRegion && (V==SIMTRegion->SplitCall || V==SIMTRegion->ElseCall))return true;
            return UniformLoops && isUniform(V,true);
          };
          bool UniformBranch=(UniformLoops || SIMTRegion.has_value()) && UniformBranchOperand(Cmp->getOperand(0)) && UniformBranchOperand(Cmp->getOperand(1));
          if(!Cmp->getType()->isIntegerTy(1) || !Cmp->getOperand(0)->getType()->isIntegerTy(32) ||
             (Cmp->getPredicate()!=CmpInst::ICMP_EQ && Cmp->getPredicate()!=CmpInst::ICMP_NE) ||
             (!UniformBranch && (!isLane0Value(Cmp->getOperand(0)) || !isLane0Value(Cmp->getOperand(1)))))
            report_fatal_error("Warp32: only scalar eq/ne of explicit lane0 values or zero is supported; divergent comparisons are unsupported", false);
          for(const User *U : Cmp->users()) {
            auto *Branch=dyn_cast<BranchInst>(U);
            if(!Branch || !Branch->isConditional() || Branch->getParent()!=&BB)
              report_fatal_error("Warp32: lane0 comparison may only feed local conditional branches", false);
          }
          continue;
        }
        if(auto *S=dyn_cast<SelectInst>(&I)) {
          checkVectorCondition(S->getCondition());
          CheckData(S->getTrueValue()); CheckData(S->getFalseValue());
          continue;
        }
        if(I.getOpcode()==Instruction::FNeg) {
          if(!FP || I.getFastMathFlags().any()) report_fatal_error("Warp32: FP32 requires exact non-fast arithmetic",false);
          checkFloatValue(I.getOperand(0));continue;
        }
        if(auto *C=dyn_cast<CastInst>(&I)) {
          // Global byte addresses for gather/scatter use the same uniform
          // 32-bit AS1 launch pointers as atomics. This conversion performs no
          // memory access; lane masks, alignment and physical bounds stay checked.
          if(V2 && Elastic && C->getOpcode()==Instruction::PtrToInt && C->getType()->isIntegerTy(32) &&
              isDevicePointer(C->getOperand(0)->getType())) {
            checkUniform(C->getOperand(0),UniformLoops);continue;
          }
          if(C->getOpcode()==Instruction::BitCast && FP &&
             ((isFloatVector(C->getType()) && isVector32(C->getOperand(0)->getType())) ||
              (isVector32(C->getType()) && isFloatVector(C->getOperand(0)->getType())))) {
            CheckData(C->getOperand(0));continue;
          }
          if((C->getOpcode()!=Instruction::SExt && C->getOpcode()!=Instruction::ZExt) || !isVector32(C->getType()))
            report_fatal_error("Warp32: only vector comparison mask sext/zext is supported", false);
          checkVectorCondition(C->getOperand(0));
          continue;
        }
        if(auto *B = dyn_cast<BinaryOperator>(&I)) {
          if(isFloatVector(B->getType())) {
            if(!FP || (B->getOpcode()!=Instruction::FAdd && B->getOpcode()!=Instruction::FSub && B->getOpcode()!=Instruction::FMul) || B->getFastMathFlags().any())
              report_fatal_error("Warp32: FP32 supports exact non-fast fadd/fsub/fmul and llvm.fma",false);
            checkFloatValue(B->getOperand(0));checkFloatValue(B->getOperand(1));continue;
          }
          if(V2 && B->getType()->isIntegerTy(32)) {
            checkUniform(B,UniformLoops);
            if(!supportedInteger(B->getOpcode()))
              report_fatal_error("Warp32: unsupported uniform integer operation",false);
            continue;
          }
          if(!supportedInteger(B->getOpcode()))
            report_fatal_error("Warp32: unsupported integer operation", false);
          checkVectorValue(B->getOperand(0)); checkVectorValue(B->getOperand(1));
          continue;
        }
        if(auto *C = dyn_cast<CallInst>(&I)) {
          const Function *Callee = C->getCalledFunction();
          if(!Callee || C->getNumOperandBundles() || C->isTailCall() ||
             C->getCallingConv() != CallingConv::C)
            report_fatal_error("Warp32: indirect/tail calls and operand bundles are unsupported", false);
          unsigned ID = Callee->getIntrinsicID();
          if(ID==Intrinsic::vector_reduce_add || ID==Intrinsic::vector_reduce_xor) {
            if(!IntReduction || !C->getType()->isIntegerTy(32) || C->arg_size()!=1 ||
                C->getMemoryEffects()!=MemoryEffects::none())
              report_fatal_error("Warp32: integer reduction needs full-warp-v1 and pure v32i32->i32",false);
            checkVectorValue(C->getArgOperand(0));continue;
          }
          if(ID==Intrinsic::warp32_shuffle_idx_i32 || ID==Intrinsic::warp32_shuffle_idx_f32) {
            if(!Shuffle || C->getMemoryEffects()!=MemoryEffects::unknown() || !C->isConvergent() || !C->cannotDuplicate())
              report_fatal_error("Warp32: shuffle requires idx-v1, unknown effects, convergent and noduplicate",false);
            CheckData(C);CheckData(C->getArgOperand(0));checkVectorValue(C->getArgOperand(1));
            continue;
          }
          if(ID==Intrinsic::warp32_simt_split || ID==Intrinsic::warp32_simt_else || ID==Intrinsic::warp32_simt_join) {
            if(!SIMT || !SIMTRegion || C->getMemoryEffects()!=MemoryEffects::unknown() || !C->isConvergent() || !C->cannotDuplicate())
              report_fatal_error("Warp32: structured SIMT requires validated region, unknown memory effects, convergent and noduplicate",false);
            if(ID==Intrinsic::warp32_simt_split)checkVectorValue(C->getArgOperand(0));
            continue;
          }
          if(ID==Intrinsic::warp32_atomic_add_global_masked || ID==Intrinsic::warp32_fence_device) {
            if(!Atomic || C->getMemoryEffects()!=MemoryEffects::unknown() || !C->isConvergent() || !C->cannotDuplicate())
              report_fatal_error("Warp32: atomic/fence intrinsics require global-add-v1, unknown memory effects, convergent and noduplicate",false);
            if(ID==Intrinsic::warp32_atomic_add_global_masked) {
              checkVectorValue(C);
              for(const Use &A:C->args())checkVectorValue(A.get());
            }
            continue;
          }
          if(ID==Intrinsic::vector_reduce_or) {
            if(!PredicateReduction || !C->getType()->isIntegerTy(32) || C->arg_size()!=1 ||
                C->getMemoryEffects()!=MemoryEffects::none() || !canonicalPredicateMask(C->getArgOperand(0)))
              report_fatal_error("Warp32: predicate reduction requires canonical0/-1 v32i32 masks and full-warp-v1",false);
            checkVectorValue(C->getArgOperand(0));continue;
          }
          if(ID==Intrinsic::fma) {
            if(!FP || C->getFastMathFlags().any() || C->getMemoryEffects()!=MemoryEffects::none())
              report_fatal_error("Warp32: llvm.fma requires exact fp32-rne-v1 arithmetic",false);
            checkFloatValue(C);
            for(const Use &A:C->args()) checkFloatValue(A.get());
            continue;
          }
          bool MatrixLoad=ID==Intrinsic::warp32_mma_load_a || ID==Intrinsic::warp32_mma_load_b || ID==Intrinsic::warp32_mma_load_c;
          bool MatrixRead=ID==Intrinsic::warp32_mma_read;
          if(MatrixLoad || MatrixRead || ID==Intrinsic::warp32_mma_zero || ID==Intrinsic::warp32_mma_s8) {
            if(C->getMemoryEffects()!=MemoryEffects::unknown())
              report_fatal_error("Warp32: matrix intrinsics require unknown read/write memory effects",false);
            if(MatrixLoad) checkVectorValue(C->getArgOperand(0));
            if(MatrixRead) checkVectorValue(C);
            if(MatrixLoad || MatrixRead) {
              auto *Chunk=dyn_cast<ConstantInt>(C->getArgOperand(MatrixLoad ? 1 : 0));
              unsigned Limit=ID==Intrinsic::warp32_mma_load_b ? 1 : 3;
              if(!Chunk || Chunk->getValue().ugt(Limit))
                report_fatal_error("Warp32: matrix chunk is outside the tile",false);
            }
            continue;
          }
          if(ID==Intrinsic::warp32_barrier) {
            if(!V3 || C->getMemoryEffects()!=MemoryEffects::unknown() || !C->isConvergent() || !C->cannotDuplicate())
              report_fatal_error("Warp32: barrier requires kernel v3, unknown memory effects, convergent and noduplicate",false);
            continue;
          }
          if(ID==Intrinsic::warp32_warpid && !V3) report_fatal_error("Warp32: warpid requires kernel v3",false);
          if(ID==Intrinsic::warp32_blockid || ID==Intrinsic::warp32_griddim || ID==Intrinsic::warp32_blockdim || ID==Intrinsic::warp32_splat || ID==Intrinsic::warp32_warpid) {
            if(!V2) report_fatal_error("Warp32: launch context/splat requires kernel v2",false);
            if(C->getMemoryEffects()!=MemoryEffects::none()) report_fatal_error("Warp32: context intrinsic must be memory(none)",false);
            if(ID==Intrinsic::warp32_splat) {checkVectorValue(C);checkUniform(C->getArgOperand(0),UniformLoops);}
            continue;
          }
          if(ID==Intrinsic::warp32_gather_global_masked || ID==Intrinsic::warp32_scatter_global_masked ||
             ID==Intrinsic::warp32_gather_shared_masked || ID==Intrinsic::warp32_scatter_shared_masked) {
            bool Shared=ID==Intrinsic::warp32_gather_shared_masked || ID==Intrinsic::warp32_scatter_shared_masked;
            bool Load=ID==Intrinsic::warp32_gather_global_masked || ID==Intrinsic::warp32_gather_shared_masked;
            if(!Elastic || (Shared && !V3))
              report_fatal_error("Warp32: gather/scatter requires elastic-v1 memory; shared requires ABI3",false);
            if(Load) checkVectorValue(C);else checkVectorValue(C->getArgOperand(0));
            checkVectorValue(C->getArgOperand(Load ? 0 : 1));
            checkVectorValue(C->getArgOperand(Load ? 1 : 2));
            if(C->getMemoryEffects()!=(Load ? MemoryEffects::readOnly() : MemoryEffects::writeOnly()))
              report_fatal_error("Warp32: invalid gather/scatter memory effects",false);
            continue;
          }
          if(ID==Intrinsic::warp32_load_global_masked || ID==Intrinsic::warp32_store_global_masked ||
             ID==Intrinsic::warp32_load_shared_masked || ID==Intrinsic::warp32_store_shared_masked) {
            bool Shared=ID==Intrinsic::warp32_load_shared_masked || ID==Intrinsic::warp32_store_shared_masked;
            bool Load=ID==Intrinsic::warp32_load_global_masked || ID==Intrinsic::warp32_load_shared_masked;
            if(!V2) report_fatal_error("Warp32: pointer memory requires kernel v2",false);
            if(Load) checkVectorValue(C);else checkVectorValue(C->getArgOperand(0));
            const Value *Ptr=C->getArgOperand(Load ? 0 : 1);
            if(Shared ? (!V3 || !isSharedPointer(Ptr->getType())) : !isDevicePointer(Ptr->getType()))
              report_fatal_error("Warp32: memory pointer address space/ABI mismatch",false);
            checkUniform(Ptr,UniformLoops);checkVectorValue(C->getArgOperand(Load ? 1 : 2));
            if(C->getMemoryEffects()!=(Load ? MemoryEffects::readOnly() : MemoryEffects::writeOnly()))
              report_fatal_error("Warp32: invalid global memory effects",false);
            continue;
          }
          if(ID==Intrinsic::warp32_laneid) {
            checkVectorValue(C);
            if(C->getMemoryEffects()!=MemoryEffects::none())
              report_fatal_error("Warp32: invalid laneid memory effects", false);
            continue;
          }
          if(ID==Intrinsic::warp32_load_masked || ID==Intrinsic::warp32_store_masked) {
            bool Load=ID==Intrinsic::warp32_load_masked;
            if(Load) checkVectorValue(C); else checkVectorValue(C->getArgOperand(0));
            checkVectorValue(C->getArgOperand(Load ? 0 : 1));
            if(C->getMemoryEffects()!=(Load ? MemoryEffects::readOnly() : MemoryEffects::writeOnly()))
              report_fatal_error("Warp32: invalid masked intrinsic memory effects", false);
            auto *Address=dyn_cast<ConstantInt>(C->getArgOperand(Load ? 1 : 2));
            if(!Address || Address->getValue().ugt(0x7ffff))
              report_fatal_error("Warp32: masked word address must be constant unsigned 19-bit", false);
            checkWarp32UserMemory(Address->getZExtValue());
            continue;
          }
          if(ID==Intrinsic::warp32_lane0) {
            checkVectorValue(C->getArgOperand(0));
            if(SIMT && !isUniformVector(C->getArgOperand(0),UniformLoops))
              report_fatal_error("Warp32: SIMT control requires a statically uniform value; lane0 sampling is unsupported",false);
            if(!C->getType()->isIntegerTy(32) || C->getMemoryEffects()!=MemoryEffects::none())
              report_fatal_error("Warp32: invalid lane0 intrinsic type or memory effects", false);
            for(const User *U : C->users())
              if(!isa<ICmpInst>(U))
                report_fatal_error("Warp32: lane0 scalar values may only feed eq/ne comparisons", false);
            continue;
          }
          if(ID==Intrinsic::warp32_load_uniform || ID==Intrinsic::warp32_store_uniform) {
            bool IsLoad=ID==Intrinsic::warp32_load_uniform;
            if(IsLoad) checkVectorValue(C);
            else checkVectorValue(C->getArgOperand(0));
            checkVectorValue(C->getArgOperand(IsLoad ? 0 : 1));
            if(C->getMemoryEffects() != (IsLoad ? MemoryEffects::readOnly() : MemoryEffects::writeOnly()))
              report_fatal_error("Warp32: uniform intrinsic memory effects must match LOAD/STORE", false);
            auto *Offset=dyn_cast<ConstantInt>(C->getArgOperand(IsLoad ? 1 : 2));
            if(!Offset || !Offset->getValue().isSignedIntN(19))
              report_fatal_error("Warp32: uniform displacement must be a constant signed 19-bit word offset", false);
            // Runtime core guards enforce RAM bounds and disjoint private scratch.
            continue;
          }
          bool IsLoad = ID == Intrinsic::warp32_load;
          if(!IsLoad && ID != Intrinsic::warp32_store)
            report_fatal_error("Warp32: unsupported call; only Warp32 load/store intrinsics are implemented", false);
          if(IsLoad) {
            if(!isVector32(C->getType()))
              report_fatal_error("Warp32: expected <32 x i32> load result", false);
          } else checkVectorValue(C->getArgOperand(0));
          if(C->getMemoryEffects() != (IsLoad ? MemoryEffects::readOnly() : MemoryEffects::writeOnly()))
            report_fatal_error("Warp32: intrinsic memory effects must match read-only LOAD/write-only STORE", false);
          auto *Address = dyn_cast<ConstantInt>(C->getArgOperand(IsLoad ? 0 : 1));
          if(!Address || Address->getValue().ugt(0x7FFFF))
            report_fatal_error("Warp32: word address must be a constant unsigned 19-bit immediate", false);
          checkWarp32UserMemory(Address->getZExtValue());
          continue;
        }
        report_fatal_error("Warp32: unsupported instruction (no ordinary pointer memory, stack, or divergent control flow)", false);
      }
    }
    if(Kernels != 1)
      report_fatal_error("Warp32: expected exactly one kernel definition", false);
    return false;
  }
};
char Warp32ValidateKernel::ID;
class Warp32TTIImpl : public TargetTransformInfoImplCRTPBase<Warp32TTIImpl> {
  using BaseT=TargetTransformInfoImplCRTPBase<Warp32TTIImpl>;
public:
  explicit Warp32TTIImpl(const Function &F):BaseT(F.getDataLayout()){}
  bool shouldExpandReduction(const IntrinsicInst *II) const {
    const Function *F=II->getFunction();
    if((II->getIntrinsicID()==Intrinsic::vector_reduce_add || II->getIntrinsicID()==Intrinsic::vector_reduce_xor) &&
        F->hasFnAttribute("warp32-int-reduction") &&
        F->getFnAttribute("warp32-int-reduction").getValueAsString()=="full-warp-v1")return false;
    if(II->getIntrinsicID()==Intrinsic::vector_reduce_or && F->hasFnAttribute("warp32-predicate-reduction") &&
        F->getFnAttribute("warp32-predicate-reduction").getValueAsString()=="full-warp-v1")return false;
    return BaseT::shouldExpandReduction(II);
  }
};
class Warp32PassConfig : public TargetPassConfig {
public:
  Warp32PassConfig(Warp32TargetMachine &TM, PassManagerBase &PM) : TargetPassConfig(TM, PM) {}
  bool addInstSelector() override {
    addPass(createWarp32ISelDag(getTM<Warp32TargetMachine>(), getOptLevel()));
    addPass(createWarp32SIMTPrepare());
    return false;
  }
  void addPreEmitPass2() override {addPass(createWarp32SIMTLayout());}
  void addOptimizedRegAlloc() override {
    // Global spill splitting may sink a full-vector live value into one path.
    // The bounded structured slice uses block-local allocation at every -O.
    if(StructuredRegAlloc=="fast-v1")TargetPassConfig::addFastRegAlloc();
    else TargetPassConfig::addOptimizedRegAlloc();
  }
};
StringRef checkedCPU(StringRef CPU, StringRef FS) {
  if((!CPU.empty() && CPU != "generic" && CPU != "warp32") || !FS.empty())
    report_fatal_error("Warp32: unsupported CPU or feature string", false);
  return CPU.empty() ? "generic" : CPU;
}
}
extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeWarp32Target() {
  RegisterTargetMachine<Warp32TargetMachine> X(getTheWarp32Target());
  initializeWarp32DAGToDAGISelLegacyPass(*PassRegistry::getPassRegistry());
}
Warp32TargetMachine::Warp32TargetMachine(const Target &T, const Triple &TT,
    StringRef CPU, StringRef FS, const TargetOptions &Options,
    std::optional<Reloc::Model> RM, std::optional<CodeModel::Model> CM,
    CodeGenOptLevel OL, bool)
    : CodeGenTargetMachineImpl(T, "e-p:32:32-i32:32-i64:64-v1024:1024-n32-S1024",
          TT, CPU, FS, Options, RM.value_or(Reloc::Static), CM.value_or(CodeModel::Small), OL),
      TLOF(std::make_unique<TargetLoweringObjectFileELF>()),
      Subtarget(TT, checkedCPU(CPU, FS), FS, *this) {
  if((RM && *RM != Reloc::Static) || (CM && *CM != CodeModel::Small))
    report_fatal_error("Warp32: only static relocation and small code model are supported", false);
  if(Options.UnsafeFPMath || Options.NoInfsFPMath || Options.NoNaNsFPMath || Options.NoSignedZerosFPMath ||
     Options.ApproxFuncFPMath || Options.AllowFPOpFusion==FPOpFusion::Fast)
    report_fatal_error("Warp32: unsafe floating target options are unsupported",false);
  initAsmInfo();
}
Warp32TargetMachine::~Warp32TargetMachine() = default;
TargetTransformInfo Warp32TargetMachine::getTargetTransformInfo(const Function &F) const {
  return TargetTransformInfo(Warp32TTIImpl(F));
}
TargetPassConfig *Warp32TargetMachine::createPassConfig(PassManagerBase &PM) {
  return new Warp32PassConfig(*this, PM);
}
bool Warp32TargetMachine::addPassesToEmitFile(PassManagerBase &PM,
    raw_pwrite_stream &Out, raw_pwrite_stream *DwoOut, CodeGenFileType Type,
    bool DisableVerify, MachineModuleInfoWrapperPass *MMIWP) {
  if(Type != CodeGenFileType::AssemblyFile || DwoOut)
    report_fatal_error("Warp32: only flat assembly output is supported", false);
  // Validate before LLVM optimizations can erase unsupported calls/computations.
  PM.add(new Warp32ValidateKernel());
  return CodeGenTargetMachineImpl::addPassesToEmitFile(PM, Out, DwoOut, Type, DisableVerify, MMIWP);
}
