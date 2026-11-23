// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32TargetMachine.h"
#include "TargetInfo/Warp32TargetInfo.h"
#include "llvm/CodeGen/AsmPrinter.h"
#include "llvm/CodeGen/MachineModuleInfo.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCSymbol.h"
#include "llvm/MC/MCStreamer.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Target/TargetLoweringObjectFile.h"
using namespace llvm;
namespace {
// Flat-ROM assembly has no object-file directives, CFI, linkage or sections.
// Machine code still goes through SelectionDAG -> MachineInstr -> MCInst printer.
class Warp32AsmPrinter : public AsmPrinter {
public:
  Warp32AsmPrinter(TargetMachine &TM, std::unique_ptr<MCStreamer> S)
      : AsmPrinter(TM, std::move(S)) {}
  StringRef getPassName() const override { return "Warp32 flat assembly printer"; }
  bool doInitialization(Module &) override {
    auto *MMIWP = getAnalysisIfAvailable<MachineModuleInfoWrapperPass>();
    MMI = MMIWP ? &MMIWP->getMMI() : nullptr;
    const_cast<TargetLoweringObjectFile &>(getObjFileLowering()).Initialize(OutContext, TM);
    return false;
  }
  bool runOnMachineFunction(MachineFunction &F) override {
    SetupMachineFunction(F);
    for(auto &BB : F) {
      // Flat ROM output has no MC section. Emit the label text without asking
      // MCStreamer to bind a symbol to a nonexistent object-file section.
      if(F.size()>1 || !BB.pred_empty())
        OutStreamer->emitRawText(Twine(BB.getSymbol()->getName())+":");
      for(auto &MI : BB.instrs())
        if(!MI.isBundle()) emitInstruction(&MI);
    }
    return false;
  }
  void emitInstruction(const MachineInstr *MI) override {
    // These only describe register liveness/undefined values; neither executes.
    if(MI->getOpcode()==TargetOpcode::IMPLICIT_DEF || MI->getOpcode()==TargetOpcode::KILL)return;
    switch(MI->getOpcode()) {
      case Warp32::BALLOT: case Warp32::SIMT_SPLIT: case Warp32::SIMT_ELSE: case Warp32::SIMT_JOIN: break;
      case Warp32::ATOM_ADD: case Warp32::FENCE_DEVICE: break;
      case Warp32::SHFL_IDX: break;
      case Warp32::SHFL_FULL: break;
      case Warp32::HALT: case Warp32::ADD: case Warp32::LOAD: case Warp32::STORE: break;
      case Warp32::MOVI: case Warp32::SUB: break;
      case Warp32::AND: case Warp32::OR: case Warp32::XOR: break;
      case Warp32::GATHER_G: case Warp32::GATHER_S: case Warp32::SCATTER_G: case Warp32::SCATTER_S: case Warp32::MUL: case Warp32::SHL: case Warp32::LSHR: case Warp32::ASHR: break;
      case Warp32::LOADR: case Warp32::STORER: break;
      case Warp32::FADD: case Warp32::FMUL: case Warp32::FFMA: break;
      case Warp32::CMP: case Warp32::SELECT: break;
      case Warp32::LANEID: case Warp32::SETMASK: case Warp32::MASKALL: break;
      case Warp32::SREG: case Warp32::LOADG: case Warp32::STOREG: break;
      case Warp32::LOADS: case Warp32::STORES: case Warp32::BARRIER: break;
      case Warp32::MMA_LOAD_A: case Warp32::MMA_LOAD_B: case Warp32::MMA_LOAD_C:
      case Warp32::MMA_ZERO: case Warp32::MMA_S8: case Warp32::MMA_READ: break;
      case Warp32::BEQ: case Warp32::BNE: case Warp32::JMP: break;
      default: report_fatal_error("Warp32: unsupported machine instruction in assembly printer", false);
    }
    MCInst Inst;
    Inst.setOpcode(MI->getOpcode());
    for(const MachineOperand &MO : MI->operands()) {
      if(MO.isReg()) {
        if(MO.isImplicit()) continue;
        if(MO.getReg().isVirtual())
          report_fatal_error("Warp32: virtual register reached assembly printer", false);
        Inst.addOperand(MCOperand::createReg(MO.getReg()));
      } else if(MO.isImm()) {
        if(MI->getOpcode()==Warp32::MMA_LOAD_A || MI->getOpcode()==Warp32::MMA_LOAD_B ||
           MI->getOpcode()==Warp32::MMA_LOAD_C || MI->getOpcode()==Warp32::MMA_READ) {
          if(MO.getImm()<0 || MO.getImm()>(MI->getOpcode()==Warp32::MMA_LOAD_B ? 1 : 3))
            report_fatal_error("Warp32: invalid matrix chunk in machine instruction",false);
        } else if(MI->getOpcode()==Warp32::SREG) {
          if(MO.getImm()<0 || MO.getImm()>11) report_fatal_error("Warp32: invalid context selector",false);
        } else if(MI->getOpcode()==Warp32::CMP) {
          if(MO.getImm()<0 || MO.getImm()>=10)
            report_fatal_error("Warp32: invalid comparison predicate", false);
        } else if(MI->getOpcode()==Warp32::MOVI) {
          if(MO.getImm() < -(1LL<<24) || MO.getImm() >= (1LL<<24))
            report_fatal_error("Warp32: MOVI immediate exceeds signed 25 bits", false);
        } else if(MI->getOpcode()==Warp32::LOADR || MI->getOpcode()==Warp32::STORER) {
          if(MO.getImm() < -(1LL<<18) || MO.getImm() >= (1LL<<18))
            report_fatal_error("Warp32: dynamic displacement exceeds signed 19 bits", false);
        } else if(MO.getImm() < 0 || MO.getImm() > 0x7FFFF)
          report_fatal_error("Warp32: invalid 19-bit word address in machine instruction", false);
        Inst.addOperand(MCOperand::createImm(MO.getImm()));
      } else if(MO.isMBB()) {
        Inst.addOperand(MCOperand::createExpr(
            MCSymbolRefExpr::create(MO.getMBB()->getSymbol(), OutContext)));
      } else report_fatal_error("Warp32: unsupported machine operand", false);
    }
    OutStreamer->emitInstruction(Inst, getSubtargetInfo());
  }
  bool doFinalization(Module &) override {
    OutStreamer->finish();
    return false;
  }
};
}
extern "C" LLVM_EXTERNAL_VISIBILITY void LLVMInitializeWarp32AsmPrinter() {
  RegisterAsmPrinter<Warp32AsmPrinter> X(getTheWarp32Target());
}
