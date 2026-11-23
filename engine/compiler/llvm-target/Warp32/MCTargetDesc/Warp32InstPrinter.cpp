// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32InstPrinter.h"
#include "Warp32MCTargetDesc.h"
#include "llvm/MC/MCInst.h"
#include "llvm/MC/MCExpr.h"
#include "llvm/MC/MCRegisterInfo.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/raw_ostream.h"
using namespace llvm;
#include "Warp32GenAsmWriter.inc"
void Warp32InstPrinter::printRegName(raw_ostream &OS, MCRegister Reg) {
  OS << getRegisterName(Reg);
}
void Warp32InstPrinter::printInst(const MCInst *MI, uint64_t Address, StringRef Annot,
                                const MCSubtargetInfo &, raw_ostream &OS) {
  printInstruction(MI, Address, OS);
  printAnnotation(OS, Annot);
}
void Warp32InstPrinter::printOperand(const MCInst *MI, unsigned Index, raw_ostream &OS) {
  const MCOperand &Op = MI->getOperand(Index);
  if(Op.isReg()) printRegName(OS, Op.getReg());
  else if(Op.isImm()) OS << Op.getImm();
  else if(Op.isExpr()) Op.getExpr()->print(OS, &MAI);
  else report_fatal_error("Warp32: unsupported MC operand", false);
}
void Warp32InstPrinter::printCondition(const MCInst *MI, unsigned Index, raw_ostream &OS) {
  static const char *Names[]={"EQ","NE","SLT","SLE","SGT","SGE","ULT","ULE","UGT","UGE"};
  int64_t CC=MI->getOperand(Index).getImm();
  if(CC<0 || CC>=10) report_fatal_error("Warp32: invalid comparison predicate", false);
  OS << Names[CC];
}
