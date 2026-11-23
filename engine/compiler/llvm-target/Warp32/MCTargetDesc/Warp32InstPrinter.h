// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "llvm/MC/MCInstPrinter.h"
namespace llvm {
class Warp32InstPrinter : public MCInstPrinter {
public:
  Warp32InstPrinter(const MCAsmInfo &A, const MCInstrInfo &I, const MCRegisterInfo &R)
      : MCInstPrinter(A, I, R) {}
  void printRegName(raw_ostream &, MCRegister) override;
  void printInst(const MCInst *, uint64_t, StringRef, const MCSubtargetInfo &, raw_ostream &) override;
  std::pair<const char *, uint64_t> getMnemonic(const MCInst &) const override;
  void printInstruction(const MCInst *, uint64_t, raw_ostream &);
  static const char *getRegisterName(MCRegister);
  void printOperand(const MCInst *, unsigned, raw_ostream &);
  void printCondition(const MCInst *, unsigned, raw_ostream &);
};
}
