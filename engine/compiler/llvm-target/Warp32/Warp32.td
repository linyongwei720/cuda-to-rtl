// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
include "llvm/Target/Target.td"
include "Warp32RegisterInfo.td"
include "Warp32InstrInfo.td"
def : Processor<"generic", NoItineraries, []>;
def : Processor<"warp32", NoItineraries, []>;
def Warp32InstrInfo : InstrInfo;
def Warp32AsmWriter : AsmWriter;
def Warp32 : Target {
  let InstructionSet = Warp32InstrInfo;
  let AssemblyParsers = [];
  let AssemblyWriters = [Warp32AsmWriter];
}
