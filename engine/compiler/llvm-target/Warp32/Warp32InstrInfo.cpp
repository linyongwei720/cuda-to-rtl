// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#include "Warp32InstrInfo.h"
#include "Warp32FrameLowering.h"
#include "llvm/CodeGen/MachineFrameInfo.h"
#include "llvm/CodeGen/MachineFunction.h"
#include "llvm/CodeGen/MachineInstrBuilder.h"
#include "llvm/CodeGen/MachineInstrBundle.h"
#include "llvm/Support/ErrorHandling.h"
using namespace llvm;
bool Warp32InstrInfo::expandPostRAPseudo(MachineInstr &MI) const {
  if(MI.getOpcode()==Warp32::ATOMIC_GLOBAL_ADD) {
    auto &MBB=*MI.getParent();auto I=MI.getIterator();auto DL=MI.getDebugLoc();
    auto First=BuildMI(MBB,I,DL,get(Warp32::MOVI),MI.getOperand(0).getReg()).addImm(0)->getIterator();
    BuildMI(MBB,I,DL,get(Warp32::SETMASK)).addReg(MI.getOperand(3).getReg());
    BuildMI(MBB,I,DL,get(Warp32::ATOM_ADD),MI.getOperand(0).getReg())
        .addReg(MI.getOperand(1).getReg()).addReg(MI.getOperand(2).getReg()).cloneMemRefs(MI);
    BuildMI(MBB,I,DL,get(Warp32::MASKALL));
    finalizeBundle(MBB,First,I);MI.eraseFromParent();return true;
  }
  bool Lane=MI.getOpcode()==Warp32::LANE_GLOBAL_LOAD || MI.getOpcode()==Warp32::LANE_GLOBAL_STORE ||
      MI.getOpcode()==Warp32::LANE_SHARED_LOAD || MI.getOpcode()==Warp32::LANE_SHARED_STORE;
  bool Shared=MI.getOpcode()==Warp32::LANE_SHARED_LOAD || MI.getOpcode()==Warp32::LANE_SHARED_STORE || MI.getOpcode()==Warp32::SHARED_LOAD || MI.getOpcode()==Warp32::SHARED_STORE;
  bool Global=Lane || Shared || MI.getOpcode()==Warp32::GLOBAL_LOAD || MI.getOpcode()==Warp32::GLOBAL_STORE;
  bool Load=MI.getOpcode()==Warp32::LANE_GLOBAL_LOAD || MI.getOpcode()==Warp32::LANE_SHARED_LOAD || MI.getOpcode()==Warp32::MASKED_LOAD || MI.getOpcode()==Warp32::GLOBAL_LOAD || MI.getOpcode()==Warp32::SHARED_LOAD;
  if(!Load && MI.getOpcode()!=Warp32::MASKED_STORE && !Global) return false;
  auto &MBB=*MI.getParent(); auto I=MI.getIterator(); auto DL=MI.getDebugLoc();
  auto First=I;
  // The destination must not alias the predicate, even if it dies here.
  if(Load) First=BuildMI(MBB,I,DL,get(Warp32::MOVI),MI.getOperand(0).getReg()).addImm(0)->getIterator();
  auto Set=BuildMI(MBB,I,DL,get(Warp32::SETMASK)).addReg(MI.getOperand(Global ? 2 : 1).getReg());
  if(!Load) First=Set->getIterator();
  if(Global && Load)
    BuildMI(MBB,I,DL,get(Lane ? (Shared ? Warp32::GATHER_S : Warp32::GATHER_G) : Shared ? Warp32::LOADS : Warp32::LOADG),MI.getOperand(0).getReg()).addReg(MI.getOperand(1).getReg()).cloneMemRefs(MI);
  else if(Global)
    BuildMI(MBB,I,DL,get(Lane ? (Shared ? Warp32::SCATTER_S : Warp32::SCATTER_G) : Shared ? Warp32::STORES : Warp32::STOREG)).addReg(MI.getOperand(1).getReg()).addReg(MI.getOperand(0).getReg()).cloneMemRefs(MI);
  else if(Load)
    BuildMI(MBB,I,DL,get(Warp32::LOAD),MI.getOperand(0).getReg())
        .addImm(MI.getOperand(2).getImm()).cloneMemRefs(MI);
  else
    BuildMI(MBB,I,DL,get(Warp32::STORE)).addImm(MI.getOperand(2).getImm())
        .addReg(MI.getOperand(0).getReg()).cloneMemRefs(MI);
  BuildMI(MBB,I,DL,get(Warp32::MASKALL));
  // Keep spills, copies and later scheduling out of the temporary mask region.
  finalizeBundle(MBB,First,I);
  MI.eraseFromParent();
  return true;
}
static bool isWarp32Branch(unsigned Op) {
  return Op==Warp32::BEQ || Op==Warp32::BNE || Op==Warp32::JMP;
}
bool Warp32InstrInfo::analyzeBranch(MachineBasicBlock &MBB, MachineBasicBlock *&TBB,
    MachineBasicBlock *&FBB, SmallVectorImpl<MachineOperand> &Cond, bool AllowModify) const {
  TBB=FBB=nullptr;
  Cond.clear();
  SmallVector<MachineInstr *, 2> Branches;
  for(auto I=MBB.getFirstTerminator(); I!=MBB.end(); ++I) {
    if(I->isDebugInstr()) continue;
    if(!isWarp32Branch(I->getOpcode())) return true; // HALT is not a branch.
    Branches.push_back(&*I);
    if(I->getOpcode()==Warp32::JMP) {
      if(AllowModify) MBB.erase(std::next(I), MBB.end());
      else if(std::next(I)!=MBB.end()) return true;
      break;
    }
  }
  if(Branches.empty()) return false;
  auto *First=Branches[0];
  if(First->getOpcode()==Warp32::JMP) {
    TBB=First->getOperand(0).getMBB();
    return false;
  }
  if(Branches.size()>2 || (Branches.size()==2 && Branches[1]->getOpcode()!=Warp32::JMP))
    return true;
  TBB=First->getOperand(2).getMBB();
  Cond.push_back(MachineOperand::CreateImm(First->getOpcode()));
  Cond.push_back(First->getOperand(0));
  Cond.push_back(First->getOperand(1));
  if(Branches.size()==2) FBB=Branches[1]->getOperand(0).getMBB();
  return false;
}
unsigned Warp32InstrInfo::removeBranch(MachineBasicBlock &MBB, int *Bytes) const {
  unsigned Count=0;
  while(!MBB.empty()) {
    auto I=MBB.getLastNonDebugInstr();
    if(I==MBB.end() || !isWarp32Branch(I->getOpcode())) break;
    I->eraseFromParent(); ++Count;
  }
  if(Bytes) *Bytes=4*Count;
  return Count;
}
unsigned Warp32InstrInfo::insertBranch(MachineBasicBlock &MBB, MachineBasicBlock *TBB,
    MachineBasicBlock *FBB, ArrayRef<MachineOperand> Cond, const DebugLoc &DL,
    int *Bytes) const {
  assert(TBB && "Missing branch target");
  unsigned Count=1;
  if(Cond.empty()) {
    assert(!FBB && "Unconditional branch has two targets");
    BuildMI(&MBB, DL, get(Warp32::JMP)).addMBB(TBB);
  } else {
    assert(Cond.size()==3 && "Invalid Warp32 branch condition");
    BuildMI(&MBB, DL, get(Cond[0].getImm())).add(Cond[1]).add(Cond[2]).addMBB(TBB);
    if(FBB) { BuildMI(&MBB, DL, get(Warp32::JMP)).addMBB(FBB); ++Count; }
  }
  if(Bytes) *Bytes=4*Count;
  return Count;
}
bool Warp32InstrInfo::reverseBranchCondition(SmallVectorImpl<MachineOperand> &Cond) const {
  if(Cond.size()!=3 || !Cond[0].isImm()) return true;
  unsigned Op=Cond[0].getImm();
  if(Op!=Warp32::BEQ && Op!=Warp32::BNE) return true;
  Cond[0].setImm(Op==Warp32::BEQ ? Warp32::BNE : Warp32::BEQ);
  return false;
}
void Warp32InstrInfo::copyPhysReg(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
    const DebugLoc &DL, MCRegister Dest, MCRegister Src, bool Kill,
    bool RenamableDest, bool RenamableSrc) const {
  if(Dest == Warp32::V0 || !Warp32::VRRegClass.contains(Dest, Src))
    report_fatal_error("Warp32: invalid physical register copy or V0 destination", false);
  if(Dest == Src) return;
  BuildMI(MBB, I, DL, get(Warp32::ADD), Dest)
      .addReg(Src, getKillRegState(Kill && Src != Warp32::V0))
      .addReg(Warp32::V0);
}
void Warp32InstrInfo::storeRegToStackSlot(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
    Register Src, bool Kill, int FI, const TargetRegisterClass *RC, const TargetRegisterInfo *,
    Register, MachineInstr::MIFlag Flags) const {
  if(RC != &Warp32::VRRegClass || Src==Warp32::V0)
    report_fatal_error("Warp32: unsupported spill register class or V0 spill", false);
  if(!getWarp32ScratchLayout().Words)
    report_fatal_error("Warp32: scratch is not configured for register spilling", false);
  auto &MF=*MBB.getParent();
  auto &MFI=MF.getFrameInfo();
  auto *MMO=MF.getMachineMemOperand(MachinePointerInfo::getFixedStack(MF, FI),
      MachineMemOperand::MOStore, MFI.getObjectSize(FI), MFI.getObjectAlign(FI));
  DebugLoc DL=I==MBB.end() ? DebugLoc() : I->getDebugLoc();
  BuildMI(MBB, I, DL, get(Warp32::STORE)).addFrameIndex(FI)
      .addReg(Src, getKillRegState(Kill)).addMemOperand(MMO).setMIFlag(Flags);
}
void Warp32InstrInfo::loadRegFromStackSlot(MachineBasicBlock &MBB, MachineBasicBlock::iterator I,
    Register Dest, int FI, const TargetRegisterClass *RC, const TargetRegisterInfo *,
    Register, MachineInstr::MIFlag Flags) const {
  if(RC != &Warp32::VRRegClass || Dest==Warp32::V0)
    report_fatal_error("Warp32: unsupported reload register class or V0 destination", false);
  if(!getWarp32ScratchLayout().Words)
    report_fatal_error("Warp32: scratch is not configured for register spilling", false);
  auto &MF=*MBB.getParent();
  auto &MFI=MF.getFrameInfo();
  auto *MMO=MF.getMachineMemOperand(MachinePointerInfo::getFixedStack(MF, FI),
      MachineMemOperand::MOLoad, MFI.getObjectSize(FI), MFI.getObjectAlign(FI));
  DebugLoc DL=I==MBB.end() ? DebugLoc() : I->getDebugLoc();
  BuildMI(MBB, I, DL, get(Warp32::LOAD), Dest).addFrameIndex(FI)
      .addMemOperand(MMO).setMIFlag(Flags);
}
