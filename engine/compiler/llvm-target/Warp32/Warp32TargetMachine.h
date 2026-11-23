// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include "Warp32Subtarget.h"
#include "llvm/CodeGen/CodeGenTargetMachineImpl.h"
namespace llvm {
class Warp32TargetMachine : public CodeGenTargetMachineImpl {
  std::unique_ptr<TargetLoweringObjectFile> TLOF;
  Warp32Subtarget Subtarget;
public:
  Warp32TargetMachine(const Target &, const Triple &, StringRef, StringRef,
      const TargetOptions &, std::optional<Reloc::Model>, std::optional<CodeModel::Model>,
      CodeGenOptLevel, bool);
  ~Warp32TargetMachine() override;
  const Warp32Subtarget *getSubtargetImpl(const Function &) const override { return &Subtarget; }
  TargetLoweringObjectFile *getObjFileLowering() const override { return TLOF.get(); }
  TargetPassConfig *createPassConfig(PassManagerBase &) override;
  TargetTransformInfo getTargetTransformInfo(const Function &) const override;
  bool addPassesToEmitFile(PassManagerBase &, raw_pwrite_stream &, raw_pwrite_stream *,
      CodeGenFileType, bool = true, MachineModuleInfoWrapperPass * = nullptr) override;
};
FunctionPass *createWarp32ISelDag(Warp32TargetMachine &, CodeGenOptLevel);
}
