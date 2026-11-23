// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
#pragma once
#include <optional>
namespace llvm {
class BasicBlock; class CallInst; class Function; class FunctionPass; class PHINode;
struct Warp32SIMTRegion {
  const BasicBlock *Header, *Then, *Else, *False, *Join, *Continue;
  const CallInst *SplitCall, *ElseCall, *JoinCall;
};
std::optional<Warp32SIMTRegion> getWarp32SIMTRegion(const Function &);
bool isWarp32SIMTPhi(const PHINode &, const Warp32SIMTRegion &);
FunctionPass *createWarp32SIMTPrepare();
FunctionPass *createWarp32SIMTLayout();
}
