add_llvm_component_library(LLVMWarp32Info
  Warp32TargetInfo.cpp
  LINK_COMPONENTS MC Support
  ADD_TO_COMPONENT Warp32
)
