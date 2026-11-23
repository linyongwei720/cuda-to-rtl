add_llvm_component_library(LLVMWarp32Desc
  Warp32MCTargetDesc.cpp
  Warp32InstPrinter.cpp
  LINK_COMPONENTS MC Support Warp32Info
  ADD_TO_COMPONENT Warp32
)
