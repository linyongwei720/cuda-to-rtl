add_llvm_component_group(Warp32)
set(LLVM_TARGET_DEFINITIONS Warp32.td)
tablegen(LLVM Warp32GenRegisterInfo.inc -gen-register-info)
tablegen(LLVM Warp32GenInstrInfo.inc -gen-instr-info)
tablegen(LLVM Warp32GenSubtargetInfo.inc -gen-subtarget)
tablegen(LLVM Warp32GenDAGISel.inc -gen-dag-isel)
tablegen(LLVM Warp32GenAsmWriter.inc -gen-asm-writer)
add_public_tablegen_target(Warp32CommonTableGen)
add_llvm_target(Warp32CodeGen
  Warp32TargetMachine.cpp
  Warp32SIMT.cpp
  Warp32Subtarget.cpp
  Warp32RegisterInfo.cpp
  Warp32InstrInfo.cpp
  Warp32FrameLowering.cpp
  Warp32ISelLowering.cpp
  Warp32ISelDAGToDAG.cpp
  Warp32AsmPrinter.cpp
  LINK_COMPONENTS
  Analysis AsmPrinter CodeGen CodeGenTypes Core MC SelectionDAG Support Target
  Warp32Desc Warp32Info
  ADD_TO_COMPONENT Warp32
)
add_subdirectory(TargetInfo)
add_subdirectory(MCTargetDesc)
