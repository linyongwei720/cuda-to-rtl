# LLVM 20.1.8 Warp32 集成补丁

来源固定为 `compiler/toolchain.lock.json` 中的官方 tag/commit/source archive。
本目录的补丁只适用于项目专用 LLVM 源码树，不适用于已有 LLVM 23/ROCm 工作区。

- `llvm-20.1.8-warp32-triple.patch`：扩展 Triple.h/Triple.cpp，为 Warp32 定义独立架构枚举、解析、名字、32 位指针及 little-endian 属性。
- `llvm-20.1.8-warp32-triple.files.json`：两个上游文件应用前/后的 SHA256，防止覆盖未知修改。
- `llvm-20.1.8-warp32-intrinsics.patch` 及其 `.files.json`：为 Intrinsics.td 和 IR/CMakeLists.txt 添加 intrinsic 定义与枚举表生成，独立校验两个文件的应用前/后 SHA256。
- `compiler/llvm-ir/IntrinsicsWarp32.td` 同步到专用源码 llvm/include/llvm/IR，复制来源哈希记录在 `.warp32-ir-overlay.json`。
- 完整 Target 实现来自 `compiler/llvm-target/Warp32/`，复制到专用源码的 llvm/lib/Target/Warp32。
- 构建通过 `LLVM_EXPERIMENTAL_TARGETS_TO_BUILD=Warp32` 加入目标，不修改上游稳定目标清单。

`tools/apply_llvm_overlay.py` 检查源码来源标记、两个独立补丁组的上游文件哈希和之前覆盖层清单。
因此可从已完成任务 5 的源码安全增量升级到任务 6，也可从全新固定版本源码应用两个补丁。
重复应用是幂等的，内容相同时不更新时间戳；检测到手工修改时失败，不自动覆盖。
覆盖层的源码、补丁和辅助脚本应一起版本管理；不要直接修改 LLVM 树中的 Warp32 副本。
旧覆盖层中已移除但仍残留的文件不会自动删除，因此删除/改名时需显式审查源树和 CMake 列表。

这是本地实验目标，未上游合并。Triple 枚举追加在已有枚举后，不改变上游已有架构数值。
当前默认 ELF 只是 LLVM 内部 section/object-lowering 的基础设施选择，不代表已经支持 ELF 对象输出。
目标仅允许平坦汇编输出；机器码由项目的独立汇编器生成。
