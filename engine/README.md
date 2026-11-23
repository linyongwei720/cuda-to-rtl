# Warp32 教学执行基础

这里保留原 Warp32 工程的相对目录结构，供顶层课程调用。导入清单与原始文件 SHA256 在 IMPORTS.json 中；发布时文本统一为 LF，原始字节哈希另行保留。

教学入口在 ../scripts/lesson.py，CUDA 示例在 ../examples/vector_add/。不要直接依赖原脚本中的历史默认样例路径；它们属于原项目，本快照只包含课程所需内容。

已打包：单 warp tiny_gpu、INT32 legacy RAM、ABI2 启动、对应 testbench、CUDA 主机 runtime、CUDA AST 转换器、汇编器和 LLVM Warp32 后端的源码/补丁。

工具的递归 Python 导入依赖被保留，避免启动时缺模块。可选功能分支的存在不表示本仓库提供对应的多 warp、FP32、原子、SIMT、Triton 或 PTX 完整验证环境。课程只验证顶层入口公开的 vector add 路线。

rtl/int8_matrix_unit.sv 是 tiny_gpu 的结构依赖；课程不执行矩阵指令。LLVM 后端目录保留一致源码，以便从固定 LLVM 版本构建，不将实验后端裁剪成另一个不兼容目标。
