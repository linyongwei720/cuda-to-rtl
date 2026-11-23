# 本仓库验证记录

验证日期：2026-11-23。证据按入口分别记录，避免混淆保存镜像的执行与 CUDA 重新编译。

## 已执行：新仓库内的完整 CUDA 路线

```powershell
python scripts/lesson.py cuda --n 37 --toolchain-root <existing-pinned-sdk>
```

这里的 `<existing-pinned-sdk>` 代表本机已有的 LLVM/Clang 20.1.8 Warp32 专用工具链根目录，不是可直接复制的实际路径。

本次从新仓库的 CUDA 源码开始，真实执行 Clang AST、项目 IR 转换、llc、汇编、CPU main、runtime bridge 和 Icarus RTL。N=37 的普通与溢出两次启动均通过：每次两个 block、合计 70 周期、74 个 lane 字读取、37 个 lane 字写入。另执行 N=65：每次三个 block、105 周期、130 个字读取和 65 个字写入。两种长度均输出 HOST PASS。

两种长度生成的 IR（统一换行后）、汇编和 HEX 与教学快照一致。这说明长度由运行时参数传入，没有为每种 n 特化指令镜像。

生成物位于 build/cuda/n37/。它们含本机绝对路径和较大的波形，因此不提交；仓库内保存可复现命令、固定教学快照和精简验证摘要。

## 轻量 RTL 边界验证

入口：

```powershell
python scripts/verify.py
```

脚本已实际通过：静态快照检查，n=1/32/37/65/96 的普通与溢出数据共 10 次 RTL 仿真，以及 1 次必须失败的错误程序。错误程序将加法改成减法，仿真产生 Output/guard mismatch，入口非零退出且总报告为 FAIL。

固定汇编的检查不代表重新执行 CUDA 编译。本机原始证据在 build/verification/report.json 及其各用例目录；可提交的精简摘要见 [validation.json](validation.json)。

## 干净克隆检查

在首次提交之后，从 Git 新克隆一份目录，实际重新通过 check、rtl --n 37 和 cuda --n 37。完整 CUDA 路线仍显式重用已有固定 SDK；两组主机启动均通过。这验证了课程入口能够从克隆后的相对目录找到源码、工具、RTL 与测试环境，没有依赖原 Warp32 工程的源码目录。

## 本次验证的边界

- 使用已有固定 SDK 做新编译，没有从空目录重新构建整套 LLVM/Clang。setup-toolchain.ps1 及构建源码已提供，但该耗时路径不冒充本次已执行结果。
- Windows Python 3.13、Icarus、WSL Ubuntu 24.04 是本次实测环境。Linux 的轻量入口按 PATH 查找模拟器；本次没有单独验证 Linux 原生环境。
- 没有板级 FPGA、PCIe/外存实测、资源/Fmax 或完整 CUDA SDK 兼容性声明。
- 本例的 70 周期只统计内核执行，不包含编译、主机数据准备、仿真器启动和 RAM 上传/读回时间。

## LLVM 后端教学补充

执行 scripts/inspect-backend.py，重用固定 SDK，对同一份 vector_add.ll 分别导出 finalize-isel、virtregrewriter、postrapseudos 三个停止点。三个阶段均真实运行，并检查了虚拟/物理寄存器、两条 GLOBAL_LOAD 及展开后的三个访存指令束。

发布的 MIR 函数体摘录与本次生成物逐字节一致，哈希和配置记录在 [backend/provenance.json](../examples/vector_add/backend/provenance.json)。完整 MIR 和原始命令留在 build/backend-walkthrough/。另以不存在的 SDK 验证失败路径：命令报错且 report.json 保持 FAIL。

这次补充没有修改 engine 中的编译器或 RTL；运行的是编译器中间阶段检查，不将其计为新的硬件仿真次数。lesson.py check 已增加三份 MIR 摘录的哈希与输入 IR 绑定检查。

## 硬件与 ISA 前置教程

新增两篇预备章节，并将课程导航调整为先硬件架构、再指令集、再运行例子与 CUDA/LLVM。硬件参数、掩码、上下文和内存接口按当前打包的 tiny_gpu、banked_bram、ROM 及 testbench 源码逐项核对。

指令集页的 10 个示例编码均已调用实际汇编器比对通过。每 block 35 周期、2 个指令等待周期和 2 个 LOAD 写回周期，以及两组 block 的读写数量，与已有真实 RTL 日志核对一致。文档链接和固定快照检查通过；未修改或重新验收其他指令扩展，不新增硬件执行次数。

## Mermaid 图示统一

全仓库 Markdown 中的图示统一为 Mermaid，包含硬件、状态机、编译流程、目录层次、参数结构、地址换算和指令字段布局。此次将 8 个文件中的 14 处文本图转换为 Mermaid，加上原有 2 图，共 16 图。

16 个 Mermaid 代码块均已通过本地 Mermaid CLI 实际渲染，生成 PNG 后抽查了完整编译链路、目录结构和字段布局。渲染文件与临时依赖仅保存在忽略的 build/ 下；仓库提交 Mermaid 源码，数据示例、公式、命令和日志仍保留为可复制文本。渲染版本与数量记录在 validation.json，文档链接及固定快照检查通过。

## 知乎系列草稿

articles/zhihu/ 新增系列规划、两篇完整正文草稿及发布准备说明。文章中的源码引用映射到仓库实际文件，运行数据沿用已有验证结果；未新增 CUDA/RTL 功能或执行次数。草稿内外链中的项目文件路径、内部相对链接及本机私有路径检查通过。

两篇正文新增 3 个 Mermaid 图，均已实际渲染通过，硬件结构图已目视检查。加上前轮已渲染且未修改的 16 图，目前仓库共 19 个 Mermaid 图。文章状态为草稿，没有创建知乎帖子或安排自动发布。

## 知乎完整系列

第 0～11 篇共 12 篇完整正文均已完成，所有目录项已连接到真实文件，各篇已加入上一篇、下一篇和系列目录的 Gitee 导航。新增第 2～11 篇覆盖指令集、运行、CUDA、IR、汇编、LLVM 后端、runtime、周期和实验验证，不再保留选题占位稿。

本轮检查了 12 篇的编号、正文结构、内部导航与项目文件引用。第 6 篇所有汇编片段按顺序重新组装，确认与保存的 31 条指令一致；第 3 篇 c[36]/c[37] 的示例与实际 RAM 读回一致。文章使用已有执行记录，没有新增硬件执行次数；减法 CUDA 改造明确作为读者后续练习，没有列为已完成验收。

全部 13 个文章 Mermaid 图均已实际渲染，新增 10 图加上此前图源后，仓库当前共 29 个 Mermaid 图。正文已经写完，知乎发布状态仍为未发布。
