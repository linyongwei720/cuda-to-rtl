# cuda-to-rtl：从一行加法看懂 GPU 执行

> 从 `c[i] = a[i] + b[i]` 出发，逐步观察 CUDA、LLVM IR、Warp32 汇编、机器指令与 RTL 仿真之间的对应关系。

仓库：[Gitee · linyongwei/cuda-to-rtl](https://gitee.com/linyongwei/cuda-to-rtl)

知乎系列《从 CUDA 到 RTL：用一个 Vector Add 看懂 GPU》已完成第 0～11 篇共 12 篇完整正文草稿。[打开系列目录](articles/zhihu/README.md)，从硬件、指令集一路读到 CUDA、LLVM、runtime 和实验验证。

本项目面向刚接触 GPU、编译器或数字电路的读者。你可以先运行一个例子，再逐步理解每个文件；不要求先读完 LLVM 源码。最终目标是能回答：**一行 CUDA 代码怎样变成一组硬件指令，输入又怎样进入电路并得到结果？**

教学硬件是 Warp32：每组 32 条 lane 共用一条指令，每条 lane 保存自己的数据。课程固定使用单 warp、每 block 32 线程、INT32 和片上 BRAM。现有证据是 Icarus Verilog 中的真实 RTL 仿真；FPGA 器件、板级运行、频率和带宽尚未验证。

## 先认识硬件，再看编译器

推荐顺序：**RTL 架构 → 指令集 ISA → 跑通例子 → CUDA → LLVM IR → 汇编逐行对照 → 执行与 LLVM 后端。**

```mermaid
flowchart LR
    ROM["指令 ROM"] --> CONTROL["共享取指、译码与控制"]
    CONTROL --> LANES["32 条 lane<br/>独立寄存器与计算逻辑"]
    LANES <--> RAM["32 bank 同步数据 RAM"]
    HOST["testbench<br/>上传、启动、读回"] <--> RAM
    HOST -->|启动参数| CONTROL
```

课程运行的核心有一个共享 PC、每 lane 8 个 32 位寄存器、64 字指令 ROM 和 1024 字数据 RAM。`ADD V3,V1,V2` 表示有效 lane 各自相加；`active_mask` 决定哪些 lane 能更新结果或访问数组。CUDA 并不生成这套电路，而是通过编译器产生它能执行的指令。

先读 [预备一：RTL 硬件架构](docs/00-hardware-architecture.md)，认识模块、接口、bank、掩码和执行状态；再读 [预备二：指令集](docs/00-instruction-set.md)，理解 SREG、LOADG、ADD 等指令及其编码。之后再看 LLVM，就能知道编译器在为怎样的机器生成程序。

## 从哪里开始

| 你的目标 | 入口 | 需要准备什么 |
|---|---|---|
| 先认识硬件和指令 | [RTL 架构](docs/00-hardware-architecture.md) → [指令集](docs/00-instruction-set.md) | 浏览器或文本编辑器 |
| 对照 CUDA / IR / 汇编 | [逐行对照教程](docs/03-line-by-line.md) | 已了解基本寄存器、指令和掩码 |
| 跑一次真实硬件仿真 | `python scripts/lesson.py rtl` | Python 3.10+、Icarus Verilog 的 `iverilog` / `vvp` |
| 从 CUDA 源码重新编译并运行 | `python scripts/lesson.py cuda` | Windows、WSL Ubuntu 24.04、项目专用 LLVM/Clang、Icarus |

`rtl` 使用随仓库保存的汇编重新组装，再执行 RTL；它不会重新编译 CUDA。`cuda` 会实际调用 Clang、项目转换器、LLVM 后端、汇编器及主机 runtime。

## 第一次运行：先得到 PASS

```powershell
git clone https://gitee.com/linyongwei/cuda-to-rtl.git
cd cuda-to-rtl
python --version
python scripts/lesson.py check
python scripts/lesson.py rtl --n 37
```

Windows 默认在 `C:\iverilog\bin` 寻找 Icarus，再查 PATH。安装到其他位置时：

```powershell
python scripts/lesson.py rtl --n 37 --iverilog-bin C:/your-path/iverilog/bin
```

Linux 的轻量 RTL 路线使用同样的 Python 命令，并从 PATH 查找工具。Ubuntu 可先安装：

```bash
sudo apt update
sudo apt install python3 iverilog
python3 scripts/lesson.py check
python3 scripts/lesson.py rtl --n 37
```

成功时看到：

```text
PASS rtl normal: N=37, blocks=2, valid_outputs=37, lane_reads=74, lane_writes=37
PASS rtl overflow: N=37, blocks=2, valid_outputs=37, lane_reads=74, lane_writes=37
```

两组分别测试普通数值和 32 位无符号溢出。程序会检查输出、输入、填充区域和未分配区域，并核对真实访存数量。初次建议只看 PASS、N 和读写数量，完整日志保存在 `build/rtl/n37/`。

## CUDA 程序究竟做了什么

原文件：[examples/vector_add/vector_add.cu](examples/vector_add/vector_add.cu)。

```cpp
__global__ void vector_add(const unsigned *a, const unsigned *b,
                          unsigned *c, unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}
```

主机使用下面的启动配置：

```cpp
vector_add<<<(n + 31) / 32, 32>>>(da, db, dc, n);
```

对于 `n=37`：block 0 处理元素 0～31；block 1 的前 5 条 lane 处理元素 32～36，其余 lane 被边界条件屏蔽。两个 block 使用同一份程序，区别在于启动时的 block 编号。

## 完整链路

```mermaid
flowchart TB
    SOURCE["vector_add.cu"]
    subgraph DEVICE["GPU 程序编译"]
        KERNEL["GPU 内核"] --> AST["Clang 带类型 AST"]
        AST --> FRONTEND["cuda_frontend.py"]
        FRONTEND --> IR["Warp32 LLVM IR"]
        IR --> LLC["llc：Warp32 后端"]
        LLC --> ASM["program.s"]
        ASM --> ASSEMBLER["warp32_asm.py"]
        ASSEMBLER --> HEX["program.hex"]
    end
    subgraph HOST["CPU 主机程序"]
        MAIN["CPU main()"] --> CLANG["Clang 主机编译"]
        CLANG --> EXE["CPU 可执行程序"]
        EXE --> RUNTIME["项目 CUDA runtime<br/>分配地址、准备输入、打包启动"]
    end
    SOURCE --> KERNEL
    SOURCE --> MAIN
    HEX --> BRIDGE["runtime bridge / RTL runner"]
    RUNTIME --> BRIDGE
    BRIDGE --> TB["测试环境<br/>装 ROM、上传 RAM、start"]
    TB --> GPU["GPU RTL<br/>取指、译码、执行"]
    GPU --> RESULT["读回 RAM、cudaMemcpy、CPU 检查"]
```

默认 CUDA 路线由 **Clang 解析 AST，项目转换器产生 Warp32 IR**，再交给 LLVM 后端。本课程没有把 CUDA 内核转换成新电路；电路由 `engine/rtl/` 中的 SystemVerilog 预先实现，编译器为这套电路生成指令。

同一仓库里有两种“编译”：`llc` 把 LLVM IR 编译成 GPU 汇编；`iverilog` 把 RTL 和测试环境编译成仿真程序。两者的输入、输出和职责不同。

## 按顺序学习

| 次序 | 教程 | 学完能回答什么 |
|---|---|---|
| 预备 1 | [RTL 硬件架构](docs/00-hardware-architecture.md) | 核心、ROM、寄存器、RAM 怎样配合？ |
| 预备 2 | [指令集与编码](docs/00-instruction-set.md) | 指令怎样控制数据通路，操作数和地址是什么单位？ |
| 0 | [准备与第一次运行](docs/00-start.md) | 怎样找到 PASS、日志和波形？ |
| 1 | [CUDA 与主机程序](docs/01-cuda.md) | 每个线程做什么？`<<<>>>` 如何启动？ |
| 2 | [LLVM IR 入门](docs/02-llvm-ir.md) | 向量、指针、intrinsic、掩码是什么意思？ |
| 3 | [CUDA / IR / 31 条汇编逐行对照](docs/03-line-by-line.md) | 每一条指令从哪来、改写哪个值？ |
| 4 | [机器指令与 RTL](docs/04-rtl.md) | HEX 怎样装入 ROM？电路怎样读写 RAM？ |
| 5 | [runtime 与结果返回](docs/05-runtime.md) | 参数和数组怎样进入 RTL？ |
| 6 | [从源码完整编译](docs/06-build.md) | 如何准备专用 LLVM 并生成新产物？ |
| 7 | [动手练习](docs/07-exercises.md) | 怎样预测、观察并验证变化？ |
| 8 | [LLVM 后端如何接入](docs/08-llvm-backend.md) | LLVM 怎样认识 Warp32、选择指令和分配寄存器？ |

遇到术语时查 [术语表](docs/glossary.md)。本仓库已执行的验证范围和限制见 [验证记录](docs/validation.md)。

图示统一使用 Markdown 中的 Mermaid，包括架构、流程、状态机、目录层次和字段布局。后续新增图也遵循此约定；源码、命令、公式和原始输出保持可复制的代码或文本格式。

## 项目目录

```mermaid
flowchart LR
    ROOT["cuda-to-rtl/"] --> README["README.md<br/>课程入口"]
    ROOT --> LICENSE["LICENSE / NOTICE<br/>许可证与来源"]
    ROOT --> EXAMPLE["examples/vector_add/"]
    ROOT --> DOCS["docs/<br/>教程、练习、验证记录"]
    ROOT --> SCRIPTS["scripts/"]
    ROOT --> ENGINE["engine/"]
    ROOT --> BUILD["build/<br/>本机生成，Git 忽略"]
    EXAMPLE --> CU["vector_add.cu<br/>内核与主机程序"]
    EXAMPLE --> ANNOTATED["annotated.s<br/>31 条指令的注释版"]
    EXAMPLE --> MIR["backend/<br/>三个 MIR 阶段及来源"]
    EXAMPLE --> SNAP["snapshots/"]
    SNAP --> IR["vector_add.ll<br/>生成的 LLVM IR"]
    SNAP --> ASM["vector_add.s<br/>生成的汇编"]
    SNAP --> HEX["vector_add.hex<br/>64 字 ROM 镜像"]
    SNAP --> ABI["kernel-abi.json<br/>启动约定"]
    SNAP --> ORIGIN["provenance.json<br/>来源与 SHA256"]
    SCRIPTS --> LESSON["lesson.py<br/>check / rtl / cuda"]
    SCRIPTS --> SETUP["setup-toolchain.ps1<br/>准备 LLVM/Clang"]
    SCRIPTS --> INSPECT["inspect-backend.py<br/>导出 MIR"]
    SCRIPTS --> VERIFY["verify.py<br/>边界与错误检查"]
    ENGINE --> COMPILER["compiler/<br/>LLVM 后端、intrinsic、补丁"]
    ENGINE --> TOOLS["tools/<br/>转换、汇编、执行工具"]
    ENGINE --> RUNTIME["runtime/<br/>CUDA API 与主机运行库"]
    ENGINE --> RTL["rtl/<br/>GPU、ROM、RAM"]
    ENGINE --> TB["tb/<br/>测试环境"]
    ENGINE --> ESCRIPTS["scripts/<br/>工具链脚本"]
    ENGINE --> IMPORTS["IMPORTS.json<br/>来源清单与哈希"]
```

初学时按 `examples → docs → engine` 阅读。`engine` 保留原编译器的依赖结构；其中部分工具含其他功能的分支，本教学快照只承诺上述单 warp vector add 路线，未打包多 warp、FP32 或 Triton 所需的完整运行资源。

## 从 CUDA 重新生成所有中间文件

先按 [环境搭建教程](docs/06-build.md) 准备专用工具链，再运行：

```powershell
python scripts/lesson.py cuda --n 37
```

如果已有包含 Warp32 后端的固定 LLVM 20.1.8，可以显式指定它的 **WSL Linux 路径**：

```powershell
python scripts/lesson.py cuda --n 37 --toolchain-root /home/your-user/your-sdk/llvm-20.1.8
```

正常情况下输出两次 RTL PASS 和：

```text
HOST PASS N=37 normal/overflow through RTL
```

到 `build/cuda/n37/` 查看 `device.ast.json`、`kernel.ll`、`backend/program.s`、`backend/program.hex`、`module.json` 和每次启动的日志、RAM 与波形。固定快照中 31 条指令按两个 block 执行，每组输入合计 70 个内核周期；周期不包含 CPU 编译、主机传输或模拟器耗时。

只修改 `.cu` 不会改变 `rtl` 路线使用的保存镜像；验证 CUDA 修改要使用 `cuda` 路线。保留 `snapshots/` 作为对照，在 `build/` 中查看新产物。

想进一步看 LLVM 后端内部的变化，可阅读 [第 8 章](docs/08-llvm-backend.md)，并在工具链就绪后执行：

```powershell
python scripts/inspect-backend.py
```

它导出三份 MIR：指令选择后仍有虚拟寄存器和 GLOBAL_LOAD；寄存器分配后变成 V1～V7；伪指令展开后出现 MOVI、SETMASK、LOADG、MASKALL 的指令束。这个命令检查编译器中间阶段，不执行 RTL。

## 如何判断自己真的理解了

尝试在运行前回答：为什么 n=37 有两个 block？第二个 block 为什么只写 5 个结果？汇编为什么用两条 ADD 把元素偏移变成字节偏移？为什么 LOAD 前要先清零，STORE 前还要再次 SETMASK？

答案都能在逐行对照和实际日志中找到。可以执行 `python scripts/verify.py`，检查多种长度与一个必须失败的错误程序。

## 许可证

采用 Apache-2.0 WITH LLVM-exception，见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。保留导入代码中的原有声明。LLVM/Clang 的源码在选做工具链搭建时另外下载，本仓库没有包含 LLVM 构建二进制。
