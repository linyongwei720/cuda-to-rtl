# 06 · 从 CUDA 源码重新编译并运行

这是进阶路线。先完成轻量 RTL 运行，再准备编译器，能减少同时排查多个环境问题的负担。

## 支持范围与环境

完整主机 runtime 桥接目前以 Windows + WSL Ubuntu 24.04 为入口。Windows 安装 Python 3.10+、PowerShell 7 和 Icarus；WSL 需要 Python 3.12、CMake、Ninja、GCC/G++、Git 和 tar。

WSL 首次安装尚未完成时，可在 Windows 终端执行以下命令，并按系统提示完成发行版初始化：

```powershell
wsl --install -d Ubuntu-24.04
wsl -l -v
```

在 WSL Ubuntu 中准备构建依赖：

```bash
sudo apt update
sudo apt install build-essential cmake ninja-build git python3
```

工具链固定为 LLVM/Clang 20.1.8，tag、commit 和归档 SHA256 记录在 [toolchain.lock.json](../engine/compiler/toolchain.lock.json)。普通系统 llc 不包含 Warp32 目标，不能直接替代。全新构建会下载归档并编译 LLVM/Clang，需要较长时间；建议至少预留 10 GB 磁盘空间，并按机器内存调整并行数。

## 构建独立工具链

从仓库根目录的 PowerShell 7 执行：

```powershell
.\scripts\setup-toolchain.ps1 -Jobs 4
```

脚本依次执行：校验并准备固定 LLVM；应用 Triple/intrinsic 补丁和 Warp32 后端覆盖层；构建 Warp32 llc；准备并构建 Clang 的 CUDA 主机/设备前端组件。

默认将 Linux 源码和构建放在当前 WSL 用户的：

```mermaid
flowchart LR
    ROOT["~/cuda-to-rtl-toolchain/llvm-20.1.8/"] --> SOURCE["source/<br/>固定 LLVM 源码与 Warp32 覆盖层"]
    ROOT --> BUILD["build/"]
    BUILD --> BIN["bin/"]
    BIN --> LLC["llc<br/>包含 Warp32 目标"]
    BIN --> CLANG["clang++<br/>CUDA 前端与主机编译"]
```

下载缓存位于仓库 downloads/，不会提交。未知来源的已有源码树会被拒绝覆盖。不要把它指向日常开发中有手工修改的 LLVM 树。

可覆盖路径：

```powershell
.\scripts\setup-toolchain.ps1 -Jobs 4 `
  -ToolchainRoot /home/your-user/cuda-to-rtl-toolchain/llvm-20.1.8 `
  -ArchivePath D:/Toolchains/downloads/llvmorg-20.1.8.tar.gz
```

## 编译并启动

```powershell
python scripts/lesson.py cuda --n 37
```

默认使用上面独立工具链目录。如果已有本项目兼容的固定 SDK，可显式指定它，编译步骤只调用工具，不自动修改或重建它：

```powershell
python scripts/lesson.py cuda --n 37 `
  --toolchain-root /home/your-user/your-sdk/llvm-20.1.8
```

这里是 Linux 根目录，目录下应存在 build/bin/llc 和 build/bin/clang++；不是 Windows 路径，也不是 bin 目录本身。

## 按生成顺序查看文件

```mermaid
flowchart LR
    ROOT["build/cuda/n37/"] --> SOURCE["source.cu<br/>本次源码快照"]
    ROOT --> AST["device.ast.json<br/>Clang 带类型语法树"]
    ROOT --> IR["kernel.ll<br/>生成的向量 IR"]
    ROOT --> BACKEND["backend/"]
    BACKEND --> ASM["program.s<br/>LLVM 汇编"]
    BACKEND --> HEX["program.hex<br/>ROM 镜像"]
    BACKEND --> ABI["kernel-abi.json<br/>启动签名"]
    ROOT --> MODULE["module.json<br/>runtime 模块元数据"]
    ROOT --> HOST["host.cu / host.o<br/>主机程序与注册代码"]
    ROOT --> RUNTIME["runtime/.../launch-*/<br/>两轮启动的输入、RAM、波形与报告"]
    ROOT --> REPORT["report.json<br/>总状态与阶段命令"]
```

编译器可以重排独立读取、复用寄存器。课程快照固定记录当前 O2 生成物；自己的构建需要先确认配置一致，再比较汇编，不应仅凭寄存器分配不同判为错误。

## 遇到失败时

先看 report.json 的 stage 和 error，再打开对应阶段日志。缺少 Warp32 target 应回到后端构建；缺少 clang++ 应检查 Clang 构建；Missing simulator tool 则指定 --iverilog-bin。旧目录里残留的 HEX 不代表本次编译成功。

仓库的验证记录会区分“重用已有固定 SDK 的新编译”和“从零构建 LLVM”。没有执行过的构建步骤不会当作已验证结果，见 [验证记录](validation.md)。

下一步：[练习](07-exercises.md)。构建脚本为什么要修改 Triple、同步后端和生成 TableGen 表，见 [LLVM 后端接入详解](08-llvm-backend.md)。
