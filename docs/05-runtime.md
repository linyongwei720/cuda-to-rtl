# 05 · 从 <<<>>> 到启动信号，再把结果送回来

编译链提供机器指令；运行链提供数据、参数和启动动作。仅有 program.hex，还不知道数组在哪里、n 是多少、要执行几个 block。

## 主机程序链接了什么

完整 cuda 路线由 Clang 将 main 和内核启动 stub 编译为 WSL 中的 CPU 可执行程序，并链接 [warp32_runtime.cpp](../engine/runtime/warp32_runtime.cpp)。API 声明在 [cuda_runtime.h](../engine/runtime/include/cuda_runtime.h)。

内核镜像、参数元数据和 runtime bridge 路径通过生成的注册代码与主机启动 stub 关联。主机运行时可据此找到真正的 GPU 程序。

## 每一步到底做什么

| CUDA 调用 | 本项目的实现行为 |
|---|---|
| cudaMalloc | 在 runtime 管理的仿真设备地址空间分配范围，记录边界 |
| cudaMemcpy H2D | 将 CPU 数组复制到主机维护的设备内存镜像 |
| kernel<<<grid,32>>> | Clang 生成的启动代码进入项目 runtime，打包参数、grid 和内存 |
| runtime bridge | 检查分配范围和 ABI，把请求交给 Windows RTL runner |
| RTL runner | 编译测试环境，上传初始 RAM 和指令，设置启动上下文，执行硬件 |
| 结果返回 | 读回 actual.hex，检查保护区域，将 RAM 内容更新回设备内存镜像 |
| cudaDeviceSynchronize | 本路径启动是同步的；接口用于完成/错误状态检查，不表示异步并发已实现 |
| cudaMemcpy D2H | 从更新后的设备内存镜像复制到 CPU 输出数组 |
| CPU 核对 | 对每个 c[i] 比较 a[i]+b[i]，两组都正确才打印 HOST PASS |

这里的 H2D/D2H 不代表 PCIe 实测。仿真桥接通过文件和进程调用协调 WSL 主机程序与 Windows Icarus。

## 参数怎样进入硬件

ABI2 最多提供 8 个 32 位参数槽。该内核使用前四个：

```mermaid
flowchart LR
    ARGS["launch_args<br/>256 位启动参数"] --> S0["slot 0：A<br/>输入 a 的字节地址"]
    ARGS --> S1["slot 1：B<br/>输入 b 的字节地址"]
    ARGS --> S2["slot 2：C<br/>输出 c 的字节地址"]
    ARGS --> S3["slot 3：n<br/>逻辑元素数"]
    ARGS --> REST["slot 4～7<br/>本例未使用"]
```

这些值被放入 256 位 launch_args，同时提供 launch_block_idx、launch_grid_dim。核心接收 start 时锁存它们，本 block 执行期间保持不变。SREG selector 0～3读取参数；selector 8读取当前 block 编号。

本课程固定单 warp：host/testbench 依次启动各 block，每次重置核心上下文，数据 RAM 保留。GPU 内核无需把 n 或指针编成常量，所以同一份镜像可以运行 n=1/37/65 等不同输入。

## 两条入口的差别

`lesson.py rtl` 直接生成 manifest 和数据文件，使用保存的汇编运行 RTL。它绕过 CUDA 主机程序，适合先理解指令和电路。

`lesson.py cuda` 从 CUDA 重编译，执行真正的 CPU main，经过项目 CUDA runtime、bridge 和 RTL。正常输入与溢出输入的结果由 main 独立核对。

两条路线都执行 RTL；只有后一条能证明本次修改的 CUDA 源码已经重新生成并启动。对应的报告会明确标明入口，不能把快照重放称为本次重新编译 CUDA。

下一步：[构建完整链路](06-build.md)。
