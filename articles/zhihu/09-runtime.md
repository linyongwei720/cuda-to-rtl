# 从 CUDA 到 RTL（9）：<<<>>> 如何真正启动 RTL？拆开最小 CUDA runtime

编译器已经给出 program.hex。现在 CPU 执行到 vector_add<<<...>>>(...)，电路怎样拿到这份程序和数组？

这一步需要运行库。编译链回答“执行什么指令”，运行链回答“本次的数据在哪里、参数是什么、何时启动、结果怎样回来”。

项目提供了一个最小 CUDA runtime，把主机调用连接到 RTL 仿真。

## 主机和设备各得到一份什么程序

完整 cuda 路线把同一个 .cu 文件的设备部分转换成 Warp32 指令，把主机部分编译为 WSL 中的 CPU 可执行程序。

主机程序链接项目的 warp32_runtime.cpp。Clang 生成的启动 stub 与注册信息关联，runtime 据此找到内核镜像、参数描述和 bridge 路径。

因此，保留 <<<>>> 语法并不等于使用系统 NVIDIA 驱动。这里调用的是项目自己的 API 实现，设备计算最终落在 Icarus 执行的 RTL 上。

## cudaMalloc 返回的是设备地址

CPU 数组 a 和设备指针 da 不是同一类地址。malloc 给主机分配可直接访问的内存；cudaMalloc 在 runtime 管理的仿真设备地址空间里分配区域，记录大小并返回设备地址。

这个地址会作为 kernel 参数传给 GPU，不能在 CPU 中当成普通数组解引用。

runtime 同时维护设备内存镜像，保存即将上传或已经读回的数据。它是传输和状态管理的一部分；内核的数组加法仍由 RTL 完成。

## H2D 先准备镜像，启动时再上传

```cpp
cudaMemcpy(da, a, n * 4, cudaMemcpyHostToDevice);
cudaMemcpy(db, b, n * 4, cudaMemcpyHostToDevice);
```

这两次调用把输入复制到设备内存镜像。CPU 随后执行内核启动，runtime 打包本轮内存、分配记录、grid/block 配置和参数。

```mermaid
sequenceDiagram
    participant Host as CPU 主机程序
    participant Runtime as 项目 runtime
    participant Bridge as bridge / runner
    participant TB as RTL 测试环境
    participant GPU as GPU RTL 与 RAM
    Host->>Runtime: cudaMalloc、H2D、内核启动
    Runtime->>Bridge: 镜像、分配范围、参数与 grid
    Bridge->>TB: 校验请求并启动仿真
    TB->>GPU: 装 ROM、上传 RAM、start
    GPU-->>TB: 完成状态与 RAM 结果
    TB-->>Bridge: actual.hex 和执行报告
    Bridge-->>Runtime: 更新设备内存镜像
    Host->>Runtime: D2H 读取 c
    Runtime-->>Host: RTL 计算的输出数组
```

图表示调用和数据返回顺序，不是 PCIe 测量，也不承诺异步并发。

## bridge 检查什么

cuda_runtime_bridge.py 校验模块信息、参数类型、分配边界和这条受支持源码路径的访问描述，再准备 RTL runner 使用的 manifest 和数据文件。

运行后会检查受保护区域，确认输入和不允许修改的位置没有被错误写入，再把实际 RAM 内容带回设备镜像。

这些检查不等于给 RTL 添加了对象级 MMU。核心仍按自己的 RAM 范围、对齐和 scratch 规则检测访问，程序也必须正确计算索引和掩码。

在当前 Windows/WSL 路线中，bridge 通过文件与进程调用协调 WSL 主机程序和 Windows 模拟器。这是本项目明确的仿真接入方式。

## 四个参数怎样进入硬件

启动 ABI 提供八个 32 位槽，本例使用前四个。

| 槽 | 内容 | 内核怎样读取 |
|---:|---|---|
| 0 | A，a 的字节地址 | SREG ...,0 |
| 1 | B，b 的字节地址 | SREG ...,1 |
| 2 | C，c 的字节地址 | SREG ...,2 |
| 3 | n，逻辑长度 | SREG ...,3 |

测试环境将它们打包为 256 位 launch_args，另外提供当前 block 编号和 grid 大小。核心在空闲时接受 start，锁存这些上下文，并从 PC0 开始执行。

对 n=37，默认单 warp 路线先运行 block 0，再重置核心上下文并运行 block 1，数据 RAM 保留。两个 block 使用相同指令、相同数组地址与 n，仅 block 编号不同。

## HALT 之后，CPU 怎样看到 c

最后一条 HALT 结束当前 block。所有 block 完成后，测试环境经 host 端口下载 RAM，bridge 处理结果，runtime 更新设备镜像。

随后 D2H 的 cudaMemcpy 才把 c 对应的内容复制到 CPU 输出数组。

```cpp
cudaMemcpy(c, dc, n * 4, cudaMemcpyDeviceToHost);
```

main 会逐元素检查 c[i] 是否等于 a[i]+b[i]。本例有普通输入和溢出输入两轮，全部正确才打印 HOST PASS。

要区分验证层次：bridge/runner 负责执行和保护区等检查，CPU main 提供最终数值参考。完整链路需要它们都成功。

## 同步接口不等于已实现异步设备

源码调用 cudaDeviceSynchronize，但当前运行路径中的启动本身是同步完成的。这个接口用于完成及错误状态检查，不意味着已实现 streams、异步拷贝或并发 kernel 的完整语义。

同样，cudaMalloc、cudaMemcpy 的名字也不能自动带来完整 CUDA SDK 兼容。这套小 runtime 先把教学例子所需的调用和真实 RTL 连接起来。

工具链就绪后，完整运行入口是：

```powershell
python scripts/lesson.py cuda --n 37
```

下一篇会打开原始日志和波形，检查这次启动为什么统计为 70 周期，并分清 CPU 时间、仿真时间与内核周期。

源码：[warp32_runtime.cpp](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/engine/runtime/warp32_runtime.cpp)、[runtime bridge](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/engine/tools/cuda_runtime_bridge.py)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 8 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/08-registers-mir.md) · [下一篇：第 10 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/10-cycles-waveforms.md)
