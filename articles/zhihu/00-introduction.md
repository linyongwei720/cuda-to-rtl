# 从 CUDA 到 RTL（0）：一行 CUDA 加法，怎样走到 GPU 电路里？

写过 CUDA 的人，大概都见过这样一行代码：

```cpp
c[i] = a[i] + b[i];
```

它很容易读懂：取出两个数，相加，再保存结果。

但如果继续问下去，事情就开始变得有意思了：GPU 怎么知道 i 是多少？最后一组线程不够 32 个元素时，会不会读到数组外面？编译器生成的指令存在哪里？RTL 又怎么认识这些指令？

这个系列准备沿着一个小项目，把这些问题连接起来。

项目叫 **cuda-to-rtl**。我们用一个 Vector Add 贯穿 CUDA 源码、LLVM IR、GPU 汇编和 RTL 执行。你可以先阅读，也可以下载源码，把同一个例子实际跑起来。

项目地址：[Gitee · cuda-to-rtl](https://gitee.com/linyongwei/cuda-to-rtl)。

## 先明确我们要追踪的程序

系列中的内核很短：

```cpp
__global__ void vector_add(const unsigned *a,
                          const unsigned *b,
                          unsigned *c,
                          unsigned n) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        c[i] = a[i] + b[i];
}
```

这段程序里已经包含了几个关键问题：每个线程负责哪个元素，数组地址怎么算，边界条件怎样影响读取和写入，以及加法最终在哪里发生。

选择 Vector Add，是因为它足够小。我们可以把中间文件完整保留下来，对着实际生成物解释每一步，不必先跨过复杂算法才能看见编译器和硬件。

## 这条链路里有两类工作

一类是编译。程序需要从 CUDA 变成目标 GPU 能执行的指令。

另一类是运行。即使已经有了指令，仍要准备输入、传递参数、启动电路，再把结果送回主机。

把这两类工作放到一张图中，整个系列的范围就清楚了。

```mermaid
flowchart TB
    CU["同一个 vector_add.cu"]
    CU --> KERNEL["GPU 内核"]
    CU --> HOST["CPU 主机程序"]
    KERNEL --> AST["Clang 带类型语法树"]
    AST --> IR["项目转换器生成 Warp32 LLVM IR"]
    IR --> ASM["LLVM Warp32 后端生成汇编"]
    ASM --> HEX["汇编器生成指令镜像"]
    HOST --> EXE["Clang 编译为 CPU 可执行程序"]
    EXE --> RUNTIME["项目 CUDA runtime<br/>准备数据和启动参数"]
    HEX --> RUNNER["RTL 运行器与测试环境"]
    RUNTIME --> RUNNER
    RUNNER --> GPU["GPU RTL 取指、译码、执行"]
    GPU --> RESULT["读回 RAM，交给主机核对"]
```

这里有一个值得先说明的关系：GPU 电路由我们用 SystemVerilog 预先实现，编译器为这套电路生成指令。这个项目研究的是程序怎样进入一台既有机器并运行。

默认 CUDA 编译路线也有自己的实现细节：先由 Clang 输出带类型的语法树，再由项目转换器产生 Warp32 LLVM IR，之后进入真正的 LLVM 目标后端。这一步会在后面的文章中单独拆开。

## 为什么从硬件开始讲

如果一开始就看 LLVM 后端，很快会遇到寄存器类、指令选择、伪指令、调用约定等术语。

这些术语都在描述一台具体机器。先知道这台机器有哪些寄存器、怎样取指、怎样读内存，再看编译器的选择，才容易理解每一条规则要解决什么问题。

因此，正式的第一篇先介绍课程使用的 GPU 硬件：一个共享 PC、32 条 lane、每条 lane 的寄存器，以及分成 32 个 bank 的同步 RAM。

第二篇介绍它能执行的指令。等你能读懂 ADD、LOADG、SETMASK，再回过头看 CUDA 的边界判断，就能找到软件和硬件之间的连接点。

## 我们会用 37 个元素追踪边界

如果数组刚好有 32 个元素，所有 lane 都有效，边界问题容易被隐藏。

所以系列经常使用 n=37：第一组处理 0～31，第二组只剩 32～36 这 5 个元素。最后 27 条 lane 的条件为假，不应该产生数组读取或写入。

这个例子既能观察并行计算，也能检验条件有没有真正落到访存控制上。

当前固定快照中，CUDA 内核生成 31 条 Warp32 指令。默认单 warp 模式顺序执行两个 block，每个 block 的内核周期是 35，合计 70。实际 lane 访存合计读取 74 个字、写入 37 个字。

这些数字对应本项目的特定程序和配置。它们统计内核执行，不能用来代替真实 GPU 性能、主机传输耗时或 FPGA 工作频率。后面会拿日志解释这些计数从哪里来。

## 能不能先运行，再慢慢理解

可以。仓库提供两种入口。

第一种使用保存的汇编镜像重新组装并执行 RTL，只需 Python 和 Icarus Verilog。它适合先观察结果，不必马上构建 LLVM。

```powershell
git clone https://gitee.com/linyongwei/cuda-to-rtl.git
cd cuda-to-rtl
python scripts/lesson.py check
python scripts/lesson.py rtl --n 37
```

Windows 默认在 C:\iverilog\bin 查找模拟器，其他位置可以通过参数指定。详细环境说明放在仓库，正文先把执行链路解释清楚。

第二种入口从 CUDA 源码重新编译，执行真实的 CPU 主机程序，再经过项目 runtime 启动 RTL。它需要 Windows、WSL 和包含 Warp32 后端的固定 LLVM/Clang 20.1.8 工具链。

这两种运行都执行硬件 RTL；只有第二种会证明本次 CUDA 源码已经重新进入完整编译链。

## 这个系列适合谁

如果你能读懂简单的 C 数组访问，想知道 GPU 的线程模型怎样与指令、电路联系起来，可以从这里开始。接触过数字电路或 LLVM 的读者，也可以借同一个例子补齐另一侧的知识。

目前项目验证的是 RTL 仿真和受支持的 CUDA 源码子集。我们还没有把这里的记录写成 FPGA 板级性能或完整 CUDA 生态兼容的结论。每一篇都会尽量区分“已经运行并观察到的行为”和“后续还要做的工作”。

你可以带着一个问题进入下一篇：当 GPU 执行 ADD 时，32 条 lane 到底共用了什么，又各自保存了什么？

下一篇：《从 CUDA 到 RTL（1）：先看硬件，一颗 32 lane 的 GPU 到底由什么组成？》

源码与验证依据：[项目首页](https://gitee.com/linyongwei/cuda-to-rtl)、[验证记录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/validation.md)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [下一篇：第 1 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/01-hardware.md)
