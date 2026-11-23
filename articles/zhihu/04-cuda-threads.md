# 从 CUDA 到 RTL（4）：37 个元素，为什么要启动 64 个 CUDA 线程？

运行例子时，数组长度是 37，日志却显示两个 block。源码中的启动语句也明确写着每 block 32 个线程。

看起来多出来的 27 个线程，正好帮助我们理解 CUDA 的索引和边界条件。先把每个线程要做的工作算清楚，再看硬件怎样保持同样的含义。

## 线程拿到的 i 不是天然存在的

内核第一句是：

```cpp
unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
```

blockIdx.x 是当前 block 的编号；blockDim.x 是每个 block 的线程数；threadIdx.x 是 block 内部的编号。

本项目这条路径将 blockDim 固定为 32。于是 block 0 的 i 是 0～31，block 1 的 i 是 32～63。内核中的数组访问使用这个计算出的 i。

启动语句为：

```cpp
vector_add<<<(n + 31) / 32, 32>>>(da, db, dc, n);
```

左边指定 block 数，右边指定每个 block 的线程数。对非零 n，整数表达式 (n+31)/32 就是向上取整 n/32。

## 用一张表算完 N37

| blockIdx.x | threadIdx.x | i | 行为 |
|---:|---|---|---|
| 0 | 0～31 | 0～31 | 读取两个输入，写一个结果 |
| 1 | 0～4 | 32～36 | 读取两个输入，写一个结果 |
| 1 | 5～31 | 37～63 | 条件为假，不访问数组 |

核函数中真正保护边界的是：

```cpp
if (i < n)
    c[i] = a[i] + b[i];
```

如果漏掉这个条件，多启动的线程也会尝试使用自己的 i，存在越界访问。按组启动足够多线程，只解决覆盖问题；边界条件才决定哪些线程有合法工作。

## 线程和 lane 怎样对应

在课程配置中，一个 block 恰好对应 32 条 lane。threadIdx.x 由 LANEID 指令产生，blockIdx.x 从启动上下文读取。

```mermaid
flowchart TB
    LAUNCH["grid=2，block=32，n=37"] --> B0["block 0：索引 0～31"]
    LAUNCH --> B1["block 1：索引 32～63"]
    B0 --> M0["32 条 lane 有效<br/>32 次输出写入"]
    B1 --> M1["lane 0～4 有效<br/>5 次输出写入"]
    B1 --> OFF["lane 5～31 条件为假<br/>不产生数组访存"]
```

这张图展示工作划分，不表示两个 block 同时运行。当前 tiny_gpu 只驻留一个 warp，测试环境依次启动两个 block；每次提供相应的 block 编号和相同的参数。

共享 PC 意味着同一 warp 的 lane 执行相同指令序列。条件不同的 lane 通过 active_mask 控制访存，不能据此想象每条 lane 都有一套独立跳转程序。

## 同一个 .cu 文件里，还有 CPU 程序

理解 CUDA 时容易只看核函数，但这个例子的 main 也很重要。

CPU 先用 malloc 分配主机数组，再通过 cudaMalloc 取得设备地址。它填入两组测试输入，通过 cudaMemcpy 准备设备数据，执行内核启动，最后把结果取回来逐项检查。

| 代码 | 谁负责执行 |
|---|---|
| main 中的 for 循环与输入初始化 | CPU |
| cudaMalloc、cudaMemcpy、启动调用 | CPU 调用项目 runtime |
| __global__ vector_add 的计算 | 编译为 Warp32 指令后由 RTL 执行 |
| c[i] 与 a[i]+b[i] 的结果比较 | CPU |

结果检查在 CPU 上做，并不意味着 GPU 运算也在 CPU 上做。两者的作用分别是计算与独立核对。

## 为什么测试普通输入和溢出输入

第一轮输入为 a[i]=17*i+3，b[i]=31*i+7。结果应为 48*i+10，方便挑一个元素手算。

第二轮输入为 a[i]=0xffffffff-i，b[i]=i+2。两者相加得到 0x100000001，保存到 32 位 unsigned 后为 1。

因此，第二轮的所有有效输出应为 1。这个例子既检查数组加法，也检查主机参考和 GPU 是否采用一致的 32 位回绕语义。

## 参数变化，程序可以不变

n 是内核运行参数。将 37 改成 65，需要启动三个 block，但可以继续执行相同的指令镜像。

N65 的三组索引是 0～31、32～63、64～95，最后只有一条 lane 有效。现有完整 CUDA 路线已验证这两种长度，生成的汇编和 HEX 相同。

这正是启动上下文的作用：指令描述如何计算，n 和 block 编号决定本次处理哪些数据。

## 这些结论属于哪一层

grid、block、thread 是源码中的工作组织方式；32 lane、一个共享 PC 是本教学硬件的具体实现。理解映射很重要，也要保留这两个层次的区别，避免把项目的固定配置当成所有 CUDA 设备的要求。

下一篇进入 LLVM IR，看看线程索引如何变成向量，if 又如何变成 32 个条件值。

完整源码：[vector_add.cu](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/examples/vector_add/vector_add.cu)、[运行记录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/validation.md)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 3 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/03-first-run.md) · [下一篇：第 5 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/05-llvm-ir.md)
