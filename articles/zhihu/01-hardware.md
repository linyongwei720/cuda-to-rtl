# 从 CUDA 到 RTL（1）：先看硬件，一颗 32 lane 的 GPU 到底由什么组成？

上一篇从一行 CUDA 加法提出了问题：它最后怎样进入电路并执行？这一篇先看执行程序的那台机器。

如果把一段汇编和两个数组交给 GPU，至少需要回答几件事：指令放在哪里，临时数据存在哪里，谁决定下一步执行什么，数组又怎样被读出来。

把这几件事理顺，后面的 CUDA 和 LLVM 就有了具体的落点。

## 我们先看这套教学硬件

这个系列使用 Warp32 工程中的 tiny_gpu 单 warp 兼容核心。课程固定为 32 条 lane、每 block 32 个线程，使用 32 位整数和片上同步 RAM。

它的主要部分可以画成下面这样。

```mermaid
flowchart TB
    TB["测试环境<br/>提供时钟、加载程序、准备输入、启动与检查"]
    ROM["指令 ROM<br/>保存 GPU 程序"]
    RAM["32 bank 数据 RAM<br/>保存输入与输出数组"]
    subgraph GPU["tiny_gpu：单 warp 核心"]
        FRONT["共享 PC、取指前端<br/>预取缓冲、当前指令寄存器"]
        CONTROL["共享译码与执行控制<br/>启动上下文、active_mask"]
        LANES["32 条 lane<br/>每条 lane 有 V0～V7 和整数计算逻辑"]
        FRONT --> CONTROL
        CONTROL --> LANES
    end
    TB -->|加载指令| ROM
    TB -->|启动与参数| CONTROL
    TB <-->|上传输入、读回结果| RAM
    ROM <-->|取指请求与返回指令| FRONT
    LANES <-->|数组读取与写入| RAM
```

ROM 保存程序，RAM 保存数组，寄存器保存执行中的临时值，核心负责按指令推进计算。

图中的测试环境负责驱动和检查电路。在 RTL 仿真中，它给出时钟、复位和输入，启动核心，再读回内存。实际的数组加法仍由 GPU RTL 中的逻辑完成。

## 一条 ADD，为什么能处理 32 对数

假设 GPU 执行这条指令：

```asm
ADD V3, V1, V2
```

先把注意力放到 lane 0。它从自己的 V1 和 V2 取出两个 32 位整数，相加后写到自己的 V3。

lane 1 也执行相同操作，但使用的是 lane 1 的数据。一直到 lane 31，都是同一条指令、各自的一对输入。

假设 V1 存着 1～32，V2 存着 33～64，那么各 lane 的结果分别为 34、36，一直到 96。对整组来说，这是一条向量加法指令。

这就是本例中 SIMD 的含义：共享指令，处理多份数据。lane 是其中一个数据位置及对应的处理通路。

## 共享的是 PC，独立的是数据

PC 保存当前程序的位置。这个核心里，一个 warp 共享 PC 和当前指令，所以 32 条 lane 一起执行 ADD，随后一起进入下一条指令。

每条 lane 并没有各自独立的 PC，可以随意跳去不同的程序位置。后面 CUDA 中的逐线程条件，需要通过掩码控制哪些 lane 生效。

而每条 lane 都有自己的寄存器数据。核心用下面的声明保存它们：

```verilog
reg [31:0] regs [0:LANES-1][0:7];
```

这行代码有两个索引：先选择 lane，再选择这一条 lane 的第几个寄存器。

从硬件角度看，每条 lane 有 8 个 32 位寄存器。从汇编角度看，把全部 lane 的同号寄存器合在一起，就得到 V0～V7 这 8 组向量寄存器。

因此，“V3”既可以指整组 32 个元素，也可以在解释某条 lane 时指其中一个元素。读代码时要知道当前在用哪个视角。

| 观察对象 | 数据量 |
|---|---|
| lane 4 的 V3 | 一个 32 位整数 |
| 整组 V3 | 32 个整数，共 128 字节 |
| 全部 lane 的 V0～V7 | 1024 字节逻辑数据容量 |

V0 还有一个编译约定：运行前复位，程序不写 V0，编译器才能把它当作零来源。硬件里 V0 本身仍可写，不能把软件约定误当成电路天然保证。

## 数组为什么不直接放在寄存器里

寄存器适合保存计算中的少量值，但输入和输出数组需要一块单独的数据存储。

课程给核心配置了 1024 个 32 位字，也就是 4 KB 数据 RAM。读取 a、b 的指令把数据装入寄存器，ADD 在寄存器之间计算，存储指令再把结果写回 RAM。

指令放在另外的 ROM 中。课程 ROM 有 64 个 32 位指令字，当前 Vector Add 使用前 31 个，其余位置补 HALT。程序位置和数组位置属于两块不同的存储空间。

理解这个区分后，再看 LLVM 输出的 LOAD、ADD、STORE 就很直观：先搬入数据，再计算，最后保存。

## 32 个 bank 怎样配合 32 条 lane

如果 32 条 lane 同时需要连续的 32 个数组元素，数据 RAM 就要提供相应的访问结构。

本项目把 RAM 分成 32 个 bank。字地址与 bank/row 的关系是：

```text
bank = word_address % 32
row  = word_address / 32
```

例如，字地址 0 在 bank 0 的第 0 行，字地址 31 在 bank 31 的第 0 行；字地址 32 回到 bank 0 的第 1 行。

| 字地址 | bank | row |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 1 | 0 |
| 31 | 31 | 0 |
| 32 | 0 | 1 |
| 33 | 1 | 1 |

这样，连续的 32 个字会落在 32 个不同 bank，能与连续向量访问配合。课程核心的这条访问路径要求统一起点加 lane 偏移，不能据此推出它支持任意离散地址的加载。

还要留意地址单位：CUDA 指针使用字节地址，RAM 接口使用字地址。一个字占 4 字节，所以字节地址 128 对应 RAM 字地址 32。后面汇编中的两次翻倍，就与这种换算有关。

## 最后 27 条 lane 怎样停止访问数组

现在回到 n=37 的例子。

block 0 处理 0～31，全部 32 条 lane 有效。block 1 的索引是 32～63，只有前 5 条 lane 满足 i<n。

核心用 32 位 active_mask 保存执行范围，一位对应一条 lane。第二个 block 的有效位图为：

```text
active_mask = 0x0000001f
```

低 5 位为 1，表示 lane 0～4 可以参与这次数组访问。其他 lane 不产生读取或写入请求，也不覆盖被屏蔽的目标寄存器元素。

这里有两种不同的数据：比较结果寄存器里有 32 个 32 位条件，active_mask 则总共只有 32 位。SETMASK 指令负责收集各 lane 条件的非零判断，把它们变成位图。

这也是为什么后面会看到 CMP 和 SETMASK 两条指令：比较出结果，还需要明确改变执行范围。

## LOAD 为什么需要多等一步

ROM 和数据 RAM 都是同步读取，数据随时钟边沿返回。核心发起一次加载后，需要在后续阶段把 RAM 返回值写回寄存器。

可以用一个简化状态图理解本例：

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> WAIT_IR: 接受 start
    WAIT_IR --> EXEC: 指令就绪
    EXEC --> EXEC: 普通指令完成，下一条已就绪
    EXEC --> WAIT_IR: 等待下一条指令
    EXEC --> LOAD_WB: LOAD 发起同步读取
    LOAD_WB --> EXEC: 写回完成，下一条已就绪
    LOAD_WB --> WAIT_IR: 写回完成，等待下一条
    EXEC --> IDLE: HALT 或 fault
```

取指前端还有一个单条预取缓冲，可以提前准备后续指令。因此，不能简单把每条指令都理解成固定的“取一拍、算一拍”。

当前 31 条指令的 Vector Add，每个 block 实测为 35 个内核周期。日志中另外记录了 2 个等待指令周期和 2 个 LOAD 写回周期；这份记录对应 31+2+2=35。

n=37 时顺序执行两个 block，合计 70 周期。第二个 block 虽然只有 5 条有效 lane，仍执行同一份程序，所以周期仍为 35。变化的是数据事务数量：两个 block 合计读取 74 个字、写入 37 个字。

周期来自这份程序和配置的仿真，不是实际器件频率。这套教学硬件目前也没有提供 FPGA 板级性能或资源测量结果。

## 再看编译器，就有具体问题可问了

现在，我们已经知道机器有共享 PC、向量寄存器、同步存储和执行掩码。

后面再读编译器时，可以把问题落到这些部件上：索引放在哪个寄存器？条件怎样进入 active_mask？设备指针怎样变成 RAM 地址？一条 LLVM 加载为什么要展开成几条硬件指令？

在进入下一篇前，可以试着回答：如果把 ADD 前面的 active_mask 设置为 0x0000001f，会有多少条 lane 更新目标寄存器？被屏蔽的位置会发生什么？

下一篇将介绍这颗 GPU 的指令集，从 ADD、SREG、LOADG 和 SETMASK 开始，把今天认识的硬件部件与一条条指令对应起来。

项目与源码：[cuda-to-rtl](https://gitee.com/linyongwei/cuda-to-rtl)、[硬件架构文档](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/00-hardware-architecture.md)、[tiny_gpu.sv](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/engine/rtl/tiny_gpu.sv)、[验证记录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/validation.md)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 0 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/00-introduction.md) · [下一篇：第 2 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/02-instruction-set.md)
