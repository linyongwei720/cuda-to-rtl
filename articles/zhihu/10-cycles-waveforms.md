# 从 CUDA 到 RTL（10）：为什么是 70 周期？用日志和波形检查执行过程

运行 N37 时，我们反复看到 cycles=70。现在已经读过源码、汇编和 runtime，可以回头问：这个数字究竟在统计什么？

如果把 CPU 编译耗时、模拟器运行耗时和硬件内核周期混为一谈，很容易得出没有意义的性能结论。本篇先明确计数范围，再按日志和波形逐步核对。

## 先把三种时间分开

| 指标 | 包含什么 |
|---|---|
| 主机端到端耗时 | 编译、进程启动、数据准备、仿真、传输与检查等 |
| 仿真器执行耗时 | 模拟器在 CPU 上运行模型所花的实际时间 |
| 内核 cycles | testbench 按约定统计的 GPU 执行时钟周期 |

70 对应最后一项。它不包含编译和 RAM 上传/读回，也不能直接换算成真实 FPGA 的执行时间，因为项目尚无对应器件的实测工作频率。

testbench 接受 start 的边沿不计入内核周期，后续执行边沿一直统计到该 block 结束，包含 HALT。比较不同运行时，必须先确认使用相同的计数约定。

## 从两行原始日志开始

轻量路线的 normal/rtl/simulation.log 中有：

```text
BLOCK index=0 cycles=35 lane_reads=64 lane_writes=32
BLOCK index=1 cycles=35 lane_reads=10 lane_writes=5
```

block 0 处理 32 个有效元素，读取两组输入，所以读 64、写 32。block 1 只有 5 个有效元素，所以读 10、写 5。

两行加起来正好是 70 周期、74 个 lane 字读取、37 个 lane 字写入。这里每个 block 的 cycles 是本组周期，总报告是两组之和。

## 为什么 31 条指令需要 35 周期

固定快照每个 block 执行相同的 31 条指令，日志还记录：

```text
FRONTEND_BLOCK index=0 waits=2 refills=2 load_wb=2
FRONTEND_BLOCK index=1 waits=2 refills=2 load_wb=2
```

在这份运行中，等待指令状态占 2 周期，LOAD 写回状态占 2 周期，因此得到 31+2+2=35。

refills 是预取相关事件计数，不是又多出来的两个独立等待周期。多个计数可能从不同角度描述同一段执行，不能看见每个数字就全部相加。

这也不是所有程序的通用公式。出现跳转、不同访存、其他执行单元或配置时，必须重新观察状态和计数。

## 有效 lane 变少，为什么周期不变

第二个 block 仍要读取上下文、计算索引、比较、形成地址、执行加载和写回。它和第一个 block 使用同一条控制序列。

掩码减少了产生数据事务的 lane 数，没有让这组程序自动跳过整条指令。因此本例两组周期相同，但实际访问数量不同。

这让我们能同时检查两个维度：控制是否按同一程序推进，数据是否严格限定在有效范围内。只看最终数值或只看 cycles 都不够。

## 再区分指令次数和 lane 字次数

底层报告中可能看到：

```text
fetches=62 reads=4 writes=2
LANE_COUNTS reads=74 writes=37
```

两组各执行两次加载和一次存储，所以向量读取请求是 4 次，存储请求是 2 次。每次向量请求又会启用若干 lane，累计实际字事务为 74 和 37。

因此，reads=4 和 reads=74 并不冲突，它们统计不同单位。输出检查数也可能按补齐后的区域显示 64，而逻辑有效输出只有 37，阅读报告要先看字段定义。

## 波形里先找哪些信号

打开 kernel.vcd 后，先关注 clk、rst_n、start、busy、done，再加入 pc、ir、state、active_mask、mem_read、mem_write 和 mem_lane_en。

第一次不要把所有内部寄存器铺满屏幕。先建立“什么时候启动、哪条指令在执行、什么时候访问 RAM、什么时候结束”的主线。

```mermaid
sequenceDiagram
    participant TB as 测试环境
    participant Core as GPU 核心
    participant ROM as 同步指令 ROM
    participant RAM as 同步数据 RAM
    TB->>Core: start 与上下文
    Core->>ROM: 取指请求
    ROM-->>Core: 指令返回
    Core->>RAM: LOADG 请求与 lane 使能
    RAM-->>Core: 同步读取数据
    Note over Core: LOAD_WB 写回寄存器
    Core->>RAM: STOREG 写入结果
    Core-->>TB: HALT 后 done
```

图表示这些动作的依赖顺序；真实前端存在预取重叠，不能把这张时序示意当作所有边沿的精确波形。

## 三个最值得定位的时刻

首先找 start 被接受、busy 拉高的位置。接着找 LOADG 发起读取后进入 LOAD_WB，观察目标和掩码如何被保存、数据如何写回。

最后看第二个 block 的 masked 访存：active_mask 应为 0x0000001f，对应只有前 5 条 lane 产生数据使能。两个 block 之间核心复位，RAM 内容保留，所以波形还会出现启动间隔和主机操作。

PC 与 fetch_pc 也可能不同。前者表示执行位置，后者表示前端准备读取的位置。预取过某条指令并不等于已经执行；跳转或结束时还需要清理未使用的取指状态。

## 用证据回答，而不是先猜瓶颈

知道 N37 为 70 周期之后，更有价值的问题是：哪些周期在执行，哪些周期在等待，访问是否正确，以及改变配置后比较的是否仍是同一个程序和输入。

本项目目前能提供的是这个固定例子的仿真与验证记录。它们帮助定位行为，不能单凭一个数推断板级吞吐或与其他 GPU 的性能差距。

下一篇做最后一轮练习：改变长度，故意制造错误，再尝试修改程序。目标是学会判断一次变化究竟被什么证据验证了。

依据：[testbench](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/engine/tb/tb_compiled_kernel.sv)、[RTL 执行说明](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/04-rtl.md)、[验证记录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/validation.md)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 9 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/09-runtime.md) · [下一篇：第 11 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/11-experiments.md)
