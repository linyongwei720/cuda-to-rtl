# 预备一 · 先认识我们的 RTL 硬件

学习顺序：**本章硬件 → 指令集 → 第一次运行 → CUDA → LLVM → 汇编与执行。** 本章不需要先理解编译器。

本教学仓库选用 Warp32 工程中的 tiny_gpu 单 warp 兼容核心。原工程还有其他核心和扩展，本章只描述仓库实际打包、课程命令实际运行的这套硬件。

## 1. 先把 GPU 看成一台会执行指令的小机器

我们用 SystemVerilog 写好电路，给它一份指令和输入数组，启动后让它计算，再读回结果。CUDA 和 LLVM 的作用，是为这台已经定义好的机器生成程序。

它有四个基本部分：存指令的 ROM、控制执行的核心、保存临时值的寄存器、保存数组的数据 RAM。这里指令存储与数据存储分开。

```mermaid
flowchart TB
    TB["testbench / 仿真运行器<br/>加载指令、上传数据、启动、读回检查"]
    ROM["sync_instruction_rom<br/>64 个 32 位指令字"]
    RAM["banked_bram<br/>32 bank 同步数据 RAM"]

    subgraph GPU["tiny_gpu：单 warp 核心"]
        FRONT["取指前端<br/>PC、单条预取缓冲、指令寄存器 IR"]
        CONTEXT["启动与上下文<br/>参数槽、block/grid 信息"]
        CONTROL["共享译码与执行状态机<br/>32 位 active_mask"]

        subgraph LANES["32 条 lane：共享指令，各自保存数据"]
            L0["lane 0<br/>V0～V7 / 32 位计算"]
            L1["lane 1<br/>V0～V7 / 32 位计算"]
            LN["…… lane 31<br/>V0～V7 / 32 位计算"]
        end

        MEMORY["访存接口<br/>连续地址生成、lane 使能、LOAD 写回"]
        FRONT --> CONTROL
        CONTEXT --> CONTROL
        CONTROL --> L0
        CONTROL --> L1
        CONTROL --> LN
        L0 <--> MEMORY
        L1 <--> MEMORY
        LN <--> MEMORY
    end

    TB -->|加载指令镜像| ROM
    TB -->|start / launch_args / block / grid| CONTEXT
    CONTROL -->|busy / done / fault| TB
    FRONT -->|fetch_pc / fetch_en| ROM
    ROM -->|instruction| FRONT
    MEMORY -->|mem_read / mem_write / mem_lane_en / 地址与写数据| RAM
    RAM -->|mem_rdata| MEMORY
    TB -->|host 端口上传| RAM
    RAM -->|host 端口读回| TB
```

连接关系在 [tb_compiled_kernel.sv](../engine/tb/tb_compiled_kernel.sv) 中可以直接看到。testbench 是仿真测试环境，负责制造时钟和外部动作，不属于 GPU 内核计算通路。

## 2. 32 条 lane 和一个 warp 是什么关系

可以把 lane 理解为一条处理一个元素的数据通路。课程一次启用 32 条 lane，它们共享 PC 和当前指令，但各自保存不同的数据。

执行：

```asm
ADD V3, V1, V2
```

含义是同时描述以下 32 个计算：

```text
lane 0:  V3[0]  = V1[0]  + V2[0]
lane 1:  V3[1]  = V1[1]  + V2[1]
...
lane 31: V3[31] = V1[31] + V2[31]
```

这就是 SIMD：相同指令作用于多份数据。一个 warp 内没有 32 个可以独立跳到不同位置的 PC；本课程的逐线程 if 通过 lane 掩码表达。

在本例的 CUDA 映射中，每个 block 固定 32 个线程，正好交给这一组 lane。硬件只驻留一个 warp，多个 block 由测试环境依次启动；不能把这种执行方式理解成两个 block 同时驻留。

## 3. 寄存器：每条 lane 的临时工作区

核心源码的存储声明是：

```verilog
reg [31:0] regs [0:LANES-1][0:7];
```

从硬件角度看，每条 lane 有 8 个 32 位寄存器。从汇编角度看，把所有 lane 的同号寄存器合起来，就得到一个向量寄存器 V0～V7。

| 观察方式 | 容量 |
|---|---|
| 一条 lane 的 V3 | 一个 32 位整数 |
| 全部 lane 的 V3 | 32 个整数，共 1024 位 / 128 字节 |
| 全部 V0～V7 | 32×8×32=8192 位，即 1024 字节数据容量 |

V0 在 RTL 中可以写入，但编译器 ABI 要求运行前复位且程序不写 V0，才能把它当作全零来源。LLVM 分配普通临时值时使用 V1～V7。

寄存器容量是逻辑数据量，不代表已经测得 FPGA 资源或最终使用了某种物理存储器。

## 4. 课程运行配置

这些是课程入口使用的参数，不是所有模块源码参数的默认值。

| 项目 | 课程配置 |
|---|---|
| 驻留 warp 数 | 1 |
| 每 warp / block 的 lane / 线程数 | 32 |
| 每 lane 的数据宽度 | 32 位 |
| 每 lane 的寄存器数 | 8，V0 受 ABI 保留约束 |
| 指令宽度 | 32 位，一个指令字 4 字节 |
| 指令 ROM 容量 | 64 字，即 256 字节 |
| 数据 RAM 容量 | 1024 字，即 4096 字节 |
| 数据银行 | 32 bank，每 bank 32 行、每行 32 位 |
| 编译器私有 scratch | 字地址 512～1023，共 512 字 |
| 取指 | 同步 ROM + 单条预取缓冲 |
| 数据读取 | 同步 RAM，LOAD 后有写回阶段 |

vector add 的程序用了 ROM 前 31 个字，其余补 HALT。本例没有寄存器 spill，所以不实际使用私有 scratch 做临时存储。

## 5. 指令 ROM、PC 和 IR 各是什么

[sync_instruction_rom.sv](../engine/rtl/sync_instruction_rom.sv) 每次接受 fetch_en 和 fetch_pc，在时钟边沿读取一个 32 位指令字。

- PC：当前执行位置，单位是**指令字**，顺序执行通常加 1。
- fetch_pc：取指前端下一次请求的位置，可能先于执行 PC。
- IR：当前正在译码/执行的指令寄存器。
- prefetch_ir / prefetch_valid：提前取到的一条指令及其有效标记。
- fetch_pending / pending_pc：已经发出的同步取指请求及其位置。

前端提前获取下一条指令，减少执行时等待 ROM 的空拍。预取是一种准备动作，不表示已经执行了那条指令。分支改变路径、HALT 或 fault 时，需要清理相关预取状态。

## 6. 数据 RAM 为什么分成 32 个 bank

[banked_bram.sv](../engine/rtl/banked_bram.sv) 用字地址映射：

```text
bank = word_address % 32
row  = word_address / 32
```

| 字地址 | bank | row |
|---:|---:|---:|
| 0 | 0 | 0 |
| 1 | 1 | 0 |
| 31 | 31 | 0 |
| 32 | 0 | 1 |
| 33 | 1 | 1 |
| 63 | 31 | 1 |

连续 32 个字正好覆盖 32 个不同 bank，因此可为一次连续向量访问提供各 lane 的数据。起点不必是 32 的倍数，bank/lane 路由会旋转对应关系；不过本教学 RAM 端口仍要求地址为“统一起点+lane”，不提供任意 gather/scatter。

主机上传/下载经每个 bank 的第二同步端口进行。课程使用 RW_OVERLAP=0，GPU 执行和主机 RAM 访问分开；不允许同周期 GPU 读写，也不允许 host 与 GPU 同时访问内存。

RAM 数组没有复位清零，方便保持块 RAM 推断方式。输入、哨兵和初始数据由 testbench 明确上传，不能假设未初始化 RAM 自动为零。这里是可综合的结构描述，实际器件 BRAM 映射仍需后续工具和器件验证。

## 7. 必须分清字地址和字节地址

一个字是 32 位，即 4 字节。GPU RAM 端口使用字地址；CUDA 参数指针、LLVM GEP 和 LOADG/STOREG 的基址使用字节地址。

```mermaid
flowchart LR
    BYTE["字节地址 128"] -->|除以 4| WORD["RAM 字地址 32"]
    WORD -->|乘以 4| BYTE
```

LOADG 用基址寄存器 lane0 中的统一字节地址 P，为 lane L 访问字地址 `P/4+L`，也就是字节地址 `P+4*L`。P 必须四字节对齐。旧的 LOAD/STORE 则直接在指令里提供字地址，两者不能混用。

轻量 rtl 入口将 a/b/c 放在字地址 0/128/256，启动参数中的 A/B/C 因而是字节地址 0/512/1024。完整 CUDA runtime 会自行分配设备地址，不保证采用同一布局。

## 8. active_mask 怎样屏蔽无效 lane

active_mask 是核心中的 32 位状态，一位对应一条 lane。第 L 位为 1 才允许该 lane 进行受掩码控制的寄存器写入和数据访问。

对 n=37 的第二个 block，索引是 32～63，只有前 5 个满足 i<n。比较结果先保存在向量寄存器中，然后 SETMASK 把各 lane 的非零判断收集为：

```text
active_mask = 0x0000001f
```

对应 mem_lane_en 只启用前 5 条 lane。其他 lane 不产生数组读写，也不会覆盖目标寄存器的旧元素。SETMASK 和 MASKALL 用于修改执行范围，本身能在旧掩码全零时生效，避免无法恢复活跃状态。

不要混淆：条件寄存器含 32 个 32 位值；active_mask 只有 32 位。它们通过 SETMASK 联系起来。

## 9. 状态机怎样推进

本例主要经过以下状态：

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> WAIT_IR: 收到 start
    WAIT_IR --> EXEC: 取得当前指令
    EXEC --> EXEC: 普通运算或 STORE，下一条指令已就绪
    EXEC --> WAIT_IR: 普通运算或 STORE，等待下一条指令
    EXEC --> LOAD_WB: LOAD 或 LOADG 发起同步读取
    LOAD_WB --> EXEC: 写回数据，下一条指令已就绪
    LOAD_WB --> WAIT_IR: 写回数据，等待下一条指令
    EXEC --> IDLE: HALT 或 fault，done 置位
```

IDLE 等待启动；WAIT_IR 等待当前所需指令；EXEC 译码和执行；LOAD_WB 将同步 RAM 返回数据写回保存的目标寄存器，并使用发起 LOAD 时保存的 load_mask。

核心还保留 MMA_WAIT 等矩阵单元相关状态，vector add 不进入这些状态。[int8_matrix_unit.sv](../engine/rtl/int8_matrix_unit.sv) 是 tiny_gpu 的结构依赖，本课程不执行矩阵指令。

取指和执行之间有预取重叠，不能简单地给每条指令固定画成“取一拍、执行一拍”。读时序时先看状态、fetch_pending 和 prefetch_valid，再看 PC/IR。

## 10. 启动、完成和错误接口

| 信号 | 作用 |
|---|---|
| clk / rst_n | 时钟与低有效复位 |
| start | 核心空闲时，在时钟边沿接受启动 |
| launch_args | 8 个 32 位参数槽，本例使用 a/b/c/n 四个 |
| launch_block_idx / launch_grid_dim | 当前 block 编号与 grid 大小 |
| busy | 核心正在执行 |
| done | 当前 block 已结束 |
| fault | 本次结束包含核心检测到的执行错误 |

核心接收 start 时锁存上下文，初始化 PC、掩码和取指状态。课程 testbench 在每个 block 之前复位核心，因此寄存器也会被清零；数据 RAM 独立保留之前的写入。

不支持的操作、非法上下文或动态访存错误可能触发 fault；testbench/runner 还负责规范编码、RAM 边界、超时和结果比较。不要认为核心的 fault 覆盖了软件能犯的所有错误。

## 11. 为什么 31 条指令不是 31 个周期

保存的 vector add 程序有 31 条架构指令。现有实际日志中，每个 block 是：

```text
cycles=35
waits=2
load_wb=2
```

这份程序每个 block 有两次 LOADG。其同步写回各占一个阶段，再加两个等待指令周期，本次记录为 31+2+2=35；n=37 执行两个 block，合计 70 周期。预取 refill 等其他计数不是都能再加到周期上。

第二个 block 虽然仅有 5 条有效 lane，仍执行相同的指令序列，所以周期仍为 35。减少的是真实 lane 数据读写数：第一组读 64 / 写 32，第二组读 10 / 写 5，合计读 74 / 写 37。

这是特定快照和配置的仿真记录，不是对所有程序的周期公式，更不是 FPGA 工作频率。

## 12. 下一步读哪里

先能回答：谁保存程序？谁保存数组？32 条 lane 共用什么、各自有什么？字节地址如何变成 bank/row？mask 的哪一位控制 lane 4？LOAD 为什么需要写回状态？

然后阅读 [预备二：指令集](00-instruction-set.md)，再运行例子。后面的 [第 4 章](04-rtl.md) 会结合具体 HEX 和波形，把这些模块再次串起来。
