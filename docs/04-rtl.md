# 04 · 指令怎样在 RTL 上执行

前面的 [硬件架构](00-hardware-architecture.md) 和 [指令集](00-instruction-set.md) 已介绍机器的基本组成。本章沿 vector add 的实际指令镜像追踪一次执行。

## 先分清三个文件

- `.s` 是给人看的 GPU 汇编文本。
- `.hex` 是汇编器编码后的指令字，测试环境装入 GPU 指令 ROM。
- `.sv` 是我们预先实现的电路描述，包括核心、ROM 和数据 RAM。

LLVM 不读取 SystemVerilog 来推断硬件能力。软件后端和硬件实现通过共同的 ISA/ABI 契约对齐。ISA 规定编码与行为；ABI 规定启动参数、地址和初始状态。

## 看一个实际编码

快照中的第 25 行是：

```asm
ADD V3, V5, V4
```

基础 ADD 的编码公式是：

```text
(opcode<<28) | (rd<<25) | (rs1<<22) | (rs2<<19)
= (2<<28) | (3<<25) | (5<<22) | (4<<19)
= 0x27600000
```

| 位段 | 本例值 | 意义 |
|---|---|---|
| [31:28] | 2 | ADD |
| [27:25] | 3 | 目标 V3 |
| [24:22] | 5 | 源 V5 |
| [21:19] | 4 | 源 V4 |
| [18:0] | 0 | ADD 未使用位 |

公式仅用于基础 ADD，不应套到有扩展字段的 SREG/LOADG 等指令。快照 ROM 共 64 个字，其中前 31 个是程序，后面补 HALT。

## 测试环境把什么连起来

打开 [tb_compiled_kernel.sv](../engine/tb/tb_compiled_kernel.sv)。它连接：

```mermaid
flowchart LR
    ROM["sync_instruction_rom"] -->|指令| GPU["tiny_gpu"]
    GPU -->|取指请求| ROM
    GPU <--> RAM["banked_bram"]
    HOST["testbench<br/>host 上传与读回端口"] <--> RAM
    HOST -->|启动与参数| GPU
```

testbench 使用 `$readmemh` 将本次 program.hex 装入 instruction_memory.words；将输入和 guard 经 host 端口写入 RAM；设置 launch_args、block 编号和 grid 大小；复位并触发 start；等待 done/fault；最后经 host 端口下载 RAM。

在仿真流程中 `$readmemh` 是文件加载机制，不是 CPU 和 FPGA 之间的实际板级传输协议。

## GPU 如何处理 ADD

打开 [tiny_gpu.sv](../engine/rtl/tiny_gpu.sv)，先找 opcode、rd、rs1、rs2 的字段拆解，然后找：

```verilog
ADD: for(l=0;l<LANES;l=l+1) if(active_mask[l])
    regs[l][rd] <= regs[l][rs1] + regs[l][rs2];
```

读法是：每条有效 lane 使用自己的两个寄存器值，经加法逻辑写回自己的目标寄存器。RTL 的 for 描述各 lane 的硬件逻辑，不是 CPU 串行遍历 32 次的程序。

## LOADG 的地址和时序

LOADG 的统一起点来自基址寄存器 lane0 的字节地址 P。核心先检查 4 字节对齐并换成字地址，再让 lane L 访问 `P/4+L`。

数据 RAM 按字地址分银行，默认 32 个 bank：

```text
bank = word_address % 32
row  = word_address / 32
```

连续 32 个字分布到 32 个 bank。active_mask 通过 mem_lane_en 控制实际访问哪些 bank/lane；这正是最后一组无效线程不访问数组的硬件落点。

RAM 是同步读取：LOADG 发起请求后，核心保存目标寄存器和当次掩码，进入 LOAD_WB 等待并写回。指令 ROM 同样有同步取指和预取控制。因此执行周期通常多于架构指令数。

## 查看实际波形

先运行轻量路线，然后用能读取 VCD 的波形工具打开 `build/rtl/n37/normal/rtl/kernel.vcd`。优先观察 clk、rst_n、start、busy、done、pc、ir、active_mask、mem_read、mem_write、mem_lane_en。

建议只定位三件事：第一个 start；LOADG 后的写回等待；第二个 block 中 active_mask 为 0x0000001f 时的数组访存。不要把主机上传/下载时间计入内核周期。

固定 31 条程序在 n=37 下启动两个 block，实测各组输入合计 70 个内核周期。该数据是仿真周期，不是纳秒、GPU 性能评分或 FPGA Fmax。

下一步：[runtime](05-runtime.md)。
