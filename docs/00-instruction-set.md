# 预备二 · 先认识这台机器的指令集

前一章：[RTL 硬件架构](00-hardware-architecture.md)。本章描述教学仓库 tiny_gpu 单 warp 核心的指令约定，先掌握 vector add 使用的 10 种指令。

指令集 ISA 是软件与硬件共同遵守的约定：指令占多少位、操作数放在哪里、每条指令改变哪些状态。汇编是可读写法，HEX 是同一条指令的数值编码。

## 1. 先认识操作数

| 写法 | 含义 |
|---|---|
| Vd | 目标向量寄存器，保存结果 |
| Va / Vb / Vs | 输入向量寄存器 |
| Vptr | 保存统一内存起点的寄存器，LOADG/STOREG 取其 lane0 的字节地址 |
| Vcond | 每条 lane 的条件值，非零为真 |
| imm | 编码在指令中的常量，具体宽度由指令决定 |
| target | 绝对指令字地址，或汇编器能解析的标签 |

寄存器编号范围为 V0～V7；R0～R7 是汇编器接受的同义写法。编译器 ABI 禁止把普通结果写到 V0。方括号 `Vd[L]` 在本页用于解释第 L 条 lane 的值，不是汇编语法。

## 2. vector add 所用的 10 种指令

| 指令 | 例子 | 含义 |
|---|---|---|
| SREG | `SREG V1,8` | 读取一个启动上下文值，广播到有效 lane |
| LANEID | `LANEID V2` | 各有效 lane 写入自己的编号 0～31 |
| ADD | `ADD V3,V5,V4` | 每条有效 lane 做 V3=V5+V4 |
| CMP.ULT | `CMP.ULT V2,V2,V3` | 无符号小于比较，真写 0xffffffff，假写 0 |
| MOVI | `MOVI V4,0` | 将立即数写入各有效 lane |
| SETMASK | `SETMASK V2` | 收集 V2 各 lane 非零判断，替换 active_mask |
| MASKALL | `MASKALL` | 恢复全部 lane 活跃 |
| LOADG | `LOADG V4,V3` | 从 V3 的统一字节起点读取连续元素 |
| STOREG | `STOREG V1,V3` | 从 V1 的统一字节起点写出 V3 的有效元素 |
| HALT | `HALT` | 正常结束当前 block 的执行 |

ADD/SUB 等 32 位整数算术保存结果的低 32 位；本 unsigned vector add 按模 2^32 验证回绕。HALT 是整个 warp 的控制动作，SETMASK/MASKALL 是掩码控制动作，不能把所有指令都理解成独立线程各自执行一个结束或恢复操作。

## 3. SREG 的 selector 表

| selector | 读取内容 |
|---:|---|
| 0～7 | 对应的第 0～7 个启动参数槽 |
| 8 | 当前 blockIdx.x |
| 9 | gridDim.x |
| 10 | blockDim.x，即该核心的 LANES；课程为 32 |

本内核的参数槽是 0=a 字节地址、1=b 字节地址、2=c 字节地址、3=n。`SREG V1,8` 的 8 是 selector，不是内存地址或寄存器编号。

tiny_gpu 对 selector>10 报上下文错误。共享汇编器还能编码其他核心使用的 selector 11，不能由“能汇编”推断本课程核心也支持它。

## 4. 比较与掩码如何配合

```asm
CMP.ULT V2,V2,V3
SETMASK V2
LOADG V4,V1
MASKALL
```

第一条产生每条 lane 的比较结果，第二条才改变硬件 active_mask，第三条按掩码读取 RAM，最后恢复全部 lane 活跃。

比较指令本身不会自动安装执行掩码。比较真得到 0xffffffff，并不是直接得到整个 warp 的 32 位位图。比如只有 lane 0～4 条件为真时，SETMASK 得到的位图才是 0x0000001f。

CMP 支持的条件码：

| 条件 | 含义 | 条件编号 |
|---|---|---:|
| EQ / NE | 等于 / 不等于 | 0 / 1 |
| SLT / SLE / SGT / SGE | 有符号 < / <= / > / >= | 2 / 3 / 4 / 5 |
| ULT / ULE / UGT / UGE | 无符号 < / <= / > / >= | 6 / 7 / 8 / 9 |

相同 32 位值可以按不同符号解释，例如 0xffffffff 无符号时很大，有符号时是 -1。本 CUDA 示例用 unsigned，所以边界比较选择 ULT。

## 5. LOADG/STOREG 的精确定义

对于 `LOADG Vd,Vptr`，设 P=Vptr[0]，每条有效 lane L 执行：

```text
Vd[L] = RAM_word[P/4 + L]
```

对于 `STOREG Vptr,Vs`：

```text
RAM_word[P/4 + L] = Vs[L]
```

起点是字节地址，RAM 端口是字地址。指针必须四字节对齐；有效 lane 的访问还要在 RAM 中，并避开编译器私有 scratch。全零掩码不产生数据内存事务。

LOADG 只改写有效 lane 的目标寄存器元素，无效位置保留旧值。因此编译器为了实现 IR 中“无效加载结果为零”的语义，会先输出 MOVI 清零。这个零填充是多条指令共同实现的，不是 LOADG 单条指令自动完成。

## 6. 指令到底怎样编码

本课程指令固定 32 位。常见字段位置：

```text
31       28 27    25 24    22 21    19 18                  0
+----------+--------+--------+--------+---------------------+
| opcode   | rd     | rs1    | rs2    | 低位字段            |
+----------+--------+--------+--------+---------------------+
     4 位      3 位     3 位     3 位          19 位
```

这是一种字段位置示意，不是所有指令都把低 19 位解释成地址，也不是所有指令都使用全部寄存器字段。

例如：

```asm
ADD V3,V5,V4
```

编码为 `(2<<28)|(3<<25)|(5<<22)|(4<<19)=0x27600000`。RTL 取出 opcode=2、rd=3、rs1=5、rs2=4，执行有效 lane 的加法。

主 opcode 的定义来自 tiny_gpu：

| opcode（十六进制） | 指令或指令族 |
|---:|---|
| 0 | 扩展指令族，继续检查低位子字段 |
| 1 / 2 / 3 | LOAD / ADD / STORE |
| 4 / 5 | BEQ / BNE |
| 6 / 7 | MOVI / SUB |
| 8 / 9 / A | AND / OR / XOR |
| B / C | LOADR / STORER |
| D / E / F | CMP / SELECT / HALT |

MOVI 将 [24:0] 整体用作有符号 25 位立即数；其范围为 -16777216～16777215，硬件符号扩展到 32 位，所以不能把其中的某些位继续当作源寄存器编号。

基础 ADD 的未使用低位必须为零；汇编器/runner 检查规范编码，不能根据硬件可能忽略某些位就认为任意编码都合法。

## 7. opcode=0 的扩展指令怎样区分

课程使用的这一组以 [18:16] 作为 ext_op：

| ext_op | 指令 | 关键操作数 |
|---:|---|---|
| 1 | LANEID | rd |
| 2 | SETMASK | rs1 为条件寄存器 |
| 3 | MASKALL | 无 |
| 4 | SREG | rd 与低 4 位 selector |
| 5 | LOADG | rd 与 rs1 字节指针 |
| 6 | STOREG | rs1 字节指针与 rs2 数据 |

例如 LOADG 的 opcode 仍为 0，不能只看高四位就判断它的行为。零字 0x00000000 也不是本核心的 NOP。

整数乘法/移位和矩阵指令还使用其他扩展组合，下一节给出功能概览；不要把 ext_op 当作全部扩展指令的唯一判定条件。

## 8. 十个教学例子的实际编码

这些编码已用仓库的汇编器逐项核对：

| 汇编 | 32 位指令字 |
|---|---|
| SREG V1,8 | 02040008 |
| LANEID V2 | 04010000 |
| CMP.ULT V2,V2,V3 | d49b0000 |
| MOVI V4,0 | 68000000 |
| SETMASK V2 | 00820000 |
| LOADG V4,V3 | 08c50000 |
| MASKALL | 00030000 |
| STOREG V1,V3 | 005e0000 |
| ADD V3,V5,V4 | 27600000 |
| HALT | f0000000 |

可在 [vector_add.hex](../examples/vector_add/snapshots/vector_add.hex) 中找到对应值，但注意不同位置如果使用其他寄存器，编码也会变化。例如最终程序的 STORE 使用同一条 STOREG V1,V3，而 a 的读取是 LOADG V5,V3，目标寄存器不同于表中的 b 读取。

## 9. 核心保留的其他基础指令

下面是已有 RTL 的功能概览，帮助理解主 opcode 表，不是本次课程新执行的功能验收。

| 写法 | 行为与注意点 |
|---|---|
| LOAD Vd,base | 从固定**字地址** base+lane 读取有效元素 |
| STORE base,Vs | 向固定**字地址** base+lane 写入有效元素 |
| LOADR Vd,Vbase,off | 取 Vbase[0]+有符号 off 为统一**字地址**起点 |
| STORER Vbase,off,Vs | 同一字地址约定的动态存储 |
| SUB Vd,Va,Vb | 逐有效 lane 32 位减法 |
| AND/OR/XOR Vd,Va,Vb | 逐有效 lane 按位操作 |
| SELECT Vd,Vcond,Vtrue,Vfalse | 各 lane 条件非零选 true，否则选 false |
| BEQ/BNE Va,Vb,target | 仅比较 lane0 的两个值，决定整个 warp 是否跳转 |
| MUL Vd,Va,Vb | 逐有效 lane 乘法，保留低 32 位 |
| SHL/LSHR/ASHR Vd,Va,Vb | 左移、逻辑右移、算术右移 |

LOADR/STORER 的 off 是 signed19 字偏移，范围 -262144～262143。移位量 >=32 时，这份 RTL 的 SHL/LSHR 返回 0，ASHR 返回符号填充；这不能直接当作 CUDA 对所有非法/未定义移位表达式的承诺。

BEQ/BNE 的 target 是绝对指令字地址，标签由汇编器解析。它们是统一分支，不能直接实现每条 lane 各自跳转。vector add 没有使用 BEQ/BNE，而是使用 mask 实现边界 if。

还有 INT8 矩阵单元的 MMA.LOAD.A/B/C、MMA.ZERO、MMA.S8、MMA.READ，采用专用 tile 缓存和控制状态。本例未执行这些指令，矩阵 fragment 布局不在本章展开。

## 10. 汇编器伪指令和 LLVM 伪指令不要混淆

汇编器接受：

```asm
MOV Vd,Vs       # 编码为 ADD Vd,Vs,V0
JMP target      # 编码为 BEQ V0,V0,target
```

它们是便利写法，各占一个指令字。LLVM 后端内部的 GLOBAL_LOAD/GLOBAL_STORE 则是另一类伪指令，在输出汇编前展开成多条真实指令。它们不会以 GLOBAL_LOAD 的名字装入 ROM。

在本课程中，机器码由 [warp32_asm.py](../engine/tools/warp32_asm.py) 产生，行为由 [tiny_gpu.sv](../engine/rtl/tiny_gpu.sv) 实现。两边需要遵守同一个 ISA。

## 11. ISA、ABI 和本仓库支持范围

ISA 规定 `SREG/LOADG/ADD` 等指令的编码和执行语义；ABI 进一步规定 V0 保留、参数槽、指针单位、block 大小和复位启动等约束。相同指令集下，如果主机和编译器对指针单位理解不同，程序仍会出错。

共享汇编器和 LLVM 后端保留了原工程的更多指令入口；本课程打包的是 tiny_gpu 这一路。不能因为工具能编码 FP32、共享内存/barrier、原子、shuffle 或其他核心的指令，就认为 tiny_gpu 已有相同硬件。以实际 RTL 模块、模式和课程验证范围为准。

## 12. 最短阅读练习

现在再看这段程序：

```asm
SREG V1,8
LANEID V2
ADD V3,V1,V2
HALT
```

它只是演示：读取 block 编号、读取 lane 编号、将两者相加；没有读取数组，也没有将结果写回 RAM。这里也没有把 block 编号乘 32，所以不是完整的 CUDA 全局索引。能识别这些缺失，说明你已开始按指令行为阅读程序。

接着阅读 [准备与第一次运行](00-start.md)，再进入 CUDA、IR 和 31 条实际汇编的对应关系。
