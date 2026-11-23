# 08 · LLVM 后端如何接入我们的 GPU

这一章解释 `kernel.ll → program.s` 中间实际发生的事。目标是看懂：LLVM 为什么认识 Warp32，怎样把 IR 变成指令，谁决定 V1/V2，以及一条加载为何最终展开为四条汇编。

先了解 [RTL 架构](00-hardware-architecture.md) 和 [指令集](00-instruction-set.md)，再读 [逐行对照](03-line-by-line.md)，最后进入本章。本章所有 Warp32 实现都能在仓库的 engine/compiler 中找到；三份 MIR 摘录由真实 LLVM 20.1.8 导出。

## 1. 后端接入有两件事

**构建时：把我们的目标实现编进 llc。** 增加 Warp32 的架构身份、intrinsic、寄存器和指令描述，构建能识别 Warp32 的 LLVM 工具。

**编译时：让 llc 为这个目标执行代码生成。** `-mtriple=warp32-unknown-none` 选择 Warp32，LLVM 调用目标提供的检查、lowering、指令选择、寄存器及输出接口。

```mermaid
flowchart TB
    subgraph BUILD["构建时：把 Warp32 接入 LLVM"]
        SOURCE["固定 LLVM 源码、Triple 补丁<br/>intrinsic 定义、Warp32 后端"]
        SOURCE --> COMPILE["CMake、TableGen、C++ 编译"]
        COMPILE --> LLC["包含 Warp32 的 llc"]
    end
    subgraph USE["编译时：为目标机器生成程序"]
        IR["kernel.ll"] --> CHECK["内核与 ABI 检查"]
        CHECK --> DAG["SelectionDAG<br/>计算和内存依赖"]
        DAG --> LOWER["lowering、合法化、DAG 合并"]
        LOWER --> SELECT["指令选择<br/>目标 MachineInstr"]
        SELECT --> ALLOC["寄存器分配<br/>虚拟寄存器变为 V1～V7"]
        ALLOC --> PSEUDO["伪指令展开<br/>后续机器指令处理"]
        PSEUDO --> PRINT["AsmPrinter、MCInst、InstPrinter"]
        PRINT --> ASM["program.s"]
    end
    LLC -.->|提供代码生成实现| CHECK
```

这个顺序是理解用的主线。LLVM 内部有多次合并、调度和清理，并非每个框只执行一次操作。本项目使用 SelectionDAG 和对应的代码生成流水线，不能据此认为 GlobalISel 等其他路径也已实现。

后端以本地实验目标的方式编入专用工具链。本项目的接入方式没有要求用户在运行时把一个 `.so` 插件动态加载进普通系统 llc。

## 2. 源码目录中每个部分负责什么

后端根目录是 [Warp32](../engine/compiler/llvm-target/Warp32)。

| 文件或目录 | 它回答的问题 |
|---|---|
| [TargetInfo/Warp32TargetInfo.cpp](../engine/compiler/llvm-target/Warp32/TargetInfo/Warp32TargetInfo.cpp) | 这个目标叫什么？对应哪个 Triple 架构？ |
| [Warp32TargetMachine.cpp](../engine/compiler/llvm-target/Warp32/Warp32TargetMachine.cpp) | 数据布局、内核合法性检查、代码生成 pass 怎么接入？ |
| [Warp32Subtarget.cpp](../engine/compiler/llvm-target/Warp32/Warp32Subtarget.cpp) | 当前目标的指令、寄存器和 lowering 对象怎样组合？ |
| [Warp32RegisterInfo.td](../engine/compiler/llvm-target/Warp32/Warp32RegisterInfo.td) | 有哪些寄存器？寄存器类能保存什么值？ |
| [Warp32RegisterInfo.cpp](../engine/compiler/llvm-target/Warp32/Warp32RegisterInfo.cpp) | 哪些寄存器保留？spill 的地址怎样落地？ |
| [Warp32InstrInfo.td](../engine/compiler/llvm-target/Warp32/Warp32InstrInfo.td) | 指令操作数、匹配规则、汇编格式是什么？ |
| [Warp32ISelLowering.cpp](../engine/compiler/llvm-target/Warp32/Warp32ISelLowering.cpp) | 通用 IR/DAG 操作怎样改写为目标能处理的形式？ |
| [Warp32ISelDAGToDAG.cpp](../engine/compiler/llvm-target/Warp32/Warp32ISelDAGToDAG.cpp) | DAG 节点怎样选择为目标指令？ |
| [Warp32InstrInfo.cpp](../engine/compiler/llvm-target/Warp32/Warp32InstrInfo.cpp) | COPY、spill 和访存伪指令怎样实现？ |
| [Warp32FrameLowering.cpp](../engine/compiler/llvm-target/Warp32/Warp32FrameLowering.cpp) | 寄存器溢出所需的私有 scratch 怎样规划？ |
| [Warp32AsmPrinter.cpp](../engine/compiler/llvm-target/Warp32/Warp32AsmPrinter.cpp) | MachineInstr 怎样送给汇编输出层？ |
| [MCTargetDesc](../engine/compiler/llvm-target/Warp32/MCTargetDesc) | MC 元数据与指令文本打印怎样注册？ |
| [IntrinsicsWarp32.td](../engine/compiler/llvm-ir/IntrinsicsWarp32.td) | llvm.warp32.* 的签名、类型和内存效果是什么？ |

初学时先沿本章看函数和小片段，不必按文件顺序通读所有代码。该后端保留了原工程的其他功能，本章只追踪课程固定的 ABI2、INT32 vector add。

## 3. 第一个接入点：LLVM 怎样认识 warp32 这个名字

驱动实际调用的关键参数是：

```text
llc -mtriple=warp32-unknown-none -O2 -filetype=asm -verify-machineinstrs ...
```

Triple 可以理解为目标身份。这里的架构是 warp32，vendor 和 OS 位置用 unknown/none 表示。

[Triple 补丁](../engine/compiler/patches/llvm-20.1.8-warp32-triple.patch) 修改固定 LLVM 20.1.8 的 Triple.h / Triple.cpp，增加架构枚举、字符串解析、名字和 32 位、小端等属性。仅在项目里创建一个名为 Warp32 的文件夹，LLVM 的目标解析器还不会自动理解它。

随后，TargetInfo 中注册：

```cpp
RegisterTarget<Triple::warp32> X(getTheWarp32Target(), "warp32",
                               "Warp32 32-lane SIMD [experimental]", "Warp32");
```

这把 `Triple::warp32` 和目标对象、命令行名字关联起来。`llc --version` 中出现 warp32，说明这个目标已被构建和注册；它只证明目标可见，还没有证明内核能编译或 RTL 能运行。

## 4. 四组初始化函数怎样把组件接起来

| 初始化入口 | 注册内容 | 作用 |
|---|---|---|
| LLVMInitializeWarp32TargetInfo | RegisterTarget | 提供目标身份 |
| LLVMInitializeWarp32Target | RegisterTargetMachine | 提供 Warp32TargetMachine 的创建方式，并初始化 selector pass |
| LLVMInitializeWarp32TargetMC | MCAsmInfo / MCInstrInfo / MCRegisterInfo / MCSubtargetInfo / MCInstPrinter | 提供 MC 层描述与打印器 |
| LLVMInitializeWarp32AsmPrinter | RegisterAsmPrinter | 提供机器指令输出 pass |

这些函数分别位于 TargetInfo、TargetMachine、MCTargetDesc 和 AsmPrinter 的源码中。llc 启动时初始化已构建的目标、MC 和汇编打印器，之后通过 TargetRegistry 根据 Triple 找到目标并创建 TargetMachine。

可以理解成：LLVM 的通用流水线负责组织步骤，Warp32 在指定接口上提供自己的实现。RegisterTargetMachine 不是把 RTL 文件交给 LLVM，而是告诉 LLVM 用哪个 C++ 对象生成这颗 GPU 的代码。

## 5. TableGen：用描述文件生成重复的目标代码

`.td` 是 TableGen 描述文件。我们声明寄存器、指令及匹配规则，由 llvm-tblgen 生成 C++ 表和匹配器。

[CMakeLists.txt](../engine/compiler/llvm-target/Warp32/CMakeLists.txt) 生成：

| 生成文件 | 描述来源和用途 |
|---|---|
| Warp32GenRegisterInfo.inc | 寄存器编号、寄存器类等 |
| Warp32GenInstrInfo.inc | 指令枚举和操作数等描述 |
| Warp32GenSubtargetInfo.inc | CPU/subtarget 信息 |
| Warp32GenDAGISel.inc | DAG 到目标指令的匹配代码 |
| Warp32GenAsmWriter.inc | 按指令格式打印汇编文本 |

这些 `.inc` 在构建目录中生成，不应手工修改。目标的 `.cpp` 会包含它们，例如 selector 中的 `SelectCode(N)` 使用生成的 DAG 匹配器。

以真实的 ADD 定义为例：

```tablegen
def ADD : Warp32Inst<(outs VR:$rd), (ins VR:$rs1, VR:$rs2),
    "ADD $rd, $rs1, $rs2",
    [(set VR:$rd, (v32i32 (add VR:$rs1, VR:$rs2)))]> {
  let isCommutable = 1;
  let mayLoad = 0;
  let mayStore = 0;
}
```

逐项读：outs 是一个目标寄存器；ins 是两个源寄存器；字符串是汇编打印格式；Pattern 表示 v32i32 的 add 可以选择这条指令；isCommutable 允许交换两个输入；最后两项说明 ADD 本身不访问内存。

这里的 Pattern 不负责计算结果。它帮助编译器选择指令；真正的加法电路在 RTL 中实现。

## 6. TargetMachine：建立这颗 GPU 的编译环境

Warp32TargetMachine 持有 Subtarget，提供目标数据布局、代码生成配置和输出入口。Subtarget 组合目标的 instruction info、register info、frame lowering 和 target lowering 等接口。

数据布局字符串是：

```text
e-p:32:32-i32:32-i64:64-v1024:1024-n32-S1024
```

本例重点是：`e` 表示小端；`p:32:32` 指针大小及 ABI 对齐为 32 位；`i32:32` 表示 32 位整数的 ABI 对齐；`v1024:1024` 描述 1024 位向量的对齐；`S1024` 描述栈对齐约束。布局里出现某个类型或栈对齐，不等于支持该类型的全部计算、普通函数调用或通用栈。

课程中一个向量有 32 个 i32，大小为 1024 位，即 128 字节。全局加载的指针仍可只有 4 字节对齐，不能把向量类型布局中的 128 字节对齐误当成 LOADG 起始地址必须满足的要求。

createPassConfig 返回 Warp32PassConfig；addInstSelector 插入 createWarp32ISelDag。代码中还有 SIMT 的准备和布局 pass，但本课程没有开启 SIMT，不能把它们当成本例掩码 if 的执行机制。

## 7. 为什么先检查 IR 子集

addPassesToEmitFile 先加入 Warp32ValidateKernel，再进入 LLVM 的代码生成流水线。这样，即使某个不支持的操作后来可能被优化删除，也不能绕过入口检查。

对 vector add，检查涉及：

- 恰好一个符合约定的 kernel，返回 void，并带有 warp32-kernel=v2 属性。
- 参数为受支持的 i32 和设备指针，数量符合参数槽限制。
- 向量宽度、比较和访存 intrinsic 的类型正确。
- 连续向量的统一起点来自可以证明为 uniform 的索引和指针。
- LOAD/STORE 的内存效果与只读/只写定义一致。

uniform 的意思是本 warp 内各 lane 共用同一个值，例如 n、blockIdx 和数组当前 block 的起始地址；threadIdx 和每线程索引则会变化。这个区分决定一个 LOADG 的统一起点是否成立。

验证器不是优化器，也不会执行内核。它的作用是明确当前实现能接受什么。

## 8. intrinsic 怎样接入 LLVM，为什么名字还不够

IR 中的：

```llvm
call <32 x i32> @llvm.warp32.load.global.masked.v32i32.p1(...)
```

通过 IntrinsicsWarp32.td 注册，核心定义是：

```tablegen
def int_warp32_load_global_masked : DefaultAttrsIntrinsic<[llvm_anyvector_ty],
    [llvm_anyptr_ty, LLVMMatchType<0>], [IntrReadMem]>;
```

返回一个向量；参数包含指针和匹配该向量类型的条件；IntrReadMem 表示读内存。store 的定义使用 IntrWriteMem。

[intrinsic 补丁](../engine/compiler/patches/llvm-20.1.8-warp32-intrinsics.patch) 把该 td 纳入 LLVM 的 Intrinsics.td，并生成 IntrinsicsWarp32.h。后端可以用 `Intrinsic::warp32_load_global_masked` 这样的枚举识别操作，LLVM 也能验证签名和效果。

因此，单独把普通函数命名成 llvm.warp32.xxx 并不能替代 intrinsic 定义、注册及目标 lowering。

## 9. 参数怎样变成 SREG，结束怎样变成 HALT

LowerFormalArguments 在 Warp32ISelLowering.cpp 中逐个处理参数，为第 I 个参数创建：

```text
Warp32ISD::CONTEXT(selector=I)
```

TableGen 的 Warp32Context / SREG 规则将这个节点选择成 SREG。于是 a/b/c/n 的参数槽 0/1/2/3，分别能通过 `SREG ...,0/1/2/3` 取得。

blockid intrinsic 也在 lowering 时变成 CONTEXT，不过 selector 为 8。它和普通参数走相似的读上下文指令，因此最后看到 `SREG V1,8`。

LowerReturn 把 `ret void` 转为带 chain 的 Warp32ISD::HALT，再选择为 HALT。chain 将结束与之前的副作用顺序关联，避免在应完成的存储之前结束内核。

这是一套 kernel 启动 ABI：主机通过启动上下文传参数。不能把 CPU 常规函数调用使用的参数寄存器约定套进来。

## 10. lowering 与指令选择分别做什么

lowering 先把操作改写为目标可处理的形式；指令选择再把节点落实为目标 MachineInstr。

构造 TargetLowering 时，代码为类型注册 VR 寄存器类，并给操作设置动作：Legal 表示此类型的操作可继续处理；Custom 表示交给自定义 LowerOperation；Expand 表示用其他操作展开。Legal 还需要相应的选择规则，不是声明一句就能让硬件执行。

| 本例输入 | lowering / 选择 | 最终可见效果 |
|---|---|---|
| blockid() | CONTEXT 8 → SREG | 读取 block 编号 |
| laneid() | LANEID 节点 → LANEID | 得到 0～31 |
| splat(base) | SPLAT 节点，selector 产生 COPY | 可与原广播值合并，无须额外复制 |
| bid*blockDim | 固定 32 的专用展开 → 五个 ADD | 形成 block 起始元素偏移 |
| GEP 的元素缩放 | 本例标量缩放 lowering → 两个 ADD | 将元素偏移乘 4 变成字节偏移 |
| icmp ult | CMP 节点，条件编号 6 | 打印 CMP.ULT |
| add v32i32 | Legal + TableGen ADD pattern | 一条向量 ADD |
| masked load/store | 目标内存节点 → GLOBAL_LOAD/STORE 伪指令 | 留待后续展开 |

当前后端保留了旧索引展开的兼容路径，因此出现五次和两次翻倍。它还有原生 MUL/SHL 的规则及可选优化，不应据此说这颗 GPU 没有乘法或移位。

Warp32DAGToDAGISel::Select 处理少量特殊节点，剩余调用生成的 SelectCode。比如 SPLAT 被转为 COPY，标准 ADD 则主要依赖 TableGen 规则。

## 11. 实际观察第一站：指令选择后的 MIR

MIR 是 Machine IR：已经有目标机器指令，但还可以保留虚拟寄存器和伪指令。完整摘录：[01-finalize-isel.body.txt](../examples/vector_add/backend/01-finalize-isel.body.txt)。

其中几行实际输出是：

```text
%0:vr = SREG 8
%1:vr = ADD %0, %0
...
early-clobber %16:vr = GLOBAL_LOAD killed %15, %11 :: (load (s1024), align 4)
...
%20:vr = ADD killed %19, killed %16
GLOBAL_STORE killed %20, killed %22, %11 :: (store (s1024), align 4)
HALT
```

`%20:vr` 是虚拟寄存器，和 LLVM IR 的 `%w20` 没有固定关系；`:vr` 表示目标 VR 寄存器类。`killed` 是活跃性信息，表示该输入旧值在此处最后使用，不是“杀死一个 CUDA 线程”。

`(s1024)` 表示 1024 位，即 128 字节的内存访问描述，不是 1024 字节。它描述整组向量的保守内存效果；当只有 5 条 lane 有效时，真实 RAM 事务仍只有对应的 5 个字。

## 12. 谁决定使用 V1、V2、V3

寄存器描述定义 V0～V7，每个物理向量寄存器有 32×32=1024 位数据。getReservedRegs 保留 V0，其余 V1～V7交给分配器。

V0 只有在 ABI 要求的复位和禁止写入条件下，才能被编译器当成全零寄存器；RTL 本身并非一个永远不能写 V0 的设计。

本例使用 LLVM 通用的优化寄存器分配流程；目标提供寄存器类、保留寄存器、COPY 和 spill 等接口。我们没有在打印汇编时根据变量名随意指定寄存器。

[第二站的实际 MIR](../examples/vector_add/backend/02-virtregrewriter.body.txt) 中：

```text
early-clobber $v4 = GLOBAL_LOAD killed $v3, $v2 :: (load (s1024), align 4)
...
early-clobber $v5 = GLOBAL_LOAD killed $v3, $v2 :: (load (s1024), align 4)
$v3 = ADD killed $v5, killed $v4
```

这里已从 `%16:vr` 一类名字变成物理 `$v4`、`$v5`。输入旧值用完后，原来存放地址的 V3 可以保存加法结果。COPY 如果能通过分配到同一物理寄存器消除，就不会出现在最终汇编中。

如果无法消除物理复制，copyPhysReg 可通过 `ADD 目标,源,V0` 实现。寄存器不够时，storeRegToStackSlot/loadRegFromStackSlot 产生 spill/reload，frame lowering 将其落到显式配置的私有 scratch 字地址。它不是一个通用 CPU 栈；本 vector add 没有实际发生 spill。

## 13. 为什么 GLOBAL_LOAD 要等分配寄存器后再展开

GLOBAL_LOAD 是伪指令，RTL 不直接识别。它先把“一次带掩码加载”作为一个完整操作交给调度和分配阶段。

在 expandPostRAPseudo 中，这条物理寄存器伪指令：

```text
$v4 = GLOBAL_LOAD $v3, $v2
```

被展开为 [第三站的实际指令束](../examples/vector_add/backend/03-postrapseudos.body.txt)：

```text
BUNDLE implicit-def $v4, implicit $v2, implicit $v3 {
  $v4 = MOVI 0
  SETMASK $v2
  $v4 = LOADG $v3 :: (load (s1024), align 4)
  MASKALL
}
```

MOVI 保证无效 lane 的结果为零；SETMASK 安装条件；LOADG 访问有效 lane；MASKALL 恢复默认执行范围。

**early-clobber 的作用：** 目标寄存器会在 MOVI 时先被覆盖，因此不能与仍要读取的条件寄存器或指针寄存器重叠。否则，先清零目标就可能破坏稍后 SETMASK 或 LOADG 所需的输入。TableGen 中的 `@earlyclobber $rd` 把这个约束告诉寄存器分配器。

**BUNDLE 的作用：** 将临时改变掩码的区域作为指令束保护，避免后续处理把无关的复制、spill 或其他指令插入其间。指令束只是编译器内部表示，输出汇编时没有 BUNDLE 机器指令。

GLOBAL_STORE 类似，但不需要清零读取结果，只展开为 SETMASK、STOREG、MASKALL。第三站共有三个指令束：两次加载和一次存储。

## 14. 内存依赖怎样保留

读取数组是可观察的内存操作。后端通过 intrinsic 的 IntrReadMem/IntrWriteMem、getTgtMemIntrinsic 提供的 MOLoad/MOStore、align=4，以及带 chain 和内存操作数的 DAG 节点保留这些语义。

chain 表示编译器中的副作用顺序依赖，不能当作硬件的时钟信号。它帮助代码生成保持必要的内存顺序；未知指针别名采用保守处理。

两个互不依赖的输入读取可以发生重排，所以本例先加载 b，再加载 a。最终存储仍依赖加法结果，不能跑到输入计算之前。LOADG 的同步 RAM 等待由 RTL 控制，LLVM 没有在这份汇编中插入等待用 NOP。

## 15. 最后怎样打印成 program.s

Warp32AsmPrinter 遍历 MachineFunction 中的机器指令，将真实指令和操作数转换为 MCInst，交给 MCStreamer。MCTargetDesc 注册 Warp32InstPrinter，后者使用 TableGen 生成的汇编打印规则。

```mermaid
flowchart LR
    MI["MachineInstr<br/>$v3 = ADD $v5, $v4"]
    MI --> MC["MCInst<br/>ADD 操作码与三个物理寄存器"]
    MC --> TEXT["汇编文本<br/>ADD V3, V5, V4"]
```

这时虚拟寄存器必须已经消失；如果仍有虚拟寄存器到达打印器，代码会报错。IMPLICIT_DEF、KILL 等编译器标记不输出为硬件指令。

本项目输出平坦 ROM 汇编，不输出普通 .text/.globl 等对象文件指令。某些内部类基于 ELF 基础设施，并不代表已经提供完整 ELF、链接器、MC 汇编解析器或 MC 机器码编码器；当前 addPassesToEmitFile 明确限制为汇编输出。

因此，本链路的最后一段仍然是：

```mermaid
flowchart LR
    LLVM["LLVM"] --> ASM["program.s"]
    ASM --> ASSEMBLER["项目 warp32_asm.py"]
    ASSEMBLER --> HEX["program.hex"]
    HEX --> ROM["RTL 指令 ROM"]
```

LLVM 的 `.td` 里描述了指令和文本格式，本项目的最终位编码由独立 Python 汇编器实现，硬件字段和行为由 RTL 实现。

## 16. 构建脚本实际修改了哪里

[apply_llvm_overlay.py](../engine/tools/apply_llvm_overlay.py) 对专用固定版本源码树执行这些工作：

| 仓库内的源 | 专用 LLVM 树中的位置或作用 |
|---|---|
| compiler/patches/*triple.patch | 修改 llvm/include/llvm/TargetParser/Triple.h 和 llvm/lib/TargetParser/Triple.cpp |
| compiler/patches/*intrinsics.patch | 修改 llvm/include/llvm/IR/Intrinsics.td 和其 CMakeLists.txt |
| compiler/llvm-ir/IntrinsicsWarp32.td | 复制到 llvm/include/llvm/IR/ |
| compiler/llvm-target/Warp32/ | 复制到 llvm/lib/Target/Warp32/ |
| LLVM_EXPERIMENTAL_TARGETS_TO_BUILD=Warp32 | 将本地目标加入 CMake 构建 |

表中的 compiler 路径相对于 engine。脚本校验固定归档标记、补丁应用前后 SHA256 和以前的覆盖清单，拒绝覆盖未知改动。之后 CMake 运行 TableGen 并构建 LLVMWarp32Info、LLVMWarp32Desc、LLVMWarp32CodeGen 等组件，链接到对应工具。

要修改后端，修改仓库中的源文件后运行配套构建流程，而非只改 build 目录中自动生成的 `.inc`。安装一个普通发行版 llc，也不会自动获得这些补丁和组件。

完整环境命令见 [第 6 章](06-build.md)。本章的 MIR 验证重用了已有固定 SDK，没有宣称本次从零重建整套 LLVM。

## 17. 自己导出三个阶段

工具链已就绪时，从仓库根目录运行：

```powershell
python scripts/inspect-backend.py
```

已有兼容固定 SDK 时显式指定 Linux 根目录：

```powershell
python scripts/inspect-backend.py --toolchain-root /home/your-user/your-sdk/llvm-20.1.8
```

该脚本对同一份固定 IR 分别运行三次 llc，使用以下停止点：

| 参数 | 观察内容 |
|---|---|
| -stop-after=finalize-isel | 指令选择后的虚拟寄存器与 GLOBAL_LOAD/STORE |
| -stop-after=virtregrewriter | 虚拟寄存器重写为物理寄存器之后 |
| -stop-after=postrapseudos | 物理寄存器伪指令展开之后 |

文件位于 build/backend-walkthrough/。`.mir` 是完整 MIR；`.body.txt` 仅为方便阅读的函数体摘录，不能把摘录当作完整可重新载入的 MIR。原始命令和报告留在 build 中；可提交的摘录及其哈希在 [backend/provenance.json](../examples/vector_add/backend/provenance.json)。

脚本检查版本和关键阶段形态，所有阶段成功才记录 PASS。它既不运行 RTL，也不证明当前后端的所有功能均已验证。实际电路执行仍使用 lesson.py rtl/cuda。

## 18. 用一行加法串起所有接口

```mermaid
flowchart TB
    CUDA["CUDA<br/>c[i] = a[i] + b[i]"]
    CUDA --> IR["项目 CUDA 前端<br/>生成 add 向量 IR"]
    IR --> LOWER["TargetLowering<br/>将 v32i32 ADD 标为 Legal"]
    LOWER --> SELECT["TableGen ADD Pattern<br/>选择 Warp32::ADD"]
    SELECT --> VIRTUAL["MachineInstr<br/>引用虚拟 VR 寄存器"]
    VIRTUAL --> PHYSICAL["LLVM 寄存器分配<br/>V3、V5、V4"]
    PHYSICAL --> ASM["AsmPrinter / InstPrinter<br/>ADD V3, V5, V4"]
    ASM --> HEX["Python 汇编器<br/>0x27600000"]
    HEX --> RTL["RTL 译码与执行<br/>各有效 lane 的 V3 = V5 + V4"]
```

要新增一条硬件能力，需要分别考虑 IR 表达、入口检查、目标 lowering、指令选择/约束、打印与编码，以及 RTL 和端到端验证。TableGen 增加一个名字，并不会自动为 RTL 创建电路。

## 19. 失败时先定位哪一层

| 现象 | 优先检查 |
|---|---|
| llc --version 没有 warp32 | 构建配置、目标是否编入、目标初始化 |
| Triple 或 intrinsic 无法识别 | 固定版本补丁及 intrinsic 生成表 |
| Warp32: unsupported… | 入口检查和 ABI/子集要求 |
| Cannot select… | lowering、类型合法性及 TableGen Pattern |
| 虚拟寄存器/寄存器类或 spill 错误 | VR 描述、分配约束、COPY/scratch 接口 |
| GLOBAL_LOAD 没展开或掩码破坏 | expandPostRAPseudo、early-clobber 和 BUNDLE |
| program.s 对，但 HEX/RTL 结果错 | 汇编器编码、ISA/ABI 约定和 RTL 行为 |

建议阅读源码顺序：TargetInfo → TargetMachine 的尾部入口 → InstrInfo.td 的 ADD → ISelLowering 的参数/返回及本例操作 → 三份 MIR → expandPostRAPseudo → AsmPrinter。这样每一步都有 vector add 的具体生成物可对照。
