# 从 CUDA 到 RTL（7）：LLVM 怎样认识一颗新 GPU？从注册目标到选择指令

上一份汇编不是用字符串模板把 CUDA 逐行替换出来的。它经过了真正的 LLVM 目标代码生成流程。

问题是，普通 LLVM 没有 Warp32 这个目标。我们需要在哪些地方提供信息，才能让 llc 根据向量 IR 选择自己的 GPU 指令？

这一篇先解释“接入目标”和“选出指令”，寄存器分配与伪指令展开留到下一篇。

## 先区分构建时与编译时

构建时，我们把目标身份、intrinsic 和后端实现加入固定 LLVM 源码，生成包含 Warp32 的 llc。

使用时，驱动指定 -mtriple=warp32-unknown-none，让这个 llc 为 Warp32 编译内核。

```mermaid
flowchart TB
    SOURCE["固定 LLVM 20.1.8 源码"] --> BUILD["补丁、后端源码、TableGen、C++ 构建"]
    TARGET["Warp32 目标描述与实现"] --> BUILD
    BUILD --> LLC["含 Warp32 的 llc"]
    IR["kernel.ll"] --> CODEGEN["选择 Warp32 并执行代码生成"]
    LLC --> CODEGEN
    CODEGEN --> ASM["program.s"]
```

本项目将实验目标编入专用工具链。安装一个普通发行版 llc，不会自动得到仓库里的后端。

## 第一关：识别 warp32 这个名字

Triple 是 LLVM 使用的目标身份。项目补丁为固定版本的 Triple.h、Triple.cpp 增加 warp32 架构，以及相关的名字解析、32 位和小端属性。

随后 TargetInfo 注册目标对象：

```cpp
RegisterTarget<Triple::warp32> X(getTheWarp32Target(), "warp32",
                               "Warp32 32-lane SIMD [experimental]", "Warp32");
```

这将架构枚举、命令行名字和目标对象连接起来。llc --version 能列出 warp32，是最初步的检查，但还不能证明某段内核可以正确编译。

目标还注册 TargetMachine、MC 层信息和 AsmPrinter。llc 初始化这些已构建组件，再根据 Triple 查找并创建相应的目标实现。

## TargetMachine 为通用流水线提供目标环境

Warp32TargetMachine 保存目标布局与 Subtarget，提供代码生成 pass 配置和输出入口。

它告诉 LLVM 指针是 32 位、整数和向量怎样对齐，并把目标的寄存器、指令、frame lowering 和 target lowering 等接口组合起来。

数据布局不是能力承诺。例如布局里描述了某个整数类型的对齐，不意味着已支持它的全部运算；描述栈对齐，也不等于已经实现普通 CPU 那样的调用栈。

课程的 kernel 使用设备指针和 i32 参数，向量是 32 个 i32。后端必须在这个约定下解释 IR，而不是沿用运行 llc 的 x86 主机布局。

## 用 TableGen 描述寄存器与指令

LLVM 后端常用 .td 文件描述目标信息，再由 llvm-tblgen 生成 C++ 表和匹配器。

Warp32RegisterInfo.td 描述 V0～V7 和 VR 寄存器类。Warp32InstrInfo.td 描述指令的输入、输出、内存效果、打印格式和匹配规则。

例如，ADD 的真实定义包含：

```tablegen
def ADD : Warp32Inst<(outs VR:$rd), (ins VR:$rs1, VR:$rs2),
    "ADD $rd, $rs1, $rs2",
    [(set VR:$rd, (v32i32 (add VR:$rs1, VR:$rs2)))]> {
  let isCommutable = 1;
  let mayLoad = 0;
  let mayStore = 0;
}
```

outs 和 ins 定义目标及输入。Pattern 表明一个 v32i32 add 可以选择为 ADD，字符串说明最后怎样打印它。isCommutable 允许交换两输入，mayLoad/mayStore 说明它不访问内存。

这段定义帮助编译器选择指令，加法结果仍由 RTL 电路计算。

## 为什么还需要检查 IR

Warp32ValidateKernel 在代码生成优化之前检查入口子集。它要求内核标记、参数类型、向量宽度、地址空间和内存效果符合当前实现。

这样，不支持的操作不会因为后来恰好能被优化删除，就偷偷绕过入口约束。

对连续 LOADG，一个关键检查是指针起点必须 uniform，也就是整组 lane 共用同一个值。lane 差异由指令的连续地址语义表达。

因此，“一个类型在 LLVM 中存在”与“这个后端允许它出现在内核中”是两回事。合法性检查明确限定了已实现的范围。

## intrinsic 需要注册，不只是取个名字

本项目在 IntrinsicsWarp32.td 中定义 llvm.warp32.* 的签名和效果，并通过补丁纳入 LLVM，生成可供 C++ 使用的 intrinsic 枚举。

masked load 被标记为读内存，store 被标记为写内存。后端识别相应 ID，构造带内存依赖的目标节点。

仅把一个普通函数命名为 llvm.warp32.xxx，并不能替代这些定义、类型验证和 lowering。

## lowering 和选择指令各负责一段

SelectionDAG 将计算和内存依赖组织成图。TargetLowering 指定哪些操作可直接处理，哪些要展开，哪些由目标自定义改写。

在本例中，blockid 变为 selector=8 的 CONTEXT 节点，随后匹配 SREG；laneid 变为 LANEID；固定 blockDim 的乘法展开成翻倍；向量加法则通过 TableGen Pattern 选择 ADD。

内核参数也在 LowerFormalArguments 中变成对应槽位的 CONTEXT 节点，所以 a/b/c/n 可以通过 SREG 0/1/2/3 读取。ret void 则在 LowerReturn 中变成与副作用顺序关联的 HALT。

指令选择器处理一些特殊节点，其余交给 TableGen 生成的 SelectCode。此时得到的是 MachineInstr，还可能使用虚拟寄存器，也可能包含 GLOBAL_LOAD 这样的伪指令。

## 后端源码怎样进入实际 LLVM 树

仓库保留 Triple/intrinsic 补丁、目标源码、版本锁和覆盖工具。构建时将 Warp32 目标同步到专用 LLVM 的 lib/Target/Warp32，并启用实验目标构建配置。

CMake 运行 TableGen，生成寄存器描述、指令描述、DAG 匹配器和汇编打印器等文件，再与 C++ 实现一起构建目标组件。生成的 .inc 不应手工维护，应修改描述文件后重建。

本系列的实际运行重用了已有固定 SDK，没有把从零构建 LLVM 写成本次已经执行的结果。完整搭建步骤和来源校验在仓库中提供。

下一篇观察三份真实 MIR：为什么一开始有很多虚拟寄存器，最后却只用了少量 V 寄存器？为什么一次加载直到后面才变成四条指令？

源码入口：[Warp32 后端](https://gitee.com/linyongwei/cuda-to-rtl/tree/main/engine/compiler/llvm-target/Warp32)、[后端接入详解](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/08-llvm-backend.md)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 6 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/06-assembly.md) · [下一篇：第 8 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/08-registers-mir.md)
