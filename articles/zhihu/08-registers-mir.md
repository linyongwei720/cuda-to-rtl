# 从 CUDA 到 RTL（8）：V1 是谁分配的？用三份 MIR 看寄存器和伪指令

看最终汇编时，V1～V5 的用途不断变化。它们先保存 block 信息和地址，随后又保存输入和结果。

这些编号是怎样决定的？一条 LLVM 加载又是在哪一步变成 MOVI、SETMASK、LOADG 和 MASKALL？

这次不从最终汇编倒猜，直接看 LLVM 在三个停止点导出的真实 MIR。

## MIR 已经比 LLVM IR 更接近机器

LLVM IR 的 add 主要表达计算。MIR，也就是 Machine IR，已经可以包含 SREG、ADD、GLOBAL_LOAD 等目标机器指令，但还可能使用虚拟寄存器和伪指令。

仓库提供了导出命令。工具链就绪后运行：

```powershell
python scripts/inspect-backend.py
```

已有兼容固定 SDK 时，用 --toolchain-root 指定 Linux 根目录。脚本以相同 IR 分别在 finalize-isel、virtregrewriter、postrapseudos 后停止，生成完整 MIR 和便于阅读的函数体摘录。

这只检查编译器内部阶段，不执行 RTL。真正运行硬件仍使用 lesson.py rtl 或 cuda。

## 第一站：有目标指令，还没有物理编号

指令选择后的实际输出中有：

```text
%0:vr = SREG 8
%1:vr = ADD %0, %0
```

%0 和 %1 是虚拟寄存器，:vr 表示目标的 VR 寄存器类。它们不是最终硬件中的 V0、V1，也不是 LLVM IR 中同编号的中间值。

后面能看到两条加载及数据加法：

```text
early-clobber %16:vr = GLOBAL_LOAD killed %15, %11 :: (load (s1024), align 4)
early-clobber %19:vr = GLOBAL_LOAD killed %18, %11 :: (load (s1024), align 4)
%20:vr = ADD killed %19, killed %16
```

这里摘录了相关行，中间还有地址准备。指令已选出来，分配器仍可根据这些值的存活范围安排实际寄存器。

killed 是编译器的活跃性标记，表示旧值在这里最后使用，并不表示结束一个 CUDA 线程。

## 第二站：虚拟寄存器变成 V1～V7

目标描述告诉 LLVM：有 V0～V7，每组可以容纳 32 个 32 位元素；V0 被 ABI 保留，其余可用于普通临时值。

本例走 LLVM 的通用优化寄存器分配流程。目标提供寄存器类、约束、复制和 spill 接口，LLVM 根据数据存活关系完成分配。

分配后的对应片段变成：

```text
early-clobber $v4 = GLOBAL_LOAD killed $v3, $v2 :: (load (s1024), align 4)
early-clobber $v5 = GLOBAL_LOAD killed $v3, $v2 :: (load (s1024), align 4)
$v3 = ADD killed $v5, killed $v4
```

现在出现的是物理 $v4、$v5、$v3。两次加载之间的地址准备会复用 V3，最后数据加法也使用 V3 保存结果，因为旧地址已经用完。

这解释了为什么寄存器不需要与源码变量一一绑定。值不再被使用后，位置就可以交给后面的计算。

## early-clobber 为什么必须存在

普通加法经常可以把结果放回某个输入寄存器，但这里的 GLOBAL_LOAD 有特殊要求。

它将来要先执行 MOVI 清零目标，再读取条件、安装掩码、读取指针并访问 RAM。如果目标与仍要使用的条件或指针寄存器重叠，清零会提前破坏输入。

所以 TableGen 对加载目标标记 early-clobber，告诉分配器：这个目标会在操作过程中较早被改写，不能与相应输入重叠。

这个约束让分配器理解将来展开的真实行为，即使当前 MIR 中还只有一条伪指令。

## 第三站：一次加载展开成一个指令束

在 expandPostRAPseudo 之后，实际 MIR 出现：

```text
BUNDLE implicit-def $v4, implicit $v2, implicit $v3 {
  $v4 = MOVI 0
  SETMASK $v2
  $v4 = LOADG $v3 :: (load (s1024), align 4)
  MASKALL
}
```

四条指令共同完成 IR 的 masked load 语义。BUNDLE 将这个临时改变掩码的区域作为一个指令束保护，避免后续处理把不相关指令插到中间。

它不表示四条指令在同一个周期执行。最终汇编里也没有一条叫 BUNDLE 的硬件指令，打印器输出的是内部真实指令。

GLOBAL_STORE 则展开为 SETMASK、STOREG、MASKALL，不需要先为加载结果清零。本例一共出现三个访存指令束：两次读、一次写。

```mermaid
flowchart TB
    ISEL["选择后<br/>虚拟寄存器 + GLOBAL_LOAD"]
    ISEL --> ALLOC["分配后<br/>物理 V 寄存器 + GLOBAL_LOAD"]
    ALLOC --> EXPAND["伪指令展开后<br/>MOVI、SETMASK、LOADG、MASKALL"]
    EXPAND --> ASM["汇编打印<br/>真实指令文本"]
```

## 内存注释不是实际有效 lane 数

MIR 中的 (s1024) 表示 1024 位，也就是 128 字节的整组向量内存描述；align 4 表示四字节对齐。

它并不意味着 N37 第二个 block 也必须读取 32 个有效元素。真实请求仍由 active_mask 控制，该 block 的每次数组加载只有 5 个 lane 字读取。

编译器使用这些内存描述和依赖关系来保持正确顺序，硬件用 mask 和 RAM 接口控制实际事务。两者关注不同层次。

## 寄存器不够时怎么办

目标还提供 spill/reload 接口，把临时值放入显式配置的私有 scratch，再在需要时重新加载。frame lowering 会将编译器内部的槽位转换成固定的字地址。

这不是完整的普通 CPU 调用栈。本例没有发生 spill，保留该机制是为了说明寄存器分配需要哪些目标接口，而不是为本例多算出额外访存。

最后 AsmPrinter 将 MachineInstr 转成 MCInst，交给指令打印器产生文本。此时如果仍残留虚拟寄存器，后端会报错；最终机器码编码仍由项目 Python 汇编器完成。

下一篇回到运行侧：即使已经生成了正确指令，CPU 的 <<<>>> 还要经过哪些步骤，才能让 RTL 真正开始执行？

真实摘录：[三个 MIR 阶段](https://gitee.com/linyongwei/cuda-to-rtl/tree/main/examples/vector_add/backend)、[导出脚本](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/scripts/inspect-backend.py)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 7 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/07-llvm-target.md) · [下一篇：第 9 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/09-runtime.md)
