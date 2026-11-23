# 从 CUDA 到 RTL（6）：一行加法为何生成 31 条指令？逐行拆解汇编

如果只看 c[i]=a[i]+b[i]，可能会猜程序只需两次读取、一次加法、一次存储。

但实际内核还要确定 i、检查边界、读取参数和计算地址。把这些工作都列出来，31 条指令就不难理解了。

下面按真实汇编的执行顺序分组。设 bid=blockIdx.x，base=bid*32，A/B/C 为三个数组的起始字节地址。

## 第 1～8 行：计算每个线程的索引

```asm
SREG V1, 8
ADD V1, V1, V1
ADD V1, V1, V1
ADD V1, V1, V1
ADD V1, V1, V1
ADD V1, V1, V1
LANEID V2
ADD V2, V1, V2
```

SREG 读取 bid，五次翻倍将它乘以 32，所以第 6 行后 V1 中各 lane 都是 base。

LANEID 将 V2 设为 0～31。再与 V1 相加，第 8 行后的 V2 就是 base～base+31，对应 CUDA 的 i。

为什么不用 MUL？本例的默认 lowering 保留了固定 blockDim 的兼容展开方式。后端还有其他整数指令能力，不能仅凭这一份程序推断硬件没有乘法。

## 第 9～10 行：把索引换成条件

```asm
SREG V3, 3
CMP.ULT V2, V2, V3
```

参数槽 3 是 n。比较之后，V2 被复用为条件向量，真为 0xffffffff，假为零。

索引值此后不再直接使用，因此编译器不必再留一个寄存器保存它。对 n=37、bid=1，V2 的前 5 个元素为真，其余为假。

注意，这两行还没有修改 active_mask，只是准备好了后续 SETMASK 所需的数据。

## 第 11～12 行：元素偏移变成字节偏移

```asm
ADD V1, V1, V1
ADD V1, V1, V1
```

原来的 base 以元素计数。一个 unsigned 占 4 字节，所以两次翻倍后，V1=4*base。

这两行与前面五次翻倍有不同目的：前者计算 block 起点，后者换算地址单位。A、B、C 都可以共用这个字节偏移。

## 第 13～18 行：先读取 b

```asm
SREG V3, 1
ADD V3, V3, V1
MOVI V4, 0
SETMASK V2
LOADG V4, V3
MASKALL
```

先从参数槽 1 取 B，形成 B+4*base。MOVI 把 V4 全部清零，再设置有效 lane，LOADG 将 b 的有效元素读入 V4，最后恢复全活跃。

这六行对应 LLVM 中 b 的地址计算和 masked load。清零使无效元素的结果为零；MASKALL 恢复后续普通计算的执行范围，V2 中的条件仍然保留。

源码中 a 写在 b 前面，而实际程序先读 b。这份内核中两次输入读取可重排，最终数据依赖仍保持一致。

## 第 19～24 行：再读取 a

```asm
SREG V3, 0
ADD V3, V3, V1
MOVI V5, 0
SETMASK V2
LOADG V5, V3
MASKALL
```

流程与前一组相同，只是起点换成 A，结果放入 V5。V3 中旧的 B 地址已经用完，于是被 A 地址覆盖。

到这里，V1 保存字节偏移，V2 保存条件，V4 保存 b，V5 保存 a。看寄存器用途时要带着程序位置，不能把 V3 永远叫作某个 CUDA 变量。

## 第 25 行：真正的数组加法

```asm
ADD V3, V5, V4
```

现在各 lane 终于执行 a[i]+b[i]。V3 中旧地址也已经用完，可以装结果。

无效 lane 的加载结果是零，此时它们也参与普通加法，但后面的存储仍会使用原条件。因此，不产生无效位置的数组写入。

## 第 26～31 行：计算 c 地址并写回

```asm
SREG V4, 2
ADD V1, V4, V1
SETMASK V2
STOREG V1, V3
MASKALL
HALT
```

SREG 读取 C，此时 V4 中的 b 数据已不再需要。加上字节偏移后，V1 变为 C+4*base。

SETMASK 再次安装有效条件，STOREG 将 V3 的有效元素写回，最后恢复掩码并结束当前 block。

```mermaid
flowchart TB
    INDEX["1～8：block 与 lane 索引"] --> PRED["9～10：生成条件"]
    PRED --> OFFSET["11～12：字节偏移"]
    OFFSET --> B["13～18：加载 b"]
    B --> A["19～24：加载 a"]
    A --> ADD["25：向量加法"]
    ADD --> STORE["26～31：写回并结束"]
```

## 用 lane 4 核对一次地址

轻量路线中 A/B/C 的字节地址是 0/512/1024。对 bid=1、lane=4，base=32，i=36，字节偏移为 128。

读取 b 的统一起点为 512+128=640，再加 lane 偏移 16，得到字节地址 656，即 RAM 字地址 164。写入 c 的最终字节地址为 1024+144=1168，即 RAM 字地址 292。

这些地址分别对应 b[36] 与 c[36]。lane 5 的 i=37，条件为假，不发生数组访存。

## 31 条指令分别花在了哪里

| 工作 | 指令数 |
|---|---:|
| 形成索引 | 8 |
| 生成条件 | 2 |
| 字节缩放 | 2 |
| b 地址和加载 | 6 |
| a 地址和加载 | 6 |
| 数据加法 | 1 |
| c 地址、存储和结束 | 6 |
| 合计 | 31 |

这是一份特定后端配置的实际生成物，不是 Vector Add 永远必须使用的指令数量。优化可以改变它，但必须保持结果、边界和内存语义。

下一篇进入 LLVM 后端的接入过程：LLVM 原本不认识 Warp32，它怎样学会选择这里的 SREG、ADD 和 LOADG？

生成物与对照：[原始汇编](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/examples/vector_add/snapshots/vector_add.s)、[逐行对应表](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/03-line-by-line.md)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 5 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/05-llvm-ir.md) · [下一篇：第 7 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/07-llvm-target.md)
