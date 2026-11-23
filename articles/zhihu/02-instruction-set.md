# 从 CUDA 到 RTL（2）：这颗 GPU 听得懂什么？从 ADD 到 LOADG 的指令集

上一篇认识了硬件：一个共享 PC、32 条 lane、每条 lane 的寄存器，以及保存数组的 RAM。

现在把一份程序交给它，电路究竟怎样知道该做加法，还是该读取内存？答案在指令集里。编译器、汇编器和 RTL 必须对同一个指令字达成一致。

这一篇先掌握 Vector Add 用到的指令。完整指令表可以查仓库，正文沿着“取参数、算索引、读数据、相加、写回”的顺序理解。

## 从一条能看懂的指令开始

```asm
ADD V3, V5, V4
```

第一个寄存器是目标，后两个是输入。对每条有效 lane，它表示 V3=V5+V4，保存 32 位结果。

V3 代表一组 32 个元素。如果只有前 5 条 lane 活跃，就只有这 5 个元素更新，其余位置保留旧值。指令的意义因此包含两部分：计算做什么，以及哪些 lane 当前有效。

我们会把操作数写成 Vd、Va、Vb，分别表示目标和两个输入。它们是解释用的符号，真实程序使用 V0～V7。编译器 ABI 保留 V0 作为零来源，普通结果分配到 V1～V7。

## 内核首先需要知道自己是谁

CUDA 内核有 a、b、c、n 四个参数，还要知道当前的 block 编号。这些信息在启动时进入核心的上下文。

SREG 负责读取它们：

```asm
SREG V1, 8
SREG V3, 3
```

第一条把 blockIdx.x 广播到 V1 的有效元素，第二条读取参数槽 3，也就是 n。数字 8 和 3 是上下文选择编号，不是数组地址。

本内核的参数槽 0、1、2、3，依次保存 A、B、C、n。前三个是设备字节地址。选择编号 8 读取 blockIdx.x，9 读取 gridDim.x，10 读取 blockDim.x；本课程 blockDim 为 32。

线程组内的编号由另一条指令提供：

```asm
LANEID V2
```

执行后，V2 各 lane 是 0、1，一直到 31。把它与当前 block 的起始索引相加，就能得到每个线程负责的元素编号。

## 比较出结果，还要安装执行掩码

判断 i<n 使用 CMP.ULT。ULT 表示无符号小于，匹配源码的 unsigned。

```asm
CMP.ULT V2, V2, V3
SETMASK V2
```

比较时，V2 中原先放着索引，V3 中放着 n。比较后，V2 各 lane 为真写 0xffffffff，为假写 0。

但此时硬件 active_mask 还没有改变。SETMASK 才会把各 lane 的非零条件收集成 32 位位图。

```mermaid
flowchart LR
    INDEX["索引与 n"] --> CMP["CMP.ULT<br/>32 个条件值"]
    CMP --> SET["SETMASK<br/>收集非零判断"]
    SET --> MASK["active_mask<br/>一位控制一条 lane"]
    MASK --> ACCESS["允许对应 lane 的数据访问"]
```

n=37 的第二个 block 中，索引为 32～63。比较寄存器的前 5 个元素为 -1，其余为 0；SETMASK 后的位图才是 0x0000001f。这两种表示不要混在一起。

## LOADG 的地址到底指向哪里

下面这条指令从 RAM 读一组数据：

```asm
LOADG V4, V3
```

设 V3 的 lane0 保存统一字节起点 P，那么有效 lane L 读取的是字节地址 P+4*L。核心内部会换算为 RAM 字地址 P/4+L。

因此，V3 并不需要为每条 lane 存一份不同的指针。指令约定本身就包含“连续元素”这一含义。它要求 P 四字节对齐，实际有效访问还要符合 RAM 范围和 scratch 隔离等约束。

LOADG 只改写有效 lane。假如某条 lane 无效，它的目标寄存器会保留旧值。为了满足 LLVM 带掩码加载的零填充语义，编译器使用这组指令：

```asm
MOVI V4, 0
SETMASK V2
LOADG V4, V3
MASKALL
```

先把全部目标元素清零，再安装掩码，再加载有效元素，最后恢复全部 lane 活跃。被屏蔽的位置因此得到零。

这也解释了为什么不能只看 LOADG 就断言“无效加载自动返回零”：零值来自前面的 MOVI。

## 存储指令的参数顺序要看清

```asm
STOREG V1, V3
```

这里 V1 是地址，V3 是要写的数据。每条有效 lane 将自己的 V3 写到 V1 所指连续区域的对应元素。

STOREG 前仍然需要 SETMASK，保证数组边界继续生效。最后的 HALT 结束当前 block，通知测试环境本次内核执行完成。

到这里，Vector Add 的十种指令就都出现了：SREG、LANEID、ADD、CMP.ULT、MOVI、SETMASK、MASKALL、LOADG、STOREG、HALT。

## 汇编文本怎样变成一个数字

RTL 最终读取 32 位指令字。对基础 ADD，字段定义为：

| 位段 | 含义 | ADD V3,V5,V4 的值 |
|---|---|---:|
| 31～28 | opcode | 2 |
| 27～25 | 目标 rd | 3 |
| 24～22 | 第一个输入 rs1 | 5 |
| 21～19 | 第二个输入 rs2 | 4 |
| 18～0 | ADD 未使用位 | 0 |

将字段拼起来，就是 0x27600000。RTL 从这个数字取回相同字段，选择加法逻辑和对应寄存器。

LOADG、SREG 等使用扩展子字段，不能把 ADD 的低位解释照搬过去。MOVI 还会把低 25 位整体解释成有符号立即数。格式和语义必须一起查。

## ISA 和 ABI 分别管什么

ISA 规定 ADD 怎么编码、LOADG 怎样访问内存。ABI 进一步规定参数槽顺序、指针单位、V0 的约束和启动初始状态。

如果编译器生成了正确的 LOADG，却把字地址当成字节地址传入，程序仍然会访问错误位置。这是为什么从源码到执行，需要同时检查两类约定。

本系列使用 tiny_gpu 的这一路硬件。共享汇编器还保留其他核心的扩展入口，能够编码某个名字，并不代表当前核心实现了它。

下一篇先动手运行已有指令。你可以带着一个问题：一次 PASS 到底检查了什么，结果又能到哪个文件里亲自核对？

源码与说明：[指令集](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/00-instruction-set.md)、[汇编器](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/engine/tools/warp32_asm.py)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 1 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/01-hardware.md) · [下一篇：第 3 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/03-first-run.md)
