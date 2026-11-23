# 03 · CUDA、LLVM IR 与 31 条汇编逐行对照

本页对应固定文件：[CUDA](../examples/vector_add/vector_add.cu)、[IR](../examples/vector_add/snapshots/vector_add.ll)、[原始汇编](../examples/vector_add/snapshots/vector_add.s)、[中文注释汇编](../examples/vector_add/annotated.s)。汇编编号 1～31 就是原始汇编文件的行号；不是机器指令地址，PC 从 0 开始。

设 `bid=blockIdx.x`、`base=bid*32`，A/B/C 是 a/b/c 的起始字节地址。下面只把很长的 intrinsic 名字和全 -1 向量缩写；完整可编译 IR 保存在上面的文件中。

## 一、参数怎么进来

CUDA 的 a/b/c/n 对应 LLVM 的 arg0/arg1/arg2/arg3，按这个顺序进入启动参数槽 0/1/2/3。运行时提供值，SREG 在需要时读取；声明参数本身没有一条必须对应的汇编。

| SREG selector | 内容 |
|---|---|
| 0 / 1 / 2 / 3 | A / B / C / n |
| 8 | 当前 block 编号 |
| 10 | blockDim，本例 32；本次编译利用常量约束，未输出对应 SREG |

## 二、计算 i

CUDA：

```cpp
unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
```

LLVM：

```llvm
%w0 = call i32 @llvm.warp32.blockid()
%w1 = call i32 @llvm.warp32.blockdim()
%w2 = mul i32 %w0, %w1
%w3 = call <32 x i32> @llvm.warp32.laneid.v32i32()
%w4 = call <32 x i32> @llvm.warp32.splat.v32i32(i32 %w2)
%w5 = add <32 x i32> %w4, %w3
```

| 行 | 实际汇编 | 执行后发生什么 | 对应 IR |
|---:|---|---|---|
| 1 | `SREG V1, 8` | 各 lane 的 V1 都是 bid | w0 |
| 2 | `ADD V1, V1, V1` | V1=bid*2 | w2 的展开 |
| 3 | `ADD V1, V1, V1` | V1=bid*4 | 同上 |
| 4 | `ADD V1, V1, V1` | V1=bid*8 | 同上 |
| 5 | `ADD V1, V1, V1` | V1=bid*16 | 同上 |
| 6 | `ADD V1, V1, V1` | V1=bid*32=base | 同上 |
| 7 | `LANEID V2` | V2=[0,1,...,31] | w3 |
| 8 | `ADD V2, V1, V2` | V2=[base,...,base+31] | w5 |

`blockDim=32` 被本路径利用，乘法选择五次翻倍实现；本解释不意味着整个后端没有 MUL。splat 没有额外指令：本例的 V1 已经对各 lane 广播同一个值。

## 三、把 i<n 变成掩码

CUDA：

```cpp
if (i < n)
```

LLVM：

```llvm
%w6 = call <32 x i32> @llvm.warp32.splat.v32i32(i32 %arg3)
%w7 = icmp ult <32 x i32> %w5, %w6
%w8 = sext <32 x i1> %w7 to <32 x i32>
; w9 = 全 -1 向量 AND w8，等价于 w8，优化后不产生 AND 指令
```

| 行 | 实际汇编 | 执行后发生什么 | 对应 IR |
|---:|---|---|---|
| 9 | `SREG V3, 3` | 各 lane 的 V3 都是 n | w6 |
| 10 | `CMP.ULT V2, V2, V3` | V2 每条 lane 变成 true=-1 / false=0 | w7、w8、w9 的最终有效值 |

`ULT` 是无符号小于，匹配 CUDA 的 unsigned。V2 的旧索引值之后不再使用，所以它被直接复用为条件寄存器。注意 V2 中有 32 个 32 位条件值，而 active_mask 是另一份 32 位硬件状态，SETMASK 会把各 lane 条件的非零判断收集进去。

以 n=37、bid=1 为例：

```text
比较前 V2： [32,33,34,35,36,37,...,63]
比较后 V2： [-1,-1,-1,-1,-1,0,...,0]
```

## 四、把元素偏移改为字节偏移

CUDA 的 `a[i]` 地址是 `A+4*i`。由于 LOADG 自动加入 lane 的偏移，编译器只算当前 block 的连续起点 `A+4*base`。

LLVM 的三条 GEP 分别是：

```llvm
%w10 = getelementptr i32, ptr addrspace(1) %arg2, i32 %w2
%w11 = getelementptr i32, ptr addrspace(1) %arg0, i32 %w2
%w13 = getelementptr i32, ptr addrspace(1) %arg1, i32 %w2
```

对应 C/A/B 当前 block 的起始字节地址。i32 元素大小是 4 字节，GEP 会按元素大小计算偏移。

| 行 | 实际汇编 | 执行后发生什么 |
|---:|---|---|
| 11 | `ADD V1, V1, V1` | V1=2*base |
| 12 | `ADD V1, V1, V1` | V1=4*base，之后可供三个数组共用 |

前面五次翻倍负责 `bid → base`，这里两次翻倍负责 `元素 → 字节`，不要混在一起。

## 五、读取 b[i]

IR 中 w13 是 B+4*base，w14 是对它进行 masked load 得到的 32 个数据。实际汇编将 b 的读取排在 a 前面，结果语义保持不变。

| 行 | 实际汇编 | 执行后发生什么 | 对应 IR |
|---:|---|---|---|
| 13 | `SREG V3, 1` | V3=B | arg1 |
| 14 | `ADD V3, V3, V1` | V3=B+4*base | w13 |
| 15 | `MOVI V4, 0` | 所有 lane 的目标 V4 清零 | masked load 的零填充语义 |
| 16 | `SETMASK V2` | 设置有效 lane 位图 | w9 |
| 17 | `LOADG V4, V3` | lane L 读取地址 B+4*base+4*L 到 V4 | w14 |
| 18 | `MASKALL` | 恢复全部 lane 活跃 | masked load 的展开收尾 |

清零发生在设置掩码之前，保证无效 lane 得到零。LOADG 不会改写无效 lane 的寄存器元素。MASKALL 恢复的是硬件 active_mask，V2 中保存的条件仍然存在。

## 六、读取 a[i]

w11 是 A+4*base，w12 是有效 lane 加载的 a 数据。

| 行 | 实际汇编 | 执行后发生什么 | 对应 IR |
|---:|---|---|---|
| 19 | `SREG V3, 0` | V3=A，旧 B 地址已经用完 | arg0 |
| 20 | `ADD V3, V3, V1` | V3=A+4*base | w11 |
| 21 | `MOVI V5, 0` | 所有 lane 的目标 V5 清零 | masked load 的零填充语义 |
| 22 | `SETMASK V2` | 重新设置有效 lane | w9 |
| 23 | `LOADG V5, V3` | lane L 读取 A+4*base+4*L 到 V5 | w12 |
| 24 | `MASKALL` | 恢复全部 lane 活跃 | 展开收尾 |

此时 V1 是字节偏移，V2 是条件，V4 是 b，V5 是 a。一个寄存器号始终表示 32 个 lane 各自保存的一组值。

## 七、计算 a[i]+b[i]

LLVM：

```llvm
%w15 = add <32 x i32> %w12, %w14
```

| 行 | 实际汇编 | 执行后发生什么 |
|---:|---|---|
| 25 | `ADD V3, V5, V4` | 各 lane 的 V3=a+b，32 位结果按模 2^32 回绕 |

V3 中旧的 A 地址已经用完，可以放加法结果。此时全部 lane 活跃；无效位置的输入为零，最终写入仍受条件保护。

## 八、写入 c[i]

最终的 store intrinsic 接受 w15（数据）、w10（起始地址）和 w9（条件）。

| 行 | 实际汇编 | 执行后发生什么 | 对应 IR |
|---:|---|---|---|
| 26 | `SREG V4, 2` | V4=C，旧 b 已经用完 | arg2 |
| 27 | `ADD V1, V4, V1` | V1=C+4*base | w10 |
| 28 | `SETMASK V2` | 再次屏蔽越界 lane | w9 |
| 29 | `STOREG V1, V3` | 有效 lane L 向 C+4*base+4*L 写 V3[L] | store call |
| 30 | `MASKALL` | 恢复全部 lane 活跃 | 展开收尾 |
| 31 | `HALT` | 结束当前 block | ret void |

## 九、用一个线程核对地址和数值

轻量 rtl 路线把 A/B/C 分别放在 RAM 字地址 0/128/256，启动参数中的字节地址是 0/512/1024。完整 cuda runtime 路线自行分配地址，不能套用这三个固定值。

对 n=37、bid=1、lane=4：base=32，i=36。V1 在第 12 行后是 128。读取 b 时起点为 512+128=640，再加 lane 偏移 16，最终字节地址为 656，即 RAM 字地址 164，对应 b[36]。

普通输入下 a[36]=615、b[36]=1123，结果 1738 写到 C+4*36=1168，即 RAM 字地址 292。lane=5 对应 i=37，条件为假，不产生数组读写。

## 十、为什么不是每行 CUDA 对应一条汇编

一行源码可能包含索引、指针、边界和内存副作用，需要展开。多个 IR 操作也可能被合并或消除；寄存器按值的存活时间复用，独立读取可以重排。这里的逐行关系描述这份固定生成物；重新编译后应按语义和实际输出检查，不能把寄存器编号当作所有未来编译器版本的规定。

下一步：[机器指令进入 RTL](04-rtl.md)。关于 TableGen、指令选择、寄存器分配和 masked load 展开的具体实现，见 [LLVM 后端接入详解](08-llvm-backend.md)。
