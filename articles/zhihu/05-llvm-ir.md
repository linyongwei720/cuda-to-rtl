# 从 CUDA 到 RTL（5）：CUDA 变成 LLVM IR，索引、指针和 if 去了哪里？

读懂 CUDA 内核后，下一份值得打开的文件是 vector_add.ll。

第一次看 LLVM IR，容易被长函数名和尖括号挡住。其实本例仍在做同几件事：计算索引，判断边界，读取两个数组，相加，再写回。先沿这些动作读，语法就有了用途。

## 先确认这份 IR 从哪里来

项目默认使用 Clang 解析 CUDA，输出带类型的 AST，再由 cuda_frontend.py 转换为 Warp32 的向量 IR，之后才交给 LLVM 后端。

```mermaid
flowchart LR
    CUDA["CUDA 源码"] --> AST["Clang 带类型 AST"]
    AST --> FRONT["项目 CUDA 转换器"]
    FRONT --> IR["Warp32 LLVM IR"]
    IR --> BACK["LLVM 目标后端"]
```

这个中间转换层负责把受支持的线程行为表达成 32 lane 的向量操作。知道它的存在，才能区分“Clang 读懂语法”和“项目把语义转换到目标模型”这两步。

仓库保留了实际生成的 IR，后面的编号以这份文件为准。

## 先读函数参数

```llvm
define void @vector_add(ptr addrspace(1) %arg0,
                        ptr addrspace(1) %arg1,
                        ptr addrspace(1) %arg2,
                        i32 %arg3) #0 {
```

arg0、arg1、arg2、arg3 依次对应 a、b、c、n。void 表示结果通过内存写入返回，不是函数返回一个整数。

ptr addrspace(1) 表示设备全局内存指针。本项目 ABI 用 32 位字节地址表达它。i32 是 32 位整数，具体按有符号还是无符号解释，由比较等操作决定。

文件末尾的 warp32-kernel=v2 属性告诉后端：这是一个遵守项目启动约定的内核。开头的 declare 则声明内建操作的签名，不是执行步骤。

## 一个线程的 i，变成了一组索引

实际 IR 中，前几步是：

```llvm
%w0 = call i32 @llvm.warp32.blockid()
%w1 = call i32 @llvm.warp32.blockdim()
%w2 = mul i32 %w0, %w1
%w3 = call <32 x i32> @llvm.warp32.laneid.v32i32()
%w4 = call <32 x i32> @llvm.warp32.splat.v32i32(i32 %w2)
%w5 = add <32 x i32> %w4, %w3
```

w0、w1 分别是 block 编号和 block 大小；w2 是当前 block 的起始元素编号，记作 base。

尖括号中的 <32 x i32> 表示 32 个整数。w3 因而是 0～31 的向量。splat 将一个标量复制成 32 个相同元素，w4 就是 32 份 base。

w5 将两组值逐元素相加。对 block 1，它得到 32、33，一直到 63。CUDA 中每个线程的 i，在这里成为了整组 lane 的索引向量。

这些 %w 名称是中间值，不是硬件寄存器编号。后端还会重新分配实际寄存器。

## if 变成了条件数据

```llvm
%w6 = call <32 x i32> @llvm.warp32.splat.v32i32(i32 %arg3)
%w7 = icmp ult <32 x i32> %w5, %w6
%w8 = sext <32 x i1> %w7 to <32 x i32>
```

w6 是 32 份 n，w7 按无符号小于关系比较每个索引。它的结果是 32 个一位布尔值。

sext 将一位值做符号扩展：真变成全 1，即 0xffffffff；假变成零。这样就得到后续 masked load/store 使用的条件向量。

接着 w9 把它与外层执行条件做 AND。本例外层条件全真，所以结果仍等于 w8，后续优化可以消除这次多余的 AND。

这里没有出现为每条 lane 单独跳转的程序。边界 if 通过条件数据保护访存，保留了源码对有效元素的要求。

## GEP 只计算地址，不会读出数组元素

以 a 的当前 block 起点为例：

```llvm
%w11 = getelementptr i32, ptr addrspace(1) %arg0, i32 %w2
```

w2 的单位是元素，元素类型 i32 占 4 字节，所以结果是 A+4*base。getelementptr，简称 GEP，负责这种按类型缩放的地址计算。

为什么这里没有继续加上 threadIdx？因为接下来的加载 intrinsic 已约定访问连续 32 位元素。它只接收统一起点，各条 lane 的偏移由目标加载语义补上。

最终 lane L 的地址仍然是 A+4*base+4*L，也就是 A+4*i。

## 真正读取发生在 load intrinsic

```llvm
%w12 = call <32 x i32> @llvm.warp32.load.global.masked.v32i32.p1(
    ptr addrspace(1) %w11, <32 x i32> %w9)
```

上面为阅读做了换行；完整文件保留真实语法。这个操作返回一组数据：条件为真的 lane 读取 a，条件为假的 lane 得到零。

b 的 GEP 和加载分别产生 w13、w14。随后：

```llvm
%w15 = add <32 x i32> %w12, %w14
```

这就是两组数组数据的逐元素加法。最终的 store intrinsic 接受结果、c 的当前 block 起点和相同掩码，只写入有效元素。

## 长函数名为什么叫 intrinsic

llvm.warp32.load.global.masked 不是普通外部函数。它在 LLVM 中注册了返回类型、参数和读内存效果，后端也知道怎样选择和展开它。

这类编译器内建操作称为 intrinsic。它把“按本目标约定进行一组带条件的访存”明确写进 IR，而不是让编译器猜测一个未知函数会做什么。

内存效果很重要。加载和存储不能当作无副作用计算随意删除；最终存储还依赖加法结果。源码的正确性不仅是算出同一个数，也包括访问正确的内存位置和范围。

## 现在可以把整份 IR 读成一段话

读取 block 信息，产生 32 个索引；比较索引和 n，得到条件；计算三个数组的当前起点；按条件加载 a、b，相加，再按条件存储 c，最后结束。

下一篇看这些操作如何变成实际的 31 条汇编。你会看到，有的 IR 操作消失，有的却展开成四条指令，读取 a、b 的顺序也发生了变化。

实际生成物：[vector_add.ll](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/examples/vector_add/snapshots/vector_add.ll)、[CUDA 转换器](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/engine/tools/cuda_frontend.py)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 4 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/04-cuda-threads.md) · [下一篇：第 6 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/06-assembly.md)
