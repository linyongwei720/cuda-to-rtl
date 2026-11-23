# 02 · 第一次读 LLVM IR

输入是 CUDA，默认设备编译入口先让 Clang 输出带类型的 AST，再由 engine/tools/cuda_frontend.py 生成 [vector_add.ll](../examples/vector_add/snapshots/vector_add.ll)。该文件继续交给真正的 LLVM Warp32 目标后端。

## 先认识六种写法

| 写法 | 读法 |
|---|---|
| `i32` | 一个 32 位整数；具体操作决定有符号/无符号解释 |
| `<32 x i32>` | 一组 32 个整数，对应 32 条 lane |
| `%w5` | 中间值名称，赋值后这个名称的值不再改变 |
| `call @llvm.warp32...` | 编译器认识的 Warp32 内建操作，不是普通外部函数调用 |
| `ptr addrspace(1)` | 设备全局内存中的指针，本 ABI 使用 32 位字节地址 |
| `getelementptr i32` | 按 4 字节的 i32 元素计算地址，自己不读 RAM |

IR 的 `%w5` 和硬件寄存器 V5 没有固定对应关系。LLVM 后端会重新安排指令顺序、分配和复用寄存器。

## 文件开头的 declare

前六行声明 laneid、带掩码的全局 load/store、splat、blockdim 和 blockid 的签名。声明使 LLVM 知道操作接受什么参数、返回什么类型；声明本身没有执行动作。

`load.global.masked` 表示只加载掩码非零的 lane，无效结果为零；store 则只写有效 lane。编译器必须保留它们的内存副作用，不能因为它们写成 call 就当成无效代码删除。

## 函数签名

```llvm
define void @vector_add(ptr addrspace(1) %arg0,
                        ptr addrspace(1) %arg1,
                        ptr addrspace(1) %arg2, i32 %arg3) #0 {
```

四个参数依次是 a、b、c、n。`void` 表示不返回一个函数值，结果通过 c 指向的内存返回。末尾属性 `"warp32-kernel"="v2"` 标记项目的启动约定。

## 整个函数的中间值

设 `base=blockIdx.x*32`。

| IR 值 | 含义 |
|---|---|
| `%w0` | blockIdx.x |
| `%w1` | blockDim.x，本例 32 |
| `%w2` | base，当前 block 的起始元素编号 |
| `%w3` | lane 编号向量 `[0,1,...,31]` |
| `%w4` | 将 base 广播为 32 个相同元素 |
| `%w5` | 各线程索引 `[base,base+1,...,base+31]` |
| `%w6` | 将参数 n 广播为 32 个相同元素 |
| `%w7` | `icmp ult` 逐 lane 比较，结果是 32 个 i1 |
| `%w8` | `sext`：true 从一位 1 扩展为 32 位全 1，false 为全 0 |
| `%w9` | 外层执行条件 AND 当前条件；本例外层全 1，所以等于 w8 |
| `%w10` | c 当前 block 的起始地址：C+4*base |
| `%w11` | a 当前 block 的起始地址：A+4*base |
| `%w12` | 有效 lane 的 a 数据，无效 lane 为零 |
| `%w13` | b 当前 block 的起始地址：B+4*base |
| `%w14` | 有效 lane 的 b 数据，无效 lane 为零 |
| `%w15` | 逐 lane 的 a+b，模 2^32 |
| 最后的 store call | 将 w15 按 w9 写入 w10 指向的连续元素 |
| `ret void` | 结束内核 |

## 为什么源码里的 if 没有变成跳转

这个 if 控制各条 lane 的数组访问。转换器使用掩码表达条件，随后在访存前用 SETMASK 启用对应 lane。一个 warp 内共享指令，部分 lane 可以不产生访存请求。

普通向量加法在恢复全活跃后执行；无效 lane 的输入已清零，而且最终 store 仍受掩码保护。条件的含义通过输入读取和输出写入边界保持。

## 为什么地址只计算 base，没有加 lane

`LOADG` / `STOREG` 定义为从一个统一字节地址开始访问连续 32 位元素。lane L 自动访问 `base_pointer+4*L`。因此 IR 的指针只需包含 `A+4*base`，lane 偏移由指令语义补上。

下一步：[逐行对照](03-line-by-line.md)。想追踪这些 IR 操作进入 LLVM 后端后的变化，见 [第 8 章](08-llvm-backend.md)。
