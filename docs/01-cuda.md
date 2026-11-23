# 01 · CUDA 内核和 CPU 主机程序

预备知识：[RTL 架构](00-hardware-architecture.md) 与 [指令集](00-instruction-set.md)。先知道程序要交给什么机器执行，再看 CUDA 的线程语义。

阅读 [vector_add.cu](../examples/vector_add/vector_add.cu)。同一个文件含两种程序：`__global__ vector_add` 在 GPU 上执行，main 和 check 在 CPU 上执行。

## 内核逐行阅读

```cpp
__global__ void vector_add(const unsigned *a,const unsigned *b,unsigned *c,unsigned n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) c[i]=a[i]+b[i];
}
```

1. `__global__` 标记一个可从主机启动的 GPU 内核。a/b 是输入数组，c 是输出数组，n 是逻辑长度。指针是设备地址，不能用 CPU 数组地址替代。
2. `blockIdx.x` 是当前 block 编号；`blockDim.x` 是每组线程数量，本例固定 32；`threadIdx.x` 是组内编号 0～31。三者确定当前线程负责哪个数组元素。
3. `if(i<n)` 防止最后一组线程越界。对于有效线程，读取两个输入、相加、写一个输出。
4. 函数结束，对应生成程序中的 HALT。

CUDA 源码描述每个线程的行为。我们的转换器将这段行为表达为一组 32 个元素的向量运算，RTL 让 32 条 lane 共享指令。

## 为什么 n=37 要启动两组

```cpp
vector_add<<<(n+31)/32,32>>>(da,db,dc,n);
```

`<<<grid,block>>>` 指定 block 数和每 block 线程数。`(37+31)/32` 整数除法得到 2。

| blockIdx.x | threadIdx.x | i | 是否有效 |
|---|---|---|---|
| 0 | 0～31 | 0～31 | 全部 |
| 1 | 0～4 | 32～36 | 有效 |
| 1 | 5～31 | 37～63 | 无效，不读写数组 |

## 主机代码按源码行对应

| 原文件行号 | 行为 | 执行位置 |
|---|---|---|
| 1～3 | 引入项目 CUDA API、stdio、stdlib 声明 | 编译阶段 |
| 5～8 | 定义 vector_add 内核 | 编译后交给 GPU |
| 10～12 | check 检查 runtime 返回码，失败时退出 | CPU |
| 13～15 | main 读取 n，限制为 1～96 | CPU |
| 16～17 | malloc 分配 CPU 数组，检查成功 | CPU |
| 18～19 | 声明设备指针，cudaMalloc 分配设备空间 | CPU 调用项目 runtime |
| 20～24 | 准备普通输入和溢出输入两轮数据 | CPU |
| 25～26 | 将 a、b 复制到设备内存镜像 | CPU 调用项目 runtime |
| 27 | 启动同一个 vector_add 镜像 | CPU → runtime → RTL |
| 28 | 检查启动错误并同步 | CPU 调用项目 runtime |
| 29 | 从设备镜像取回 RTL 写出的 c | CPU 调用项目 runtime |
| 30～32 | 独立逐元素核对实际 c 与 a+b | CPU |
| 33～36 | 结束两轮测试、释放内存、打印 HOST PASS | CPU |

正常输入为 `a[i]=17*i+3`、`b[i]=31*i+7`，因此 `c[i]=48*i+10`。溢出输入为 `a[i]=0xffffffff-i`、`b[i]=i+2`，无符号 32 位回绕后的结果全部为 1。CPU 只准备输入和验证结果，内核加法由 RTL 执行。

默认这条路线使用项目提供的 CUDA API 子集与 runtime。它没有连接系统 NVIDIA 驱动，也不承诺支持任意 CUDA 程序。完整过程见 [runtime 讲解](05-runtime.md)。

下一步：[LLVM IR](02-llvm-ir.md)。
