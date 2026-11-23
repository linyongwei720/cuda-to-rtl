# 07 · 先预测，再运行，再解释

建议把实验放在 build/ 下，保留 snapshots/ 作为固定对照。每次记录输入、预测、命令、输出和解释。

## 练习一：改变长度

```powershell
python scripts/lesson.py rtl --n 1
python scripts/lesson.py rtl --n 32
python scripts/lesson.py rtl --n 65
```

运行前填表：

| n | block 数 | 最后一个 block 有效 lane 数 | 预期读取字数 | 预期写入字数 |
|---:|---:|---:|---:|---:|
| 1 | ? | ? | ? | ? |
| 32 | ? | ? | ? | ? |
| 65 | ? | ? | ? | ? |

核对：block 数是向上取整 n/32；最后一组分别有 1/32/1 条有效 lane；读取字数是 2n，写入是 n。注意 n=32 最后一组全部有效，不是零条。

这一步只是改变运行参数，GPU 指令镜像不变。想观察完整主机路径，可在工具链就绪后使用 `cuda --n 65`。

## 练习二：定位一个元素

运行 n=37 的轻量路线，找到 normal/rtl/actual.hex。每行对应一个 RAM 字，从第 1 行开始计数；word 256 对应文件第 257 行。

定位 c[36]：它位于 word 256+36=292，文件第 293 行。预期十进制 1738、十六进制 000006ca。c[37] 对应下一行，必须仍为 deadbeef。

再看 simulation.log，找到 block 1 的 lane 4 访存；应存在读取 a、读取 b、写入 c，lane 5 不应有数组事务。区分 lane trace 记录的是字地址，启动参数和 GEP 使用的是字节地址。

## 练习三：故意把加法改成减法，看到验证失败

先复制原汇编：

```powershell
New-Item -ItemType Directory -Force build/experiments
Copy-Item examples/vector_add/snapshots/vector_add.s build/experiments/vector_sub.s
```

在副本中把 `ADD V3, V5, V4` 改成 `SUB V3, V5, V4`，其他内容不改。然后：

```powershell
python scripts/lesson.py rtl --n 37 --assembly build/experiments/vector_sub.s --output build/sub-check
```

本练习仍使用 vector add 的正确答案，因此必须非零退出并留下 FAIL 报告。它证明错误结果会被发现。要正式教学 vector sub，需要同时定义独立的减法参考值和相应新例子，不要直接修改答案来掩盖错误。

`python scripts/verify.py` 已包含这个故意错误的检查。

## 练习四：预测寄存器的变化

以 bid=1、n=37 为例，沿 annotated.s 记录：第 6 行后 V1=32；第 8 行后 V2 为 32～63；第 10 行后 V2 为前 5 个 -1、后 27 个 0；第 12 行后 V1=128；第 25 行后 V3 是结果。

解释为什么 V3 先装 n、再装 B 地址、再装 A 地址、最后装 a+b。答案与旧值是否还会被使用有关，而非寄存器名字与变量固定绑定。

## 练习五：重新生成 CUDA 产物

在完整工具链就绪后运行：

```powershell
python scripts/lesson.py cuda --n 65 --output build/cuda-n65
```

查看新 kernel.ll 和 backend/program.s。改变 n 是运行时参数变化，通常不需要改变内核代码；比较两次 program.hex 是否相同，再通过主机日志确认实际执行了三个 block。

如果要修改 CUDA 运算，连同源码中 main 的 CPU 参考检查一起设计。例如 a-b 需要修改内核表达式和主机检查，两者必须独立保留计算逻辑。轻量 rtl 路线仍使用固定加法快照。

## 完成标准

能够从 CUDA 中的 i、条件、数组读取、加法和写回，分别找到 IR 值、汇编指令和 RTL 行为；能说明 CPU 和 GPU 各自负责什么；能用日志或 RAM 证据解释边界元素正确且越界 lane 没有访问内存。
