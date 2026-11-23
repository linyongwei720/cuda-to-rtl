# 从 CUDA 到 RTL（3）：不装 LLVM，先让 Vector Add 在 RTL 里跑起来

前两篇介绍了机器和指令。这次先让它实际执行一遍，再观察结果存在哪里。

第一次运行不必同时准备完整编译器。仓库保存了实际生成的汇编，我们可以重新编码、装入 ROM，再运行 GPU RTL。这条路线适合先建立一个可以核对的起点。

## 需要准备哪些工具

轻量路线使用 Python 标准库，以及 Icarus Verilog 提供的 iverilog 和 vvp。课程实测 Windows Python 3.13；入口要求 Python 3.10 及以上。

iverilog 将 SystemVerilog 核心和测试环境编译成仿真程序，vvp 执行它。此时还没有运行 LLVM，也不要求 NVIDIA 显卡或 CUDA SDK。

在仓库根目录执行：

```powershell
git clone https://gitee.com/linyongwei/cuda-to-rtl.git
cd cuda-to-rtl
python scripts/lesson.py check
python scripts/lesson.py rtl --n 37
```

Windows 默认在 C:\iverilog\bin 寻找模拟器，再检查 PATH。安装在其他位置时，用 --iverilog-bin 指向同时含有两个工具的目录。Linux 轻量入口从 PATH 查找它们。

## 两个命令做的是不同检查

check 验证保存文件的哈希、汇编和 HEX 是否一致、MIR 摘录是否对应输入，以及教程链接是否存在。它能发现静态材料被改动，但不能证明电路已经运行。

rtl 则会真正编译和执行 RTL，并读回数据 RAM。

```mermaid
flowchart TB
    SOURCE["保存的汇编"] --> ASM["重新汇编为 program.hex"]
    DATA["准备输入、期望值和启动参数"] --> TB["测试环境"]
    ASM --> TB
    TB --> SIM["Icarus 执行 GPU RTL"]
    SIM --> RAM["下载实际 RAM"]
    RAM --> CHECK["检查结果、输入、guard 与访存数量"]
    CHECK --> REPORT["PASS / FAIL 与证据文件"]
```

因此，这次运行证明的是保存的程序能够在 RTL 中正确执行。修改 CUDA 之后，需要完整 cuda 路线重新编译，不能继续用旧汇编重放代替。

## 成功输出该怎么看

正常情况下会得到两组摘要：

```text
PASS rtl normal: N=37, blocks=2, valid_outputs=37, lane_reads=74, lane_writes=37
PASS rtl overflow: N=37, blocks=2, valid_outputs=37, lane_reads=74, lane_writes=37
```

normal 与 overflow 使用同一个程序，但输入不同。normal 检查普通数值；overflow 检查无符号 32 位回绕。每组 37 个元素读取两个输入、写一个输出，所以真实 lane 字读取数是 74，写入数是 37。

这里的 PASS 既包括结果检查，也包括运行状态和访问数量。它比“仿真进程退出了”提供更多证据。

## 先找到三个文件

默认输出目录是 build/rtl/n37/。先看 lesson-report.json，确认本次两组都通过；然后进入 normal/rtl/。

最值得先打开的是这三个文件：program.hex 是实际装入 ROM 的程序，actual.hex 是实际从 RAM 读回的数据，simulation.log 是原始执行日志。

输入和期望值在 normal/input/ 中。manifest.json 说明数据摆放位置和启动参数，a.hex/b.hex 是输入，c.hex 是独立计算的期望值。

如果想保存一次运行，不被下次覆盖，可以指定输出目录：

```powershell
python scripts/lesson.py rtl --n 37 --output build/my-first-run
```

## 亲手核对 c[36]

轻量入口将 a、b、c 的起始字地址分别设为 0、128、256。普通输入为 a[i]=17*i+3，b[i]=31*i+7。

当 i=36 时，a[36]=615，b[36]=1123，c[36]=1738，十六进制为 000006ca。

c[36] 位于 RAM 字地址 256+36=292。actual.hex 每行一个字，从第一行开始计数，所以它是文件第 293 行。

可以用 Python 直接查看：

```python
from pathlib import Path

ram = Path("build/rtl/n37/normal/rtl/actual.hex").read_text().splitlines()
print(ram[292])  # 000006ca，对应 c[36]
print(ram[293])  # deadbeef，对应没有被写入的 c[37]
```

这里 Python 列表索引从 0 开始，正好等于 RAM 字地址。不要把编辑器显示的第 293 行与列表下标 293 混为一谈。

## 为什么还要检查 deadbeef

runner 在未使用的位置放入哨兵 0xdeadbeef。程序若错误地写出了数组范围，这些位置就可能变化。

N37 的输出区按 32 字对齐，实际分配了 64 个位置。前 37 个必须是正确答案，后 27 个必须保留哨兵。因此底层报告中的 outputs 可能显示 64，课程摘要中的 valid_outputs 才表示逻辑结果数 37。

输入区和其他受检查区域也要保持正确。编译器私有 scratch 则是允许改写的工作区，不作为不变 guard；本例没有发生 spill。

## 遇到 FAIL，先保留现场

找不到工具时，先解决路径。仿真结果不一致时，先看本次报告和 simulation.log 中最早的错误，不要用旧目录中残留的 HEX 或旧 PASS 替代本次状态。

有了可复现例子，后续每理解一层，都可以回到相同的 RAM 和日志中核对。下一篇再回到 CUDA：为什么 37 个元素，要写成两个各有 32 个线程的 block？

复现入口：[lesson.py](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/scripts/lesson.py)、[第一次运行说明](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/00-start.md)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 2 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/02-instruction-set.md) · [下一篇：第 4 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/04-cuda-threads.md)
