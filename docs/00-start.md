# 00 · 先跑通一个例子

目标：第一次得到 PASS，找到每一层的文件，并知道自己运行的是哪条路线。

按课程顺序，先读 [RTL 硬件架构](00-hardware-architecture.md) 和 [指令集](00-instruction-set.md)，再进入本页。它们解释本次将启动怎样的核心，以及汇编里各条指令的含义。

## 准备

- 能运行 `python --version`。轻量路线使用 Python 3.10+ 标准库；课程实测 Windows Python 3.13。
- 能运行 Icarus Verilog 的 `iverilog` 和 `vvp`。Windows 默认目录是 `C:\iverilog\bin`，也可以放在 PATH。
- 克隆本仓库后，在仓库根目录执行命令。此时应该能看到 README.md、scripts、examples 和 engine。

安装 Icarus 可参考 [Icarus Verilog 官方说明](https://steveicarus.github.io/iverilog/)。首次阅读无需安装 LLVM、CUDA SDK 或拥有 NVIDIA 显卡。

## 第一次运行

```powershell
python scripts/lesson.py check
python scripts/lesson.py rtl --n 37
```

check 只做静态检查：固定快照的 SHA256、汇编与 HEX 的一致性、三份 MIR 摘录的输入绑定及哈希、导入文件哈希和教程链接。它不代表硬件已执行。

rtl 会准备两组输入、重新汇编保存的程序、调用 Icarus 编译 SystemVerilog、运行电路、读回 RAM 并检查。两组的 N 都是 37，预期总计各有 74 次 lane 字读取、37 次 lane 字写入。

## 找到证据

```text
build/rtl/n37/
  lesson-report.json              课程入口的总状态
  normal/
    input/manifest.json          本次内存布局与启动参数
    input/a.hex / b.hex / c.hex   输入与独立计算的期望值
    runner.log                   runner 的完整标准输出
    rtl/program.hex              真正装入 ROM 的镜像
    rtl/initial.hex              初始 RAM 镜像
    rtl/actual.hex               仿真后读回的完整 RAM
    rtl/simulation.log           原始 RTL 执行日志
    rtl/kernel.vcd               波形
    rtl/report.json              RTL 验证状态
  overflow/                      第二组同样的证据
```

输出区按 32 字对齐。N=37 时分配 64 个输出位置，前 37 个是有效结果，后 27 个必须保留哨兵值。因此底层 report 的 outputs 可能为 64，课程摘要的 valid_outputs 才是逻辑元素数 37。scratch 区域可由内核使用，runner 不把它作为不变 guard；本例没有 spill。

默认输出目录重跑会覆盖该目录下生成的文件。需要保留一次实验时指定：

```powershell
python scripts/lesson.py rtl --n 37 --output build/my-experiment
```

## 常见错误

| 现象 | 下一步 |
|---|---|
| 找不到 Python | 先在终端确认 Python 已安装并可调用 |
| Missing simulator tool | 用 `--iverilog-bin` 指定同时包含 iverilog 和 vvp 的目录 |
| 找不到 scripts/lesson.py | 切换到仓库根目录 |
| Snapshot changed | 保存快照作为基线，修改副本并用 `--assembly` 做实验 |
| 仿真不通过 | 打开当前 FAIL 报告和 simulation.log，检查最早的错误 |

下一步：[CUDA 线程与主机程序](01-cuda.md)。
