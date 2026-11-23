# 从 CUDA 到 RTL（11）：从运行示例到修改示例，怎样验证一个小 GPU 项目

这个系列已经沿 Vector Add 走过硬件、指令集、CUDA、IR、LLVM 后端和 runtime。最后一篇把问题交回到实验上：你改了程序，怎样知道它真的按新的要求运行？

能看到一次 PASS 是起点。接下来要知道它检查了哪些行为，也要知道什么错误应当产生 FAIL。

## 第一组实验：只改变长度

先不要修改源码，使用保存的同一份汇编：

```powershell
python scripts/lesson.py rtl --n 1
python scripts/lesson.py rtl --n 32
python scripts/lesson.py rtl --n 65
```

运行前预测 block 数、最后一组有效 lane 数、读取和写入数量。

| n | block 数 | 最后一个 block 的有效 lane | 预期 lane 字读取 | 预期 lane 字写入 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 1 | 2 | 1 |
| 32 | 1 | 32 | 64 | 32 |
| 65 | 3 | 1 | 130 | 65 |

n 正好为 32 时，最后一组有 32 条有效 lane，而不是零条。把预测与日志对应起来，比只看控制台最后一个 PASS 更有帮助。

这组实验验证运行参数和边界变化。它没有重新编译 CUDA，指令镜像保持不变。

## 第二组实验：主动制造一个错误

把加法改成减法，但继续使用加法的期望值，正确的验证流程应当失败。

先复制汇编，不修改固定快照：

```powershell
New-Item -ItemType Directory -Force build/experiments
Copy-Item examples/vector_add/snapshots/vector_add.s build/experiments/vector_sub.s
```

在副本中将唯一的数据加法：

```asm
ADD V3, V5, V4
```

改为：

```asm
SUB V3, V5, V4
```

然后运行：

```powershell
python scripts/lesson.py rtl --n 37 --assembly build/experiments/vector_sub.s --output build/sub-check
```

预期行为是非零退出、总报告保持 FAIL，simulation.log 出现输出不一致。本项目的自动验证已经执行过这个负面用例，确认错误确实被发现。

如果它仍然通过，就需要检查：运行器是不是用了旧程序，答案是不是错误地随程序一起改动，或者结果比较有没有真的执行。

## 为什么期望值必须独立

如果把实际输出直接复制成 expected.hex，当然容易得到 PASS，但这个 PASS 没有验证计算需求。

本例普通输入的数学参考是 c[i]=48*i+10，溢出输入的有效结果全部为 1。CPU 的参考计算与 RTL 的实现分开，输入区和 guard 也参与检查。

独立性不只关乎算法。还要检查实际加载的 ROM 是否为本次产物，参数是否正确，数据是否从实际 RAM 读回，访问数量是否匹配逻辑元素数。

```mermaid
flowchart TB
    CHANGE["提出修改与预期行为"] --> INPUT["固定输入与独立参考"]
    INPUT --> BUILD["生成并确认本次指令"]
    BUILD --> RUN["执行真实 RTL"]
    RUN --> READ["读回 RAM、日志、状态和计数"]
    READ --> CHECK["数值、边界、访存、错误状态核对"]
    CHECK --> PASS["符合要求：保留证据"]
    CHECK --> FAIL["不符合要求：保留失败现场并定位"]
```

## 第三组实验：从 CUDA 重新编译

工具链就绪后，运行完整入口：

```powershell
python scripts/lesson.py cuda --n 65 --output build/cuda-n65
```

这次观察生成的 kernel.ll、backend/program.s、program.hex 和 runtime 启动报告。N65 已有真实完整链路验证记录：三个 block，每组输入合计 105 周期，读取 130 个字、写入 65 个字。

需要准备专用 SDK 时，按仓库说明使用 PowerShell 7 运行：

```powershell
.\scripts\setup-toolchain.ps1 -Jobs 4
```

该步骤需要 Windows/WSL 的构建环境、下载和磁盘空间。课程提供固定版本源码、补丁和校验流程；当前运行证据重用了已有固定 LLVM/Clang 20.1.8 SDK，不能据此声称这次又从零重建了一遍工具链。

## 再进一步：把 CUDA 本身改成减法

先复制源码到实验文件：

```powershell
Copy-Item examples/vector_add/vector_add.cu build/experiments/vector_sub.cu
```

将内核、main 的独立参考比较和错误打印中的 a[i]+b[i] 三处表达式都改为 a[i]-b[i]，让运算、检查和诊断保持一致。保留 unsigned，使两侧采用相同的 32 位回绕语义。

顶层 lesson.py 的 cuda 入口固定读取教学源码。要编译自己的副本，可使用底层驱动，示例路径中的 SDK 需要替换为自己实际的 Linux 根目录：

```powershell
python engine/tools/compile_cuda.py --source build/experiments/vector_sub.cu --output-dir build/cuda-sub --run --host-arg 37 --toolchain-root /home/your-user/your-sdk/llvm-20.1.8
```

这是后续可以自己完成的改造练习，不属于本系列已有 vector add 验收记录。它需要新的编译和结果检查，不能用前面的旧加法镜像重放代替。

先前的故意错误实验，只改运算、不改期望，目的是证明检测机制有效；正式实现减法时，需求和独立参考都要明确变为减法。这两个实验的目标不同。

## 一次执行留下哪些证据

至少保留源码、配置、IR、汇编、HEX、本次状态报告、初始与实际 RAM、原始日志；需要研究时序时再看波形。

输出目录默认可以被重跑覆盖。对重要实验指定独立目录，并记录比较条件。旧目录中的成功产物不保证当前步骤成功，应以本次报告和退出状态为准。

完整边界与错误检查可以通过以下命令执行：

```powershell
python scripts/verify.py
```

它包含 n=1/32/37/65/96 的普通与溢出输入，以及必须失败的错误程序。该套件验证的是课程固定路线，不能代表未包含的 FP32、其他核心或任意 CUDA 程序也已通过。

## 带着新的问题继续读项目

现在再看 c[i]=a[i]+b[i]，应该能指出索引、条件、地址和结果各自经过了哪些表示；也能区分编译器选择的指令、runtime 提供的数据，以及 RTL 的实际执行。

如果要继续优化，可以先问：是否仍使用相同输入和程序语义？节省的是指令数、等待周期还是数据事务？正确性、边界和性能证据是否分别成立？

如果要增加新指令，则要同时考虑 IR 表达、后端规则、编码、ABI 与 RTL 行为。每增加一层能力，都需要相应的可复现检查。

系列正文到这里结束，源码和实验入口仍在仓库中。下一次遇到更复杂的 kernel，可以继续沿同样的路径追踪，把每一层的猜测变成能在生成物和运行记录中核对的问题。

项目与实验：[cuda-to-rtl](https://gitee.com/linyongwei/cuda-to-rtl)、[练习说明](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/docs/07-exercises.md)、[自动验证脚本](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/scripts/verify.py)。

---

系列导航（仓库正文）：[系列目录](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/README.md) · [上一篇：第 10 篇](https://gitee.com/linyongwei/cuda-to-rtl/blob/main/articles/zhihu/10-cycles-waveforms.md)
