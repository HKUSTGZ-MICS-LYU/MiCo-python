# MiCo VPU：指令调度、Scoreboard 与分片 Chaining

这版只针对 MiCoSoc 的 `VpuCfu`，**TileLink 数据宽度固定 64 bit**，不是 BitNet CFU。保留[原逐键基线](CACTUS_CFU.md)，新模式显式启用。推荐从 **VLEN=512、MAC=128、4 个寄存器、调度 2、Scoreboard + Chaining** 开始比较；如果优先考虑时序，再打开 `--mico-vpu-pipe`。这是实验起点，不是已达标的 FPGA 时钟配置。

## 1. 三层独立开关

| 层次 | 选项 | 含义 |
|---|---|---|
| Cactus 调用 | `CACTUS_QK_BATCH=0/1` | 默认逐键。开后按头直接读有步长的 KV；自注意力遇到环绕和 padding 时拆分。 |
| MiCo-Lib | `VPU_SCHEDULE=0` | 原始连续 `MiCo_Q8_MatMul`，两寄存器。新跨步 API 即使在此模式也复用 Q。 |
| MiCo-Lib | `VPU_SCHEDULE=1` | 连续矩阵和跨步矩阵均复用 v0 中的 Q 分片，用 v1 加载 K。 |
| MiCo-Lib | `VPU_SCHEDULE=2` | 先发下一行的 LOAD，再对上一行做 VDOT；v1/v2 交替，硬件至少 4 寄存器。 |
| RTL | `--mico-vpu-regs 4` | 默认 2，可选 2/4/8/16/32；Spike 的 Q8 功能模型仅支持 2/4。 |
| RTL | `--mico-vpu-pipe` | 可独立开启提取与 MAC 之间的流水级，SoC 仿真入口设 `VPU_PIPE=1`。 |

| `VPU_MODE` | 生成 MiCoSoc 时追加的参数 | LOAD 响应 | 在途向量上限 | VDOT 条件 |
|---|---|---|---:|---|
| `legacy` | 无 | 最后一个回包 | 1 | 所有 LOAD 完成 |
| `async` | `--mico-vpu-async-load` | 接收当拍 | 1 | 所有 LOAD 完成 |
| `score` | `--mico-vpu-scoreboard` | 接收当拍 | 2 | 两个源寄存器就绪，允许无关 LOAD 在途 |
| `chain` | `--mico-vpu-chaining` | 接收当拍 | 1 | 两个源各自当前所需的分片就绪 |
| `both` | `--mico-vpu-scoreboard --mico-vpu-chaining` | 接收当拍 | 2 | 同时支持独立重叠和分片消费 |

这里的 `legacy` 是**阻塞式硬件模式**，不是 `OPT=legacy` 旧汇编。`VPU_SCHEDULE=2` 在 4 寄存器的阻塞 RTL 上也能执行，因此可以用同一份 ELF 隔离硬件收益。早返回不代表数据已到寄存器，也不等于有重叠。

### 软件和硬件约束

- [Q8 调度](../project/MiCo-Lib/targets/vexii_soc/cfu/q8_schedule.h)只针对普通有符号字节，累加 INT32；不把 CQ2/CQ4 索引当作均匀量化数。多分片且行数至少 24 时切成 8 行小块，余下行或单分片按 Q 驻留扫描。无额外 KV 打包，奇数行不发越界预取。通用 API 不假设任何尾部填充，未满一向量或未对齐的情况有标量回退。
- 48 维的 Q 在 256/512 位 Cactus 路径中补 16 个零字节。K 只有在证明 64 B 都可读时才扩读：[自注意力](../project/needle.c)不跨 KV 槽，[跨注意力](../project/cactus/cross.h)利用紧随的 V 空间，[Whistle 编码器](../project/cactus/whistle.h)在 K 数组末端多分配 16 B。尺度、RoPE、归一化和除数仍按 48 维计算。这不是对任意 48 B 指针多读的许可。
- VPU 是独立主设备。每次批量调用先发布 CPU 写入的输入，再配置精度；保留 `fence.i`，不是简单删除缓存同步。加载中的缓冲区必须可访问、对齐、稳定。手写异步指令若不消费完整源向量，复用内存前用 CONFIG 排空；它不代替 CPU 数据发布。没有增加总线错误恢复或缓存一致性协议。
- [硬件实现](../hw/VexiiMico/src/main/scala/vexiiriscv/soc/mico/VpuCfu.scala)：只有一个 A 请求通道，按 `source = slot × beats + beat` 匹配乱序 D；同一 bank 不重叠写。VDOT 锁住读源直到完成，先前的 LOAD 可以继续。Chaining 根据两操作数的实际位宽和游标检查已收到的 beat，下一拍才读，不依赖 RAM 同拍读写行为。只有消费有效片时才移动游标；气泡保留累加值，末片清零。修复旧 `noWaitCompute` 在连续多片点积时重复累加以及 `pipe+fast` 多发片的问题。
- VLEN=MAC 的对称 Q8 点积只有一片，不可能在源未收齐时计算。此时 `both` 仍可能比 `score` 快，因为可提早接收依赖命令，在内部等待。不要将这部分称为分片重叠。

## 2. 复现与配置探索

**整合版和原实验的区别**：当前硬件子模块以 `mico_soc` 的 `affee71` 为基线，只移植 VPU 变更。复现请使用该子模块的构建，不要求访问原实验分支。整合回归使用重新编译的 Vexii 源码和缓存的 SpinalHDL 依赖；下文原实验表格未替换为新版周期。SoC 验证仍是单解码器、单执行通道，不是 Large 配置。

在 MiCo-python 根目录运行，使用空输出目录、GNU Make、RV32F newlib GCC、JDK 11、Verilator、Python 3.10。依赖准备见 [RTL 环境](../deploy/vexii/rtl/README.md)。测试使用 GCC 15.1、Verilator 5.035、Vexii `e1602d7712ac` 的已编译依赖以及 Spinal 缓存 `72624decebcf`。`vpu-classes.sh` 将本仓硬件子模块的四份 Scala 源和独立生成器编译到隔离目录并优先加载，不修改依赖工程。未验证全新 sbt 依赖构建。更换依赖应换 `VPU_BUILD` 和 `RTL_WORK`。

```bash
set -euo pipefail
export VEXII_DIR=/path/to/built/VexiiMico JAVA_HOME=/path/to/jdk
export VPU_BUILD="$PWD/output/vpu-classes"
export VPU_SRC_DIR="$PWD/hw/VexiiMico"
DR=deploy/vexii/rtl
classes=$("$DR/vpu-classes.sh")
VPU_CLASSES="$classes" RTL_WORK="$PWD/output/unit" "$DR/check-vpu.sh"
# 同样的软件和寄存器数，分别切换硬件；不需要模型文件
python -m deploy.vexii.rtl.vpu_bench output/sweep --vlen 512 --mac 128 --regs 4 --schedules 0 1 2
python -m deploy.vexii.rtl.vpu_bench output/pipe --vlen 512 --mac 128 --regs 4 --schedules 2 --modes legacy both --pipe
python -m deploy.vexii.rtl.vpu_bench output/short --vlen 128 --mac 128 --regs 4 --schedules 1 2 --modes legacy score both
# 整合回归：VLEN/MAC/TileLink = 256/128/64
python -m deploy.vexii.rtl.vpu_bench output/check256 --vlen 256 --mac 128 --regs 4 --schedules 0 2 --modes legacy both
```

[扫参脚本](../deploy/vexii/rtl/vpu_bench.py)按软件版本只编译一次，每组 `results.json` 记录 SHA-256、原始采样、中位数、实际提交计数、重叠监视器结果。`VPU_TRACE` 的 `independent`、`chained` 表示 **在 LOAD 尚未全部返回时实际消费的 MAC 切片数**，分别对应两源已完整就绪、至少一个源尚未全齐；不是总线利用率，更不是节省的周期数。计数覆盖整个测试程序，不只某一个计时段。

手工构建和运行一组：

```bash
b=$PWD/output/one-vpu
make -C project -j3 MAIN=tests/vpu_schedule_test TARGET=vexii_soc OPT='cfu ref' \
  MARCH=rv32imafc_zifencei VLEN=512 VPU_SCHEDULE=2 SPRAM=1 RAM_SIZE=256K SPARSE_RAM_SIZE=64M \
  PROGRAM="$b/test" BUILD="$b/obj" compile
SOC_MODE=cfu VPU_CLASSES="$classes" VPU_VLEN=512 VPU_MAC=128 VPU_REGS=4 VPU_MODE=both \
  VPU_MONITOR=1 RTL_WORK="$b/rtl" "$DR/run.sh" "$b/test.elf"
```

完整 Cactus 需要[事先生成的 case](CACTUS_VEXII.md)，每个 `BUILD` 只用于一个配置。例：

```bash
c=$PWD/output/cactus-v4/whistle
b=$PWD/output/whistle-512
make -C project -j3 MAIN=cactus TARGET=vexii_soc OPT=cfu CACTUS_CASE="$c" BUILD="$b" \
  MARCH=rv32imafc_zifencei VLEN=512 VPU_SCHEDULE=2 CACTUS_QK_BATCH=1 \
  SPRAM=1 RAM_SIZE=256K SPARSE_RAM_SIZE=64M compile
python -m deploy.cactus_vexii inspect "$c" "$b/cactus.elf" --soc cfu
# Spike 只做指令功能验证，不模拟 overlap 或计时
CHIPYARD_DIR=/path/to/chipyard CFU_VLEN=512 CFU_VREGS=4 MAX_INSNS=500000000000 TIMEOUT_SEC=5400 \
  deploy/vexii/isa/run.sh "$b/cactus.elf" > "$b/isa.log"
python -m deploy.cactus_vexii decode "$c" "$b/isa.log" --compare
```

## 3. 同条件实测

MiCoSoc RV32IMAFC，I/D L1、BTB、64 位 TileLink、SparseMemory A 延迟 4 周期，seed 42。用 `rdcycle` 测调用区间，预热一次后取五次中位数，包含同步及输出写入，不含参考计算和串口。下列微基准均为 4 寄存器、128 位 MAC；`2×32×128` 指两条 128 维输入查询、32 个输出。

### 先改软件，再改硬件

原始 `e1602d7` 二寄存器 RTL 上，128 位向量的 `2×32×128` 用原 MatMul 为 15,002 周期，调度 1 为 7,815 周期（1.92×）。换到新版阻塞实现、4 寄存器，两数不变。固定调度 2 及 512 位向量，同一 ELF：

| 硬件 | `1×65×64`，步长 120 B | `2×32×128` | 独立重叠切片 | 分片 Chaining |
|---|---:|---:|---:|---:|
| 阻塞 | 2,182 | 3,772 | 0 | 0 |
| 仅 LOAD 当拍返回 | 2,184 | 3,761 | 0 | 0 |
| Scoreboard | 1,502 | 2,509 | 4,321 | 0 |
| Chaining | 1,656 | 3,134 | 4,352 | 297 |
| 两者同时开 | **1,377** | **2,260** | 1,744 | 2,887 |
| 两者 + MAC 输入流水 | 1,409 | 2,324 | 1,747 | 2,888 |

五个非流水实验每次均为 1,304 LOAD、10,432 GET、1,196 VDOT、4,784 个计算片。512 位原 MatMul 同负载 `2×32×128` 为 7,069 周期；调度 1 阻塞为 3,734，调度 2 阻塞为 3,772。硬件单独收益 3,772/2,260 = **1.67×**，软件与硬件合计 7,069/2,260 = **3.13×**。短向量 128/128 时，调度 2 在阻塞、Scoreboard、两者全开下为 7,790、4,770、4,276 周期；分片消费均为零。`1×32×48` 特意保留未填充输入，512 位时全部走标量，约 14,000 周期；不能用该行宣称硬件加速。

### 真实交叉注意力：只计一个头的 Q·K

从原发布样本的主机 C 路径留存 BOS 第 0 层第 0 头，使用完整 `[row,8 heads]` KV 排列，K 的步长 960 B。每次逐元素对照独立 NumPy INT32 参考。512 位下零尾准备计入计时。这里不含前端、投影、分数缩放、Softmax 或 V 加权。

| VLEN / 调度 / 硬件 | Whistle 23 键 | Mirage 257 键 |
|---|---:|---:|
| 128 / 逐键 / 阻塞 | 10,565 | 120,270 |
| 128 / 1 / 阻塞 | 1,598 | 12,431 |
| 128 / 1 / Scoreboard | 1,579 | 11,733 |
| 128 / 1 / 两者 | 1,441 | 10,192 |
| 128 / 2 / 阻塞 | 1,745 | 12,415 |
| 128 / 2 / Scoreboard | 1,240 | 7,842 |
| 128 / 2 / 两者 | 1,175 | 7,087 |
| 512 / 逐键 / 阻塞 | 9,929 | 112,848 |
| 512 / 1 / 阻塞 | 996 | 6,760 |
| 512 / 1 / Scoreboard | 986 | 6,750 |
| 512 / 1 / 两者 | 894 | 5,722 |
| 512 / 2 / 阻塞 | 1,070 | 6,834 |
| 512 / 2 / Scoreboard | 812 | 4,119 |
| 512 / 2 / 两者 | **769** | **3,608** |
| 512 / 2 / 阻塞 + 流水 | 1,093 | 7,091 |
| 512 / 2 / 两者 + 流水 | 782 | 3,739 |

只改变硬件，512 位的调度 2 分别提速 **1.39×、1.89×**。只打开 Scoreboard 以后，Chaining 又将 Mirage 的 4,119 降至 3,608 周期。不要将“逐键→批量”的软件收益全算给硬件。更宽也不是读取更少：这两份模型的 48→64 B 补齐使查询和键各多读三分之一，收益主要来自摊薄控制开销和重叠。

## 4. Vivado 2025.2 单 VPU OOC 比较

```bash
for mode in legacy async score chain both; do
    out="$PWD/output/ppa-$mode"
    "$DR/vpu-classes.sh" "$out/rtl" "$mode" 512 128 4
    python -m deploy.vexii.rtl.vpu_ppa "$out/rtl/VpuCfu.v" "$out/route" --threads 2
done
"$DR/vpu-classes.sh" "$PWD/output/pipe-rtl" both 512 128 4 pipe
python -m deploy.vexii.rtl.vpu_ppa output/pipe-rtl/VpuCfu.v output/pipe-route
```

器件 `xcau25p-sfvb784-1-i`，时钟 4 ns，非时钟输入及输出均假定 0 ns 边界延迟。相同 OOC 综合、优化、布局、物理优化和布线，检查路由完整性、时钟和约束覆盖。表中 LUT 含存储 LUT；各组均无 DSP、BRAM。负裕量如实保留。

| 实现 | LUT | FF | Setup WNS (ns) | 寄存器间最差 Setup (ns) | Hold WHS (ns) |
|---|---:|---:|---:|---:|---:|
| 阻塞 | 6,519 | 145 | −5.072 | −5.072 | −0.077 |
| 异步 | 6,507 | 145 | −4.821 | −4.808 | −0.077 |
| Scoreboard | 6,504 | 148 | −4.804 | −4.804 | −0.077 |
| Chaining | 6,266 | 136 | −5.219 | −5.219 | −0.077 |
| 两者 | 6,541 | 159 | −5.154 | −5.085 | −0.077 |
| 阻塞 + 流水 | 5,403 | 402 | −1.451 | −1.451 | −0.076 |
| 两者 + 流水 | 5,211 | 421 | −1.510 | −1.510 | −0.076 |

**全部完成布线，但没有一组达到 4 ns。** 非流水两开相对阻塞多 22 个 LUT、14 个 FF，这是这次实现的净差异，不是独立控制模块的面积。两开再启用流水多 262 个 FF、少 1,330 个 LUT，最差 Setup 改善 3.644 ns，代价是 Mirage 点积多 131 周期。关键路径由寄存器读取、切片、点积到累加，转向点积归约到累加。OOC 未固定 `HD.CLK_SRC`，存在时钟偏斜及边界 hold 限制，不能据此给出整机 Fmax、功耗或实板吞吐。

## 5. 验证边界

- 直连 VPU 20 个配置覆盖十种精度组合、背压、乱序 D、WAW、RAW、CONFIG 排空、连续点积、单拍、RAM/FF、pipe、fast。独立参考通过 2,660 次 VDOT、9,292 个 GET；观测到 4,252 次同向量乱序返回。测试遵守当前 Vexii `CfuPlugin` 的 Flow 回复契约，并非形式化证明。
- 主机 128/256/512 三种宽度、三发布模型的完整路径和首头探针均通过；512 位含 ASan/UBSan。环绕/掩码专项每个宽度 100,352 个窗口，另测最后槽可读尾部恰够和不足。
- Spike 在 128 和 512 位调度 2 下均完整运行 Needle 3 和 Whistle，分别与主机和 PyTorch 匹配 5/5、8/8 ID；128 位 CONFIG 分别从 10,800/47,936 降至 2,160/2,496。512 位三个真实首头均通过；Whistle 首头也在双开 MiCoSoc RTL 上得到 −342。Mirage 本轮完整 ELF 只核对构建和静态布局，实际 RTL 性能来自上述 QK 回放，不是完整大模型推理或 FPGA 实板。
