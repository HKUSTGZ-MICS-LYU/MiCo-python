# Cactus 在 MiCoSoc 上：VPU CFU 与 SIMD

本文保留两寄存器、阻塞式 LOAD 和逐键调用的原始基线。新增的跨步调度、异步 LOAD、Scoreboard、分片 Chaining 与 Vivado 测量见 [MiCo VPU 软硬件优化](MICO_VPU.md)。两版不要混用动态指令计数。

本次测试的是 **`TARGET=vexii_soc OPT=cfu` 的 `VpuCfu`**，不是 `OPT=bncfu`、裸核 `TARGET=vexii` 或 FPGA。`OPT=simd` 对照也运行在 `vexii_soc`，不拿以前裸核的周期作分母。三模型共用同一个[裸机入口](../project/cactus.c)。完整固件的功能用扩展 Spike 检查；周期只来自实跑的 Verilator RTL。

## 1. 真实硬件接口与内存图

- 同一 RV32IMAFC 核、I/D L1、BTB、单一 custom-0 解码器。CFU 使用 `--mico-vpu`，VLEN=128、MAC 宽 128、TileLink 宽 64，两个向量寄存器。对照是 `--mico --mico-width 32`。硬件版本、JDK、Verilator 和预编译类要求见 [RTL 环境](../deploy/vexii/rtl/README.md)。本机硬件为 `e1602d7712ac`，父仓旧硬件指针不含 `ParamMiCo`；没有更改硬件子模块或验证从零构建。
- [CFU Q8 实现](../project/MiCo-Lib/targets/vexii_soc/cfu/qmatmul.c)每次进入 MatMul 都写 CSR `0xBC0[31]`、执行 `fence.i`、`CONFIG(8,8)`。`LOAD` 通过 TileLink 从内存取数，寄存器编号由指令字段给出。每个 48 维 Q·K 需要 **1 CONFIG、6 LOAD、3 VDOT**；W32 则需要 12 条 `DOTP8x8`。两者都用 `0x0b`，仅看到这个操作码不代表用到了 CFU。CFU 的 Q8 行地址不足 8 字节对齐时走标量，整向量后的尾项也走标量。
- 采用 [SPRAM 链接布局](../project/MiCo-Lib/targets/vexii_soc/soc_sp.ld)：`0x80000000` 起 256 KiB 片内程序 RAM，`0x82000000` 起 64 MiB 外部数据预算。硬件仿真端口本身映射 256 MiB，**64 MiB 是本次链接和验收上限**。不把两段之间的空洞算入占用，也不能挪用剩余片内空间抵消片外超限。权重、输入、BSS、工作池及 512 KiB 栈计入数据段，模型不使用堆。启动跳过原地 `.data` 自拷贝，仍清 BSS。

完整发布固件的 `PT_LOAD.p_memsz`（字节）。这不是 RSS、芯片面积或运行中的工作区峰值；一个 ELF 只嵌入一个模型和一份固定输入。

| 模型 | CFU 片内 | SIMD 片内 | 两者片外 | CFU 合计 MiB | 片外剩余 MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Needle 3 | 50,244 | 50,220 | 44,344,192 | 42.34 | 21.71 |
| Whistle | 77,604 | 77,580 | 32,053,760 | 30.64 | 33.43 |
| Mirage | 68,254 | 68,230 | 61,458,752 | 58.68 | 5.39 |

## 2. 编译与指令级推理

先在 MiCo-python 根目录完成[生成固定输入](CACTUS_VEXII.md)第 1 节，沿用 `D`、`mico_env`、本地权重和 `riscv64-unknown-elf-*` 工具链。下面使用 Bash，构建目录必须互相独立且不含空格。权重、输入、ELF、生成的头均仅限本地。

```bash
set -euo pipefail
soc=(TARGET=vexii_soc MARCH=rv32imafc_zifencei VLEN=128 SPRAM=1 RAM_SIZE=256K SPARSE_RAM_SIZE=64M)
for mode in cfu simd; do
    for f in needle3 whistle mirage; do
        c="$D/$f"
        for kind in full probe; do
            b="$D/soc/$mode/$f/$kind"
            probe=0; if [[ $kind == probe ]]; then probe=1; fi
            make -j4 -C project MAIN=cactus "${soc[@]}" OPT="$mode" CACTUS_CASE="$c" \
                CACTUS_PROBE="$probe" BUILD="$b" compile
            python -m deploy.cactus_vexii inspect "$c" "$b/cactus.elf" --soc "$mode"
        done
    done
done
```

`inspect --soc cfu` 校验两段及权限、栈、模型及输入哈希、强 Q8 符号、CFU 指令序列中的各指令及内核对象的 `__mico_cfu_vlen`。`--soc simd` 则要求 SIMD 点积。`--ram-bytes` 对 SoC 限制外部 RAM，`fits` 分段判定。改编译选项要换 `BUILD`。

可选[指令级驱动](../deploy/vexii/isa/README.md)只模拟 VPU 的 **Q8×Q8** 子集、CSR、分离 RAM 和 SoC UART，不执行下文的 Q8×1 实验。不要把 `CFU_VLEN` 设为全局环境变量。每个大模型可能需要数分钟到数十分钟。

```bash
export CHIPYARD_DIR=/path/to/chipyard ISA_BUILD="$D/isa-soc"
CFU_VLEN=128 deploy/vexii/isa/check.sh "$PWD"
for f in needle3 whistle mirage; do
    b="$D/soc/cfu/$f/full"
    CFU_VLEN=128 TIMEOUT_SEC=5400 MAX_INSNS=500000000000 \
        deploy/vexii/isa/run.sh "$b/cactus.elf" > "$b/isa.log" 2> "$b/isa.stats"
    python -m deploy.cactus_vexii decode "$D/$f" "$b/isa.log" --compare
done
```

要求退出成功、`PASS a0=0`、`CX_PASS`、`torch_match=true` 以及符合几何的动态计数；`v4s8` 应为零。`instret` 和主机耗时都不是硬件周期。输入和输出边界与[裸核验证](CACTUS_VEXII.md)相同：Whistle 从 PCM16 起，Mirage 从 RGB 起且不含 OCR 读头或实例掩码，Needle 只输出 ID。

### 实测：完整 CFU ELF，扩展 Spike

| 模型 | 与主机 C、PyTorch 相同的 ID | CONFIG | LOAD | VDOT |
| --- | ---: | ---: | ---: | ---: |
| Needle 3 | 5/5 | 10,800 | 64,800 | 32,400 |
| Whistle | 8/8 | 47,936 | 287,616 | 143,808 |
| Mirage | 86/86 | 1,653,952 | 9,923,712 | 4,961,856 |
| Needle 16 层输入 KL | 5/5 | 8,640 | 51,840 | 25,920 |
| Whistle 解码 KL | 8/8 | 41,280 | 247,680 | 123,840 |
| Mirage 描述 KL | 100/100 | 1,059,200 | 6,355,200 | 3,177,600 |

六份 ELF 完整执行，合计 **212/212 个输出 ID 一致**，执行 **8,465,424** 条 VDOT。MPQ 使用[从主权重搜索的归档](CACTUS_MPQ.md)，准备时用 `--archive` 指定，分别为 33,427,284 / 16,722,799 / 21,512,739 B；输入分别用相同的 5 个 Needle ID、`holdout-1.wav`、`holdout-2.png`。三份发布版在同一 SoC 上也编译了 SIMD 完整 ELF 作静态内存对照，表中的执行计数只来自 CFU。

对窗口内无 padding 的这些样本，`CONFIG` 次数等于 Q·K 数。令 `S` 为实际前向步数，`R` 为编码后记忆行数。Needle 为 `层数 × 12 × S(S+1)/2`，本例 `S=9`；另外两者为 `8 × 8 × (S(S+1)/2 + SR)`，Whistle 再加 `8 × 8 × R²`。逐个核对 `LOAD=6×CONFIG`、`VDOT=3×CONFIG`，不依赖静态反汇编推测是否执行过 CFU。

相同 ID 指**同一归档与输入跨后端一致**，不是任务正确。Needle 只比较指定的 5 个新 ID；Whistle 发布版输出 `Set the alarm for seven.`，KL 版换用 `holdout-1.wav`，和教师一样错把 `door` 读作 `or`。Mirage 发布版返回框 `[100,70,908,935]` 和 `blue circle`。发布版与 MPQ 的音频、图像不是同一输入，不能用两行计数比较压缩收益。

## 3. 同条件 RTL 对照

设置指向已构建硬件和 JDK 的 `VEXII_DIR`、`JAVA_HOME`。使用[双后端仿真驱动](../deploy/vexii/rtl/CactusSocSim.scala)，在 `MiCoSoc` 中分别实例化 VPU 和 SIMD；外部存储器使用同一 Spinal `MemoryAgent`、A 请求延迟 4 周期、无随机附加停顿、seed 42。UART 为 1 Mbaud。程序周期统计到首次提交 `pass`，含启动和 I/O，不含后续 UART 排空。

```bash
export VEXII_DIR=/path/to/built/VexiiMico JAVA_HOME=/path/to/jdk
for mode in cfu simd; do
    for f in needle3 whistle mirage; do
        b="$D/soc/$mode/$f/probe"
        SOC_MODE="$mode" RTL_WORK="$D/rtl-$mode" timeout 2100 \
            deploy/vexii/rtl/run.sh "$b/cactus.elf" | tee "$b/rtl.log"
    done
done
python examples/needle_make_fixture.py  # 仅 tiny 需要；生成本地测试归档和金值
python -m deploy.vexii.rtl.soc_bench "$D/bench" qk planes tiny
```

`soc_bench` 可只指定 `qk`（无模型依赖），`planes` 需要 Needle 发布包，`tiny` 需要合成归档。新输出目录的 `bench.json` 包含 ELF SHA-256、每次采样、提交计数和中位数；不通过校验不会产生汇总。`SOC_CYCLES` 只设失败阈值，不能代替成功条件。固件和下列微基准均使用 GCC 15.1、`-O3 -finline -ffp-contract=off -fno-strict-aliasing`。最终的 `-finline` 必须位于平台默认 `-fno-inline` **之后**，由 MiCo-SW 的 Makefile 统一设置。

| RTL 程序 | 检查值 | SIMD 周期 | CFU 周期 |
| --- | --- | ---: | ---: |
| Needle 3 首头 | −5050 | 12,420,980 | 12,421,944 |
| Whistle 首头 | −342 | 8,385,701 | 8,392,230 |
| Mirage 首头 | 16810 | 8,448,205 | 8,460,975 |
| 两层合成 Needle 完整 5 步 | 640 logits + 5 argmax | 39,645,125 | 39,650,419 |

前三项读完整真实归档，但从预计算的 BOS `norm_in` 开始，只执行第 0 层首头的 CQ 投影、tap、归一化、A8 和 Q·K。每项 96 个量化字节一致，CFU 实际提交 1/6/3 条 CONFIG/LOAD/VDOT，对照为 12 条 DOTP8x8。小模型 QK 维度为 16，分别为 60/120/60 和 240 条。**真实大模型没有在 RTL 上端到端执行，不能由首头外推整网周期或实板性能。**

### 48 维点积：调用方式会改变结果

[QK 测试](../project/tests/cactus_qk_test.c)用相同的合成 INT8 查询和 32 个连续键。计时前预热一次，取五次 `rdcycle` 中位数，含循环、调用和 CFU 配置/栅栏，不含生成数据、校验和 UART。每次都对照标量参考，另测地址偏移 4 字节。

| 同样的 32 个点积 | SIMD 周期 | CFU 周期 | SIMD 周期 / CFU 周期 |
| --- | ---: | ---: | ---: |
| 当前接口：调用 32 次，每次一行 | 6,052 | 12,749 | 0.47× |
| 一次调用处理 32 行 | 4,368 | 3,545 | 1.23× |

向量变宽不保证更快。逐键调用重复配置和同步，批量调用可摊薄这部分开销。**批量行是独立微基准**，实际交叉 KV 中还有 scale 和 V，不能直接当成连续 `[32,48]`；表中没有搬移或重排这些数据的成本。完整小网络仍是逐键路径，统一内联选项后 CFU 比 SIMD 多用 5,294 周期（0.013%），两者基本持平。首轮探索中微基准被平台默认禁用内联，不能混用那次的周期数。

## 4. CQ2/CQ4 能否由 CFU 直接计算？

不能把索引直接当权重。实际 `VpuCfu` 的 Q2 / Q4 是二补码（Q2 解为 0、1、−2、−1），CQ 使用非等间距质心，另有每 128 元的范数和正交变换。即使重新排列整数并拟合一个缩放和偏移，使用全部质心的组也无法精确表示。**默认模型仍按 ROW 解码并做 FP32 权重投影。**

[单组概念验证](../project/tests/cactus_planes_test.c)利用 Q8×1 现有指令，不修改 RTL。[生成器](../deploy/vexii/rtl/cq_planes.py)取 Needle BOS 的 `layer00.q_proj` 第 0 行第 0 组（CQ2）和 `mhc_phi_pre` 第 0 行第 1 组（CQ4）。每组 128 元，使用全行 A8 量化尺度，在主机把码本分解为 DC 和 3 / 15 个 Walsh 符号平面。目标计算整数 `u = Hq`，其中 `|u| ≤ 16256`，拆成两个有符号字节 `lo + 256·hi`，再以 Q8×1 点积和浮点系数重组。每组 6 / 30 个整数结果对照 NumPy 和标量 C；两条路径的最后结果都要满足独立浮点行参考 `atol=2e-7, rtol=2e-6`。

| 128 元单组，五次中位数 | 同一 ELF 的 ROW | 位平面合计 | 其中 Q8×1 MatMul | ROW / 位平面 |
| --- | ---: | ---: | ---: | ---: |
| CFU / CQ2 | 17,714 | 11,148 | 1,683 | 1.59× |
| SIMD / CQ2 | 17,673 | 10,996 | 1,474 | 1.61× |
| CFU / CQ4 | 17,645 | 14,794 | 4,452 | 1.19× |
| SIMD / CQ4 | 17,589 | 17,187 | 6,837 | 1.02× |

两端都从已量化的 A8 开始。ROW 计入解包、解码、权重 FWHT 和浮点点积；位平面计入激活 FWHT、拆字节、矩阵乘法、系数与尺度重组。权重离线准备不计时。**代价**是只看每组索引负载就从 32→48 B、64→240 B，另需系数；更换浮点求和顺序也可能改变后续 A8 舍入。单组结果不能证明完整投影或整网等价、加速，更不能当作 CFU 对 SIMD 的加速比。
