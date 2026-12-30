# Needle 3、Whistle、Mirage 部署到 VexiiRiscv MiCo

本文是 **`TARGET=vexii`：RV32IMAFC + MiCo W32 + 64 MiB 可执行 RAM，每次加载一个 ELF**。默认 `vexii.ld` 只有 10 MiB，三个发布模型都实际链接失败。另见 [双 RAM 的 `TARGET=vexii_soc`：MiCo VPU CFU 与 SIMD 同条件实测](CACTUS_CFU.md)；两者的内存、控制台和指令编码不通用。均非 BitNet CFU、RVV 或 FPGA 实板。

| 模型 | 主机离线准备 | 在目标处理器执行 | 返回给主机 |
| --- | --- | --- | --- |
| Needle 3 | 文本分词或直接给 ID | 带 KV8 缓存的逐 token 前向、贪心生成 | 新 token ID |
| Whistle | 解 WAV 容器，保留 16 kHz 单声道 PCM16 | 增益、FFT、log-mel、分块卷积、双向编码、跨注意力、语言选择与转写 | 语言和转写 ID |
| Mirage | 图像解码、方向校正、512² RGB letterbox | 视觉主干、热图、物体和文字候选框、区域槽、跨注意力与紧凑描述 | 框、分数、语言和带区域引用的 ID |

这是**离线单样本裸机程序**。目标不需要 Python、SDK、文件系统或堆。更换输入要重新打包和链接；没有麦克风、摄像头或真实板卡的启动驱动。主机负责把 ID 还原成字符串。Whistle 只做精确全零静音判断，不是完整 VAD；Mirage 的候选框没有 SDK 后过滤，**目标不执行 OCR 读头、实例掩码或 `extract`**，它们不参与描述生成。没有 Needle 工具语法约束或真实设备控制。

## 1. 生成一份固定输入

从 MiCo-python 根目录使用 Bash、`mico_env` 和匹配的 MiCo-SW、MiCo-Lib。按[归档准备说明](CACTUS.md)缓存三份发布权重即可；不用下载主权重或 SDK。例子用 Pillow 和带 `flite` 的 FFmpeg 生成两种媒体。每次使用**新目录**，路径不要包含空格或 shell 元字符。

```bash
set -euo pipefail
conda activate mico_env
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=''
D="$PWD/output/vexii-demo"
python examples/cactus_calibration.py "$D/input" --images --audio
python -m deploy.cactus_vexii prepare needle3 --tokens 2,10,20,30,40 --max-new 5 --out "$D/needle3"
python -m deploy.cactus_vexii prepare whistle --audio "$D/input/holdout-0.wav" --max-new 32 --out "$D/whistle"
python -m deploy.cactus_vexii prepare mirage --image "$D/input/holdout-0.png" --max-new 160 --out "$D/mirage"
```

- 默认发布包先校验 SHA-256。可改用 `--archive /absolute/path/winner.cact` 指定**可信本地** [MPQ 产物](CACTUS_MPQ.md)，仍检查归档和模型几何。只支持这里固定的三种模型结构、分组 128 的 CQ2/CQ4、KV8。Needle 要有置信度头且第 0 层无 Engram；运行时不计算置信度。发布版以外的权重真实性由调用者负责。
- `--text` 按无标签搜索的 RAW BPE 编码，不自动加 BOS，遇到 EOS 或 `<|im_end|>` 停止。`--tokens` 使用原始非 padding ID，仅遇 EOS 停止。Whistle 支持不超过 30 秒的 WAV 和可选 `--language en`；Mirage 默认 `en`。总上下文（含前缀和生成预算）不超过 512 和归档的 `max_seq_len`。长 Needle 序列还受归档 KV 窗口限制，Python 重算前缀不等于有限缓存。
- [生成器](../deploy/cactus_vexii.py)写入 `case.h`、`case.bin`、`case.json`。包含完整目录副本、独立探针输入/参考和实际输入，不含预先生成的答案。完整推理跳过探针数据。[C 入口](../project/cactus.c)以 64 字节对齐直接嵌入原始 `.cact` 和输入，不把 CQ 转换为 MiCo 均匀 Q2/Q4。生成头引用绝对路径；移动目录或权重后重新准备。**ELF 含原始模型和用户输入，不要分发或提交。**

## 2. 主机对照与交叉编译

需要 GNU make、GCC 和带 `rv32imafc/ilp32f` newlib 多库的 `riscv64-unknown-elf-*` 工具链（本机 GCC 15.1.0，F 已带 Zicsr）。`MAIN=cactus` 的 ELF、汇编、map 和对象均在 `BUILD`；不同目标与选项使用不同目录，勿用共享 `make clean`。以下生成主机程序和完整 RV32 程序，不启动 RTL。

```bash
rv=(TARGET=vexii MARCH=rv32imafc_zifencei LARGE_RAM=1 OPT=simd)
for f in needle3 whistle mirage; do
    c="$D/$f"
    make -j4 -C project MAIN=cactus TARGET=host CACTUS_CASE="$c" BUILD="$c/host" compile
    "$c/host/cactus.elf" > "$c/host.log"
    python -m deploy.cactus_vexii decode "$c" "$c/host.log" --compare
    make -j4 -C project MAIN=cactus "${rv[@]}" CACTUS_CASE="$c" BUILD="$c/rv" compile
    python -m deploy.cactus_vexii inspect "$c" "$c/rv/cactus.elf"
done
```

`decode --compare` 对相同输入做一次独立 PyTorch 贪心生成，逐个比较 ID（包括语言、引用、EOS），不一致会给出首个分叉位置并返回非零。它不核对标签，也不把教师生成结果送进 C。不同平台、归约顺序、长窗口或接近 A8 舍入边界的输入仍可能分叉。日志须与对应的样本、固件一起保管。`inspect` 检查 ELF32、入口、单精度 ABI、RAM 加载段、栈、嵌入模型和输入的 SHA-256、强符号 `MiCo_Q8_MatMul` 以及其指令边界上的 `DOTP8x8`；`--ram-bytes 33554432` 等可收紧验收，超额返回非零。静态指令位置数不是实际执行次数。

### 为什么需要 64 MiB

目标 `0x80000000..0x83ffffff`，ELF 原地加载，MiCo-SW 为此入口打开 `gp` 初始化，禁用 FMA 收缩，堆设为 0，栈从大内存模板的 32 MiB 改为 512 KiB。启动时若 `.data` 源和目的相同则跳过复制，仍清零 BSS。当前仿真模板只有一个 RWX 段，链接器会警告；板级只读权重、分段保护和 Flash/XIP 需另配。

下表来自 ELF 的 `PT_LOAD.p_memsz`，**包含**代码、对齐、权重、输入、静态池、BSS 和预留栈。不是进程 RSS、Flash 用量或实际工作区的水位。不要把三份 ELF 同时装入同一个地址空间。

| 模型与输入 | 归档 B | ELF 占 RAM B | MiB | 64 MiB 剩余 |
| --- | ---: | ---: | ---: | ---: |
| Needle 3 发布，5+5 ID | 35,335,380 | 44,383,680 | 42.33 | 21.67 MiB |
| Whistle 发布，28,320 个样点 | 16,919,407 | 32,117,056 | 30.63 | 33.37 MiB |
| Mirage 发布，蓝色圆形 | 21,611,043 | 61,513,472 | 58.66 | 5.34 MiB |
| Needle 16 层，输入 KL，5+5 ID | 33,427,284 | 42,470,656 | 40.50 | 23.50 MiB |
| Whistle 解码 KL，25,840 个样点 | 16,722,799 | 31,915,456 | 30.44 | 33.56 MiB |
| Mirage 描述 KL，HELLO 图 | 21,512,739 | 61,415,232 | 58.57 | 5.43 MiB |

前端[工作池](../project/cactus/common.h)在阶段间复用。[语音](../project/cactus/whistle.h)以 32 输出帧为一块，实测 23 帧时池高水位 3,686,720 B；[视觉主干](../project/cactus/mirage.h)和[定位](../project/cactus/ground.h)共用的池最高 19,650,560 B。高水位**已在**静态预留内，不要重复相加。FP16 小权重只展开一次，CQ 权重按行展开；[跨注意力](../project/cactus/cross.h)按输入缓存每层、每行、每头的两份 INT8 向量及尺度（120 B）。`--budget-bytes` 的归档上限须扣除非权重空间，并对最终产物重新 `inspect`。例如 8 层回答 KL 的 16,456,852 B 归档，加上 141 ID 的工具请求和 40 个生成位置后占 25,491,008 B，仍大于 16 MiB。

## 3. 指令级运行完整 ELF

普通 Spike 不认识自定义指令。可选的 [Spike 运行器](../deploy/vexii/isa/README.md)链接匹配版本的 `libriscv.so`，在 RV32IMAFC 上实现 Vexii 控制台、退出和 **`0x0b / funct3=4 / funct7=1` 四个有符号字节的点积**。它不改 ELF、不替执行模型前向。下面在第 2 节后执行，保留符号表。几十亿到上千亿条客体指令可能需要数分钟至数十分钟。

```bash
export CHIPYARD_DIR=/path/to/chipyard  # 或设置 SPIKE_PREFIX
export ISA_BUILD="$D/isa" TIMEOUT_SEC=3600 MAX_INSNS=400000000000
deploy/vexii/isa/check.sh "$PWD"
for f in needle3 whistle mirage; do
    c="$D/$f"
    deploy/vexii/isa/run.sh "$c/rv/cactus.elf" > "$c/isa.log" 2> "$c/isa.stats"
    python -m deploy.cactus_vexii decode "$c" "$c/isa.log" --compare
done
```

验收同时要求 `PASS`、`a0=0`、应用 `CX_PASS` 和输出对照；非静音真实样本的 `v4s8` 应非零。模拟器的时间和指令计数不能当成 Vexii 的周期数、帧率或能耗。Q/K 本身是均匀 INT8，解码器自注意力、跨注意力和 Whistle 编码器在此调用 MiCo SIMD。**主要的 CQ2/CQ4 权重投影尚未硬件加速**：索引是非均匀码本，不能当成 INT2/INT4；矩阵展开、浮点点积、Hadamard、视觉注意力等仍是软件路径。

### 完整 ELF 的指令级实测

上述六个完整 ELF 均执行到正常退出。**212 个输出 ID** 均与主机 C 和独立 PyTorch 生成相同，Whistle / Mirage 的计数包含语言标签和 EOS。`instret` 包括启动、控制台和最多 1,023 条终止自旋，取决于编译器和构建选项。这里的数量级说明了为什么**能跑不代表能实时跑**。

| 模型 | 逐 ID 一致 | 扩展 Spike 的 `instret` | 执行 `DOTP8x8` |
| --- | ---: | ---: | ---: |
| Needle 3 | 5/5 | 37,154,408,448 | 129,600 |
| Whistle | 8/8 | 17,373,995,008 | 575,232 |
| Mirage | 86/86 | 163,767,273,472 | 19,847,424 |
| Needle 16 层输入 KL | 5/5 | 30,996,803,584 | 103,680 |
| Whistle 解码 KL | 8/8 | 17,016,037,376 | 495,360 |
| Mirage 描述 KL | 100/100 | 166,586,670,080 | 12,710,400 |

可从几何独立推导点积次数。每个 48 维 Q·K 使用 12 条四通道指令。令 `S` 为实际前向步数，`R` 为编码后记忆行数。短序列无 padding 时，Needle 为 `12 × 层数 × 12 × S(S+1)/2`，这里 `S=5+5−1`。另两者为 `12 × 8 × 8 × (S(S+1)/2 + SR)`，Whistle 再加双向编码的 `12 × 8 × 8 × R²`。Whistle、Mirage 发布版的 `R` 分别为 23、257；MPQ 使用 `holdout-1.wav`、`holdout-2.png`，分别为 21、115。六组的实际指令次数与这些公式一致；**音频和图像使用了不同输入，不是同输入加速比**。所有数值均为本次构建的记录，后续非数值改动（如声明错误路径不返回）也可能改变 `instret`。

## 4. 在 VexiiRiscv RTL 上做有界验证

使用 [Verilator 驱动和准备说明](../deploy/vexii/rtl/README.md)。原始测试使用外部已有的 VexiiMico `e1602d7712ac`、SpinalHDL `72624dec` 编译类、JDK 11 和 Verilator 5.035。旧硬件 gitlink `d2c429b3` 缺 `ParamMiCo`，**不能直接使用**；新 [MiCo VPU 分支](MICO_VPU.md) 以实测的 `e1602d7712ac` 为基线。未验证从零构建这些类。驱动要求 32 位 `MiCoMultiCyclePlugin`，关闭不识别该扩展的 RVLS，用实际提交端口计数。设置好 `D`、`rv` 后：

```bash
export VEXII_DIR=/path/to/compatible-built-VexiiMico
export JAVA_HOME=/path/to/jdk
export RTL_WORK="$D/rtl-work"
for f in needle3 whistle mirage; do
    c="$D/$f"
    make -j4 -C project MAIN=cactus "${rv[@]}" CACTUS_CASE="$c" CACTUS_PROBE=1 BUILD="$c/probe" compile
    python -m deploy.cactus_vexii inspect "$c" "$c/probe/cactus.elf"
    timeout 600 deploy/vexii/rtl/run.sh "$c/probe/cactus.elf" | tee "$c/rtl.log"
done
```

每个探针从完整发布归档读取解码器第 0 层的 CQ 矩阵。NumPy 提供 BOS 的归一化输入，**不是整网输入**；处理器实际计算首个头的 Q/K 投影、首个卷积 tap、归一化、逐头 A8 和 Q·K。逐字节核对 96 个量化值，并比较点积。成功需看到 `CX_PROBE_PASS`、`MICO_COMMITS=12 DOTP8x8=12` 和 `CACTUS_RTL_PASS`。实测点积为 Needle **−5050**、Whistle **−342**、Mirage **16810**。含启动、目录检查和 I/O 的探针分别为 13,390,307、9,095,333、9,174,228 个周期；这些数不能按层外推整网。

附加的[小模型 RTL 测试](../project/tests/needle_vexii_test.c)不依赖真实权重，使用同一个解码器和独立 NumPy KV8 金值：

```bash
python examples/needle_make_fixture.py
make -j4 -C project MAIN=tests/needle_vexii_test "${rv[@]}" BUILD=build/cx-rtl-tiny \
  PROGRAM=build/cx-rtl-tiny/tiny \
  EXTRA_CFLAGS='-DUSE_GP -ffp-contract=off -fno-strict-aliasing -Wl,--defsym=__stack_size=524288' compile
timeout 1200 deploy/vexii/rtl/run.sh project/build/cx-rtl-tiny/tiny.elf
```

两层合成网络执行 5 个位置，检查全部 **640** 个 logits 和每个 argmax；RTL 实测通过，提交 **240** 条 MiCo 点积，41,873,852 周期。**没有**在 RTL 上跑完三个真实大模型，也未测实板。不要只凭 `main` 返回就判成功：仿真启动代码默认跳 `pass`，错误路径必须显式 `exit(1)`。

## 5. 任务与数值边界

- 发布版主机 C 与 PyTorch 的三个输入各自逐 ID 一致：文本 `455 8110 624 1770 511`，转写 `Set the alarm for seven.`，图像 1 个候选框 `[100,70,908,935]`，描述含 `blue circle` 和 `<det:0>`。上表三组 MPQ 样本也逐 ID 一致。使用[部署回归](../tests/test_cactus_vexii.py)及 `python -m pytest -q tests/test_cactus_vexii.py` 复查；缺少权重或交叉编译器时相关实包项会跳过。
- 一致不等于任务正确。Whistle MPQ 把 `Is the front door open?` 识别成 `Is the front or open?`。对同一 `tool_prompt('Turn off the bedroom light.')`，8 层回答 KL 模型提议了不存在的 `set_light_brightness`，16 层回答 KL 模型才提议 `set_power`，设备为 `bedroom light`，参数为 `false`。这些只是生成字符串。
- 修复了 [Needle ROW 的反量化顺序](../project/NEEDLE.md)：先逐值恢复 A8 再做 FP32 点积。`2,10,20,30,40` 在 16 层输入 KL 归档上，第二个 token 已从 8092 恢复到 304。仍不承诺跨库逐 logit 一致。
- 30 秒重复合成语音的 C / PyTorch 编码向量整体余弦约 0.99971，但最差帧约 0.98722，未达诊断目标 0.995。四个视觉输入的编码向量最大绝对差约 1.0e−4；关闭 FMA 时，中间 stride-8 特征有一个点超过 `atol=rtol=1e-5`。未验证真实场景准确率、自然语音 WER 或长上下文任务质量。
