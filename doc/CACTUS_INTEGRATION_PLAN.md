# MiCo × Cactus 4：三模态接入计划 v0.1

2026-12-28 · 提案，未接入产品代码 · 分支 `feat/cactus-ecosystem` · 基线 `main@7cf7acb`

**建议先用官方引擎跑通三个模型，再按 Needle 3 → Whistle → Mirage 的顺序接入 MiCo 原生量化和部署。** 两条路径用同一份归档、输入和评分脚本。前者回答“官方给出什么结果”，后者回答“在指定硬件预算下，MiCo 能保留多少任务质量”。不要等三个模型的 C 实现完成才开始评测，也不要把调用 SDK 算成完成了模型移植。

首个可交付版本以 Linux x86-64 为准：能离线检查三个归档、用官方引擎复跑三个任务、用 MiCo 在 Needle 3 上完成一次 **选深度 → 搜位宽 → 导出 → 重新加载 → 实测**。Whistle、Mirage 在这一版先提供参考结果和格式检查，原生移植按后文独立验收。

这个顺序取决于能否定位误差：Needle 已有可运行的 Python 和 C 原型；Whistle 能通过 `embed` 直接检查编码器，再接交叉注意力；Mirage 可复用这条解码路径，但检测、分割、OCR 和结构化输出需要分别验证。

## 1. 先做哪个实验

从一个具体问题开始：**给权重文件 16 MiB，选更深的 CQ2 模型，还是更浅但提高部分权重精度的模型？** 用 32 MiB 作为第二档；两档均另计工作内存。先用 `smart_home` 的工具名、参数和拒答判断质量，再看延迟，不能只看 logits 余弦。

我用旧分支的 `slice_archive` 对本机发布版 Needle 3 做了下面的切片。数字是实际写出的文件长度，含 tokenizer 和对齐；六份文件均通过旧读取器的 `check()`，20 层切片与原文件逐字节相同。**还没有验证短切片在新引擎中的行为或质量。**

| 解码层数 | Engram 站点 | 归档字节 | 记录数 | 16 MiB 内 |
| ---: | ---: | ---: | ---: | :---: |
| 2 | 1 | 8,606,036 | 79 | 是 |
| 4 | 1 | 9,762,644 | 133 | 是 |
| 8 | 2 | 16,155,796 | 245 | 是 |
| 12 | 3 | 22,549,012 | 357 | 否 |
| 16 | 4 | 28,942,164 | 469 | 否 |
| 20 | 5 | 35,335,380 | 581 | 否 |

8 层比 16 MiB 少 **621,420 B**，却超过十进制 16 MB。20 层中仅 Engram 查找表就占 **18,800,640 B（53.21%）**，它们是按行读取的，不是普通矩阵乘。优先把深度、查表存储和计算精度分开决策，比先优化一个 MatMul 更能回答部署问题。第一轮对照：原始 20 层、原始位宽各档切片、相同深度的统一 CQ2/CQ4、混合精度候选。超预算的配置只作对照。

## 2. 本次盘点：哪些成果可以继承

### 2.1 三个仓库，不是一条旧分支

| 位置 | 本次所见 | 处理决定 |
| --- | --- | --- |
| MiCo-python | `main` 与本地 `origin/main` 均为 `7cf7acb`。与 `feat/needle3` 的共同祖先是 `947df4a`，各自独有 6 / 1 个提交。旧提交 [`7ac2a33`](https://github.com/HKUSTGZ-MICS-LYU/MiCo-python/commit/7ac2a3302411438672b84872690f8fd2f51428e9) 有 22 个文件，未更新 `project` 指针 | 从 `main` 开分支，保留 `ext/` 布局；按功能提取旧提交，不整包合并。旧版 [移植笔记](https://github.com/HKUSTGZ-MICS-LYU/MiCo-python/blob/7ac2a3302411438672b84872690f8fd2f51428e9/doc/NEEDLE_PORT.md) 有多轮修正，以代码和复测为准 |
| `project`（MiCo-SW） | 两条分支均固定 `ce74211`，原工作树检出 `f5b3f0d`。`Makefile` 有本地改动；`needle.c`、`needle_config.h`、三项 C 测试及相关样本未跟踪 | 只移植 Needle 相关差异；不夹带 LLaMa 权重、其他测试或整个子模块的版本漂移 |
| `project/MiCo-Lib` | 从父仓库锁定版本递归解析为 `a471a37`，原工作树为 `e793e07`。`include/mico_cq.h`、`src/mico/cq_matmul.c` 未跟踪，`include/nn.h` 和 `src/norm.c` 有 ZCRMSNorm 差异 | CQ 和归一化在库内独立提交。`targets/rvv.mk` 是锁定版本之后新增的，不能假设干净检出已可跑 RVV |

原 `main` 还有 `ext/MiCoGGUF`、`hw/VexiiMico` 指针差异及未跟踪的实验文件。新工作树不继承这些改动、未提交的 C 源码或被忽略的 `data/needle/`。**仅切换到旧分支无法恢复 C 实现，保全原工作树前不能清理或直接递归更新。** 本次未修改这些文件，也没有对两个子仓库提交或推送。

实施第一步：分别在独立目录按锁定版本检出 MiCo-SW 和 MiCo-Lib，先保存并核对上述文件清单、差异及哈希，再移入目标分支。若依赖较新的 ABI，单列必要的前置提交。合入顺序为 **MiCo-Lib → MiCo-SW（更新库指针）→ MiCo-python（更新 project 指针）**，每层都要能从可访问的提交重建。缺少子仓库发布条件时，官方路径和 Python 路径仍可交付，C 支持标为未交付。

### 2.2 隔离复测结果

Python 使用 `7ac2a33` 源码快照、Python 3.10.18、CPU 和本机缓存。C 使用原工作树相关源码的临时副本重新编译，不是新分支的构建，也没有直接运行遗留 ELF。

| 检查 | 结果 | 影响 |
| --- | --- | --- |
| `test_needle_cact.py`、`test_needle_cq.py` | 38/38 通过，无跳过；旧测试有一处未关闭文件的 `ResourceWarning` | 可先迁移容器、码本、打包和回归样本 |
| PyTorch 加载，按源位宽 `export_cact` 再导出 | 35,335,380 B，逐字节相同，SHA-256 与当前上游固定值一致 | 可以沿用本机 Needle 权重，旧引擎不能据此当成新引擎 |
| host CQ 算子 / 真模型解析 | `OPT=ref` 100 项通过；解析 2,285 项通过。上下文 512 时运行时报告 arena 需 5,948,032 B，预留 8,388,608 B | 这只是 arena，不是整个进程或整机峰值 |
| 输入 `2,10,20,30,40`，greedy 新增 5 token | PyTorch `quant=True` 与默认 C `ROW` 均为 `455 8110 624 1770 511`；`-DNEEDLE_CQ_MICO` 为 `455 8110 38 15 38` | LUT 在第 3 个 token 分叉。保留 ROW 作基准，LUT 作为独立候选，不能静默替换 |
| `needle_forward_test` 小模型 | **37 项中 1 项失败**，5 个位置 argmax 均相同，但逐元素 logits 不通过 | 先修参考口径，再迁移 C 测试，不能放宽容差 |

**失败定位。** 小模型的 golden 由 `NeedleRef` 默认关闭 KV 量化生成，C 按归档逐头量化 K/V 到 INT8。对原始 5×128 个 logits 独立比对，C 相对 `kv_quant=False` 最大绝对差 `8.08e-2`，相对 `kv_quant=True` 为 `5.76e-6`；旧 golden 与关闭 KV 时相差 `<5e-8`。例如索引 194 分别是 `0.001555`（旧参考）、`0.071248`（KV8 参考）、`0.071249`（C）。应保留两套明确标记的参考，按运行策略选择，并给 KV 开关加负例。原测试本次仍为失败，这不是对官方引擎的等价性证明。

**复测入口**（仅用于恢复旧源码和样本后的隔离副本，不是当前 `main` 已提供的命令）：

```sh
python -m unittest discover -s tests -p 'test_needle_c*.py' -v
make -C project -j4 TARGET=host MAIN=tests/cq_matmul_test OPT=ref BUILD=build/cq run-host
make -C project -j4 TARGET=host MAIN=tests/needle_cact_parse_test BUILD=build/needle NEEDLE_CACT="$PWD/data/needle/needle3.cact" run-host
make -C project -j4 TARGET=host MAIN=needle BUILD=build/needle NEEDLE_CACT="$PWD/data/needle/needle3.cact" needle.elf
./project/needle.elf --tokens 2,10,20,30,40 --max-new 5
make -C project -j4 TARGET=host MAIN=tests/needle_forward_test BUILD=build/tiny NEEDLE_CACT=tests/data/needle_tiny.cact run-host
```

LUT 对照在另一份源码副本下构建 `MAIN=needle BUILD=build/mico EXTRA_CFLAGS=-DNEEDLE_CQ_MICO`，其他参数相同。不能只换 `BUILD` 后并发链接同名 ELF。没有重跑旧笔记里的整套任务、官方 4.x 引擎、Spike 或板端实验。

复测指纹（SHA-256 前 16 位，仅供辨认现场）：`needle3.cact` 为 `c9d915eca282ed42`，`needle.c` 为 `722155bd44f9ad50`，`cq_matmul.c` 为 `9da27de49e7f6481`，`needle_tiny.cact` 为 `3d8574e4e63c10bb`。正式锁文件一律校验完整 SHA-256。

## 3. 上游契约：同引擎、同容器，不同模型尾部

[旧 Needle 仓库已迁移](https://github.com/cactus-compute/needle)。本版核对的是 [Cactus 源码快照 `6712734`](https://github.com/cactus-compute/cactus/tree/6712734e596a82a10ce8ad83624bbae5b4966308)，不是旧 `cactus-engine`、`cactus-needle` 或 Needle 2。按 [包元数据](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/pyproject.toml) 和 [下载器](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/cactus/agent/fetch.py) 分开锁定 Python 包 `cactus-compute==4.4.0`、[引擎 4.2.2](https://huggingface.co/Cactus-Compute/cactus/tree/7a7cdaecce37d83bea9060a1b8be81daba02c00c/releases/4.2.2) 及三个模型。旧脚本从 `needle3/main/linux-x86_64` 取 `needle` 的约定不再是新入口。

下表使用固定模型 revision。Needle 为本机整文件，另两项只通过 HTTP Range 读取前 64 KiB 和指定 manifest；文件长度来自 `Content-Range`，没有下载整份 Whistle/Mirage，未验证它们的完整 SHA 或推理。位置均从 0 开始。

| 权重版本 | 字节 / 记录 | 解码层 × 宽度 | CQ2 / CQ4 张量数 | 当前发布版的识别证据 |
| --- | ---: | --- | --- | --- |
| [Needle 3 · d6c7d6a](https://huggingface.co/Cactus-Compute/needle3/tree/d6c7d6a2e9655505e0f8e23339356dd1705900eb) | 35,335,380 / 581 | 20 × 768 | 115 / 7 | #573：FP16[1]，值 2，置信度头 |
| [Whistle · 88cb00e](https://huggingface.co/Cactus-Compute/whistle/tree/88cb00eeb8928ddbcd410b491584f938ba030b07) | 16,919,407 / 681 | 8 × 512 | 145 / 7 | #237：FP32[13]，开头 3246、1；#679 为 257×80 mel 矩阵 |
| [Mirage · 76c1e9e](https://huggingface.co/Cactus-Compute/mirage/tree/76c1e9e53381aca8fc3843c636216c96ff220122) | 21,611,043 / 806 | 8 × 512 | 159 / 4 | #237：FP32[36]，开头 4721、8192、512；这是该版本实测特征，不是跨版本承诺 |

三个文件都是 `0x05E12A84`，196 B 小端头、28 个 FP32 码本值、44 B/项的无名目录、64 B 对齐、末尾 RAW tokenizer；本批 CQ 分组为 128。**文件名、tag、层数甚至第 237 项的位置都不足以分辨模型。** 两个非文本模型的原始 `out_vocab` 字段都是 0，读取时要区分原始值与推导值，否则无损写回会改头部。

- [上游导出逻辑](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/cactus/model/export.py) 在共享解码器后选择性写头和扩展。旧 `MiCoCact.CactArchive._count_heads()` 从末尾倒推 `6 × 头数`，`tensor_names()` 必加 `heads.manifest`；这两处必须拆开。[文本 LoRA 构建](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/cactus/model/build.py) 还可能移除置信度头，`confidence=None` 不是 0。
- 从几何信息正向遍历 embedding、解码块、mHC、置换、Engram、final norm；再按 dtype、shape、标识、版本和剩余记录验证对应尾部。当前文件的数量和序号只用于回归断言，不作通用分派条件。未知尾部可只读列目录，拒绝推理、切片和改写；错误报告位置与期望形状。
- CQ 保存的是旋转空间里的码本索引和每组 FP16 范数。`ROW` 逐行还原权重，在原始空间量化激活；当前 `MICO` 路径对旋转后的激活分组量化，再查表。即使都是 A8，舍入位置也不同。这是要单独比较的数值策略，不是普通的编译优化开关。
- 三个发布包的文件长度合计 **73,865,830 B**。这不是 RAM 估计。要分别测常驻、按需切换、逐段释放三种方式；同一个引擎不代表权重或工作区可共享。

## 4. 实现边界

建议在本仓库新建普通包 `mico_cactus/`，不再增加 Git 子模块，也不命名为 `cactus` 遮蔽上游。以下均为拟议接口。

```text
固定版本清单 + 本地缓存 ── inspect / verify ── 输入用例与任务评分
                                   │
              ┌────────────────────┴────────────────────┐
        official：Cactus 4 SDK                  native：MiCo 可控模型
        原始任务输出、实测指标              .cact ↔ PyTorch ↔ CQ 策略
              │                                        │
              └────────── 同样本对照报告 ──────── host C → RVV / SoC
```

| 模块 | 职责 | 明确不做 |
| --- | --- | --- |
| `artifacts.py` + 版本清单 | 记录包、引擎 manifest、平台、模型 revision、文件 SHA-256、许可证与派生关系；显式 `fetch`、`verify`，已有缓存只读复用 | import 时联网、用 `main` 漂移下载、提交权重/二进制/用户数据 |
| `official.py` | 按需导入 `cactus`，实现 `complete/extract/embed`、`transcribe`、`describe` 等能力；按模型和会话复位，记录原始字段与耗时 | SDK 对象伪装成 `MiCoModel`、暴露不存在的 logits、默认调用 `run()` 执行工具 |
| `archive.py`、`schemas/`、`cq.py` | 复用旧 `MiCoCact.py`、`MiCoCQ.py`；物理记录、各族语义、数值编码分开。先验证目录边界、溢出、重叠、组长、dtype/字节数、tokenizer，再分配 | 把 CQ2/CQ4 当 MiCo 均匀 INT2/INT4，或把 `bits=5` 当普通五位权重 |
| `models/Needle.py`，后续 `Whistle.py`、`Mirage.py` | 沿用 `MiCoModel` 和旧模型权重映射；按需抽出 SAN 解码块、ZCRMSNorm、RoPE、mHC、Engram 与交叉注意力 | 将语音、视觉硬套 `hf_*` + WikiText，或直接复用 TinyLLaMa 的维度和缓存假设 |
| `policy.py`、`evaluate.py`、`examples/cactus_*.py` | 唯一的张量位宽映射、任务评分、可行性与缓存；给 [MiCoSearcher](../searchers/MiCoSearcher.py) 提供适配器 | 为了一个模型修改所有搜索器，或用文件体积冒充延迟 |
| MiCo-SW / MiCo-Lib | 前者负责归档加载、分词、解码循环、工作区；后者负责可复用算子和后端。静态子图需要新算子时走 [Registry](REGISTRY_USAGE.md) | 让通用 FX 跟踪动态采样循环，或将官方 `linux-riscv64` 库直接当裸机实现 |

**依赖隔离。** 基础 MiCo 不新增 SDK/JAX 强依赖。参考环境单独锁版本（上游要求 `huggingface_hub>=1.0`、Pydantic 2、Pillow）；先和现有 Transformers 做依赖解算，冲突则由独立 Python 进程通过 JSONL 交换请求/结果和数组路径。训练工具另用 `[train]`；本地推理不需 JAX。官方 [Python API](https://cactuscompute.com/blog/needle-python-docs) 共享引擎并串行化调用，首版单进程串行，独立实验进程隔离，不并发切换模型。原生 SDK 桥接以固定版本 [C 头文件](https://huggingface.co/Cactus-Compute/cactus/blob/7a7cdaecce37d83bea9060a1b8be81daba02c00c/releases/4.2.2/linux-x86_64/cactus.h) 为准。

**运行约定。** 只在显式准备资源时联网。评测设 `CACTUS_TELEMETRY=0`、`HF_HUB_OFFLINE=1`，通过 `CACTUS_LIB_PATH` 和 `CACTUS_{NEEDLE,WHISTLE,MIRAGE}_WEIGHTS` 指向已校验文件；环境变量覆盖也要自行验哈希。缺资源时报出需要的 revision 和路径。用例不上传，不启用平台训练、自动数据生成或云回退。代码、模型、二进制和样本分别登记许可与再分发要求。

## 5. 交付顺序与验收

### P0 · 恢复可复现基线（第一批变更）

1. 在三个仓库按 §2 的边界恢复源码和夹具生成器。先迁移 38 项 Python 测试，留出不带真实权重也可跑的合成样本。保留旧接口兼容入口，按需迁移，不默认改 [MiCoModel](../MiCoModel.py)、[MiCoQLayers](../MiCoQLayers.py) 或模型包全局导入。
2. 修正 KV-off / KV8 两套参考与日志，逐层比较激活、KV、logits，增加 `qk_dim=48 ≠ v_dim=64`、非对称 Monarch 因子、越组尾部、零输入和跨窗口样本。保留 LUT 差异记录，不能把它重写成基准答案。
3. 为归档和官方引擎建立锁文件，使用旧资源指纹识别本地可复用文件。把 `project/tests/data/needle/` 的旧用例与输出分开；旧输出只作历史对照，新版须重新采集。

**通过条件**：干净检出可以重建上述源文件；38 项不回退；导出 SHA 不变；C 算子、解析、前向测试按各自策略通过，原始非 CQ 的 `matmul_regression`、Python 权重量化及 CodeGen 回归通过。若子模块暂不可发布，Python 部分独立合入，P0 的 C 项保持未完成。

### P1 · 三模型官方参考 + 只读检查（可与 P0 的 C 部分并行）

| 模型 | 最小调用 | 第一批样本和对照指标 |
| --- | --- | --- |
| Needle 3 | `Cactus(tools=..., auto_date=False).complete(...)`、`extract`、文本 `embed` | 单/多调用、否定、缺参、枚举、长上下文；接入上游 `cactus.environments.smart_home.TEST_CASES`，其余五套留作扩展。比较调用顺序、名称、参数、拒答、被抑制调用和校验标志 |
| Whistle | `Whistle().embed(pcm)`、`transcribe(..., word_timestamps=True)` | 16 kHz 单声道，静音、短语、第二语言、强制语言、关键词、30 秒边界；检查帧数、语言、文本、时间戳单调性及实时率 |
| Mirage | `Mirage().describe(...)`、`.extract(...)` | 同一物体的横竖图、文字、空场景、遮挡和多实例；验证场景/对象/文本/表单结构、0–1000 坐标、引用关系、可选 mask |

固定样本哈希、线程、模型、工具集合、语言和预处理，隔离会话，重复运行两轮；把动态时间字段与语义字段分开。第一版增加一个**不执行工具**的端到端例子：Whistle 将语音转为指令，Mirage 将画面压缩为限定字段，Needle 仅提出调用；分别替换为人工转写或标注字段，定位错误来自哪一段。视觉文字只能作数据，不能成为系统指令或执行权限。

**通过条件**：三份完整归档校验通过，断网可重放；官方适配器与同版本 SDK 直调的规范化字段一致；覆盖校验失败、错误模型、缺失资源、无头文本归档和无法识别的扩展。普通 CI 不装 SDK、不联网，只跑合成样本与导入回归。带资源的集成测试至少跑完 `smart_home` 全套、6 段音频和 6 张图片，缺资源直接失败。这是接口验收，不能当作泛化精度报告。

### P2 · Needle 原生闭环与搜索（首版的核心）

- 以旧 `SimpleAttentionNetwork.from_archive` 和 `MiCoNeedleGen.export_cact` 为起点。将发布归档用于复现；真正比较增位收益时从同一份已校验 `.safetensors` 主权重重新量化，不能把 CQ2 解码后转 CQ4 说成恢复了丢失的信息。缺主权重时只标记为重编码实验。
- 分别验证整包、2/8/20 层和无置信度头变体。切片联动重排全局层、Engram 站点、mHC 行和探针行，索引区和 norm 区独立切。验证 token 化、固定输入 logits、生成和任务输出；覆盖 255/256/257、跨 512、跨 1024 的上下文，明确 `kv_window`、实际缓存容量和滑窗策略。超容要显式拒绝或标注截断。
- 基准 `ROW` 与部署候选 `MICO` 分开打分。用 [LLMEvaluator](../MiCoLLMEval.py) 的 token 一致率、KL 加绝对误差诊断数值；官方对照只比较其公开输出。贪心字符串一致不代表实现了 grammar、校验、置信度或工具调用协议。首版完整工具任务可让官方引擎加载 MiCo 导出的模型评测，原生 C 可独立交付 token 级能力，报告明确写出执行后端。

**通过条件**：用 §6 的方法输出至少一个满足预算、可重加载且实测过的方案，或给出无可行解及最小实际字节数。提交对照表、配置、复现命令、失败样本 ID；不以“优于基准”作为事先假定。

### P3 · Whistle 原生移植，先对齐编码器

按 [Porting Whistle](https://cactuscompute.com/blog/porting-whistle) 从 tokenizer 和音频前端开始：320 点分块增益、居中零填充、400 点对称 Hann、512 点 FFT、160 点 hop、归档自带 mel 矩阵和逐通道归一化。先比较中间特征，再做卷积下采样、双向编码器、带交叉注意力的解码器。不要复用 KWS 的预处理默认值。

**通过条件**：与同版本 `embed` 输出逐条比对，帧数一致、每帧 512 维，整段余弦目标 `>0.999`，另报逐帧最差值及幅值误差；门槛参考上游旧引擎结果，先用固定版本校准。对人工转写统计 WER/CER、语言准确率和静音误报。先离线解码，再补 beam、偏词、时间戳、长音频和流式。深度搜索只动解码器，不误删编码层。

### P4 · Mirage 原生移植，先保住检测和结构

对照 [模型实现](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/cactus/model/mirage.py) 和 [架构说明](https://cactuscompute.com/blog/mirage)，依次核对方向校正、RGB、512 画布与有效区域、卷积 stem、HConvGLU、二维位置编码、视觉记忆、检测/区域槽、交叉注意力解码。不能当成普通 ViT 分类。OCR 和 mask 各有单独的验收项。

[官方 Mirage 微调构建](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/cactus/model/mirage_finetune.py) 复制发布包，只覆盖匹配的解码器和交叉注意力张量。先遵守这个边界：只改已知且布局兼容的记录，其他内容逐字节保留；不宣称已支持整包重排、改变视觉尾部位宽或任意深度切片。

**通过条件**：像素预处理可重放，框变换有逆映射，结构化结果通过 schema 和引用完整性检查；逐项报告表单精确匹配、检测 IoU/F1、OCR CER、mask IoU 和峰值内存。未实现的头明确标为不支持，不拿 SDK 的后处理结果冒充原生结果。

### P5 · 部署、微调与生态扩展

- **硬件**：host 先测 ROW、LUT、Engram gather、FWHT、KV 和归一化；记录编译器、ISA、栈、arena、权重常驻量和访存。确认子模块具备目标文件后，RVV/Spike 先跑 `MAIN=tests/cq_matmul_test TARGET=rvv OPT=ref`，再跑 tiny 和整网。Vexii SoC 分开报告链接、仿真、真机，不用“能编译”代替“已跑通”。没有实测样本前不拿现有均匀整数代理预测 CQ 延迟。
- **训练**：先接上游本地 LoRA 的 `finetune → build → verify → eval`，记录 base、adapter、深度、量化和工具版本；再按需求做 PyTorch QAT。LoRA 导出不默认继承基座置信度。可选训练依赖不进入推理环境。
- **扩展**：将其他官方工具环境、麦克风流式输入、嵌入检索、移动端/WASM 打包逐项加入能力表。托管平台、付费数据生成、MLX 大模型 CQ、旧版通用推理 SDK 均是独立适配项，不作为这三个模型的前置依赖。

## 6. 怎样把搜索真正接进 MiCo

1. **统一策略。** 旧 `needle_search.py` 实测 28 个控制项、122 个 CQ 记录、171 个量化层；`embedding` 只在归档映射里出现。Engram 表和探针也不都是 `nn.Linear`。以“物理张量 ID → 一组逻辑参数 → 允许的策略”为单一来源。每个控制项都要有扰动测试，证明估算、实际字节和对应计算路径同时生效；绑权重只计一次。未覆盖项冻结并说明原因。
2. **先筛出可执行的配置。** 外层枚举合法深度，内层只优化该深度有意义的权重组。初始固定 A8/KV8、组长 128，先试 CQ2/CQ4；CQ3 需逐后端验证写回、加载、内核和结果后才开放。编码位宽、激活缩放粒度、KV 策略、ROW/LUT 是不同的字段。保留原生浮点记录，不把所有卷积强行量化。
3. **适配而非改写。** [MiCoEval](../MiCoEval.py) 默认 `dim=2*n_layers`，`eval_size` 只把各层权重位宽乘以参数量再求和，不适合归档预算。[QSearcher](../searchers/QSearcher.py) 需要 `n_layers/dim`，`MiCoSearcher` 调用 `set_eval/set_constraint/eval/constr`。先实现 `CactusEvaluator`，直接传入控制项向量，设 `feature_en=False, dim_trans=None`，以免按 W/A 对半拆分或强制展开为 `2N`。初始样本也需单独检查预算；最终从含初始化样本的可行集重选并实测。先跑固定种子、5–10 次小搜索，和随机、贪心对照。
4. **精确算字节。** 对当前 CQ2/3/4，`Kp=ceil(K/128)*128`，矩阵占 `O*(Kp*bits/8 + 2*Kp/128)` 字节。由头、码本、目录开始，逐条对齐起点再加记录长度，包括浮点记录和 RAW；不要额外对齐文件末尾。旧 `cq_size_report` 的 35,197,436 B 是张量负载；还要加 109,140 B tokenizer 和 28,804 B 元数据及填充才是文件长度。每次写回断言估算值等于 `stat` 字节数。
5. **按任务筛选。** 上游输出一致率与人工标签质量分栏。工具调用以完整参数匹配、误执行倾向和拒答为主，ASR 看 WER，视觉看指定字段/框；搜索器最大化时 WER 等改为负值。校准集只用于搜索；先冻结独立留出集，再用它复测入围者。固定预热次数、线程和输入长度，分开报告冷启动、稳态 p50/p95、首 token、每秒 token、音频实时率、峰值 RSS 和裸机内存预算。没有设备实测的列留空。
6. **输出可复现。** 每条结果至少含 `family, backend, task, source_sha, engine_revision, policy, fixture_hash, preprocess, seed, target, build_flags, metrics, status`；以这些输入、代码版本和评分版本隔离缓存。`output/json/` 保存逐样本结果和 Pareto 表，归档在忽略目录按哈希存放。只在同一任务、精度口径和硬件上比较优劣。

## 7. 首轮交付清单

- [ ] **PR 1：基线与清单。** 恢复 Python 读写和测试、锁定四个独立资源、加入 `inspect` 与负例；同步在两个子仓库恢复 C 测试及匹配的 KV8 参考。
- [ ] **PR 2：三模态官方参考。** 加入 `fetch/verify` 与离线评测入口，输出三份可重放基线及一个无副作用的组合示例。官方路径不依赖 C 子模块。
- [ ] **PR 3：Needle 策略与部署。** 恢复模型和导出、接入精确体积约束及任务评分，复测 16/32 MiB；在子模块指针可复现后接入 host C 对照。
- [ ] **随后独立评审。** Whistle 编码器 → 语音解码 → Mirage 编码器和检测 → 视觉解码与各头；优先优化实测最耗时或最占内存的环节。

建议首轮评审只决定两件事：实际部署更受 **Flash 还是 SRAM** 限制，以及主任务是 **工具调用、语音转工具，还是图像结构化提取**。在没有板端预算前，先按上述 host 和文件预算推进，不把它写成硬件承诺。
