# MiCo × Cactus 4：本地使用与实验

从 MiCo-python 根目录运行。**已有 `mico_env` 可以直接做归档检查、PyTorch 推理、CQ 搜索和 C 测试**。官方评分另用一个 Python 环境，避免覆盖 MiCo 使用的 Transformers / `huggingface_hub` 版本。本文记录已实现的部分，[接入计划](CACTUS_INTEGRATION_PLAN.md) 还列出了后续目标。

| 模型 | 官方离线引擎 | MiCo 原生能力 |
| --- | --- | --- |
| Needle 3 | 工具提议、结构化提取、文本嵌入 | NumPy 参考、PyTorch、深度切片、CQ 导出与搜索、C token 推理 |
| Whistle | 语音转写、词时间戳、音频嵌入 | PyTorch / C 音频前端、编码器、交叉注意力、贪心转写、CQ 搜索与导出 |
| Mirage | 结构描述、字段提取 | PyTorch / C 视觉主干、检测/文字框、带区域引用的紧凑描述、CQ 搜索与导出；实例掩码和 CTC OCR 仅 PyTorch |

**裸机部署**：见 [VexiiRiscv MiCo：准备输入、链接、内存检查、指令级和 RTL 验证](CACTUS_VEXII.md)和 [MiCoSoc VPU CFU 与 SIMD 对照](CACTUS_CFU.md)。三族共用一个 C 入口，每个 ELF 嵌入一个模型和一份输入。硬件要求是带 FPU 和匹配指令扩展的 RV32 核及足够的 RAM；VPU CFU 不是 BitNet CFU。

**没有任务标签？** 见 [三模态无标签 MPQ 搜索](CACTUS_MPQ.md)：用主权重生成 CQ2/CQ4 候选，按教师 token KL 或音频/图像特征余弦距离搜索，不依赖官方 SDK。其他 MiCo 模型可直接使用 [通用 MiCoEval 目标](MPQ_DISTILL.md)。下文第 4 节保留有标签的 `smart_home` 基线。

## 1. 准备一次，离线复用

当前官方后端固定 **Linux x86-64 / glibc**。在独立环境中安装 [SDK 4.4.0](https://github.com/cactus-compute/cactus/tree/6712734e596a82a10ce8ad83624bbae5b4966308)，不用 JAX。已准备好该环境和缓存时可直接从 `SDK=...` 和 `verify` 开始。

```sh
conda activate mico_env
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m venv data/cactus/venv
SDK=data/cactus/venv/bin/python
"$SDK" -m pip install -r requirements-cactus.txt
python -m mico_cactus fetch all
export HF_HUB_OFFLINE=1 CACTUS_TELEMETRY=0
python -m mico_cactus verify all
python -m mico_cactus inspect data/needle/needle3.cact
python -m mico_cactus inspect data/cactus/whistle.cact
python -m mico_cactus inspect data/cactus/mirage.cact
```

只有 `fetch` 联网。也可只取 `needle3`、`whistle`、`mirage` 或 `engine`。`all` 不包含可选的 `needle3-master`、`whistle-master` 和 `mirage-master`，须单独获取。`--cache DIR` 放在子命令**之前**，自定义目录内放三份 `.cact` 和 `libcactus.so`；按上游目录布局，前两个主权重放在 `checkpoints/` 下，`mirage.safetensors` 放在缓存根目录。默认 Needle 路径与原生测试和 C 项目共用。未校验的下载不进入缓存；若已有文件损坏，先另存排查，工具不会静默覆盖。不要提交权重、SDK、ELF 或生成的测试数据。

[资源清单](../mico_cactus/artifacts.py) 固定模型 revision、长度和 SHA-256；引擎按 [4.2.2 manifest](https://huggingface.co/Cactus-Compute/cactus/blob/7a7cdaecce37d83bea9060a1b8be81daba02c00c/releases/4.2.2/manifest.json) 校验 wheel，再校验解出的动态库。[上游下载器](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/cactus/agent/fetch.py) 是版本依据。上游代码、引擎与基座权重标为 Apache-2.0，再分发时分别核对许可证和声明。`inspect` 是结构检查，不是来源认证；自定义归档必须来自可信来源。

## 2. 三模态 API 与示例

请求可用 `--json`、`--input request.json` 或标准输入；输出为 JSON。每次 CLI 调用独立进程，官方引擎在进程内共享状态。`complete` **只返回提议，不执行工具**。`elapsed_ms` 含首次导入与加载，并非纯内核延迟。

```sh
"$SDK" -m mico_cactus run needle3 complete --json '{"text":"Turn on the kitchen lights.","tools":[{"name":"set_lights","description":"Set lights in a room.","parameters":{"type":"object","properties":{"room":{"type":"string"},"on":{"type":"boolean"}},"required":["room","on"]}}]}'
"$SDK" -m mico_cactus run whistle transcribe --json '{"audio":"clip.wav","options":{"language":"en","word_timestamps":true}}'
"$SDK" -m mico_cactus run mirage extract --json '{"image":"photo.png","schema":{"color":{"enum":["red","green","blue"]}}}'
"$SDK" -m mico_cactus smart-home
```

另有 `needle3 extract`（`text` 与命名工具 `schema`）、`needle3 embed`（`text`）、`whistle embed`（`audio`，按 512 维/帧返回扁平数组）、`mirage describe`（`image`）。推荐单声道 16 kHz WAV；图像使用本地文件。`run` 和 `smart-home` 可用 `--archive PATH --sha256 DIGEST` 载入自己导出的归档；校验家族、物理布局和 RAW 分词表后才传给引擎。SHA 不能让不可信的输入变安全。详见[上游 API](https://cactuscompute.com/blog/needle-python-docs)。

不需私有样本的端到端验收（另需带 `flite` 的 FFmpeg 和 Pillow）：

```sh
python examples/cactus_smoke.py --sdk-python "$SDK"
```

该命令会复跑官方 `smart_home` 的 32 个输入，合成 5 段英语和 1 段静音，再绘制 6 张几何图。示例将第一段转写和限定颜色选项组成开灯请求，校验提议为 `set_lights(room="kitchen", on=true, color="red")`。这验证接口与数据流，不是 ASR 或视觉基准。未提供资源时直接报错，不会以跳过冒充通过。

## 3. 原生 PyTorch 推理

### Mirage

```sh
python examples/cactus_calibration.py output/vision-demo --images  # 需要 Pillow >= 10.1，目录须为新目录
python -m mico_cactus mirage describe output/vision-demo/calibration-0.png --language en
python -m mico_cactus mirage detect output/vision-demo/calibration-0.png --masks
python -m mico_cactus mirage ocr output/vision-demo/calibration-5.png
python -m mico_cactus mirage embed output/vision-demo/holdout-0.png
```

四个子命令都接受 `--archive PATH` 指向自己生成的可信归档。输入由 Pillow 解码并应用 EXIF 朝向。图像左上对齐到 512×512，右侧/底部填充 128；有效宽高按 32 像素的 patch 对齐。`image_size`、`extent` 分别为原图和有效画布的 `[高,宽]`。参考[官方视觉结构](https://cactuscompute.com/blog/structured-perception)与[固定版本的模型代码](https://github.com/cactus-compute/cactus/blob/6712734e596a82a10ce8ad83624bbae5b4966308/cactus/model/mirage.py)。

- `embed`：16 个卷积块、12 个二维 RoPE 注意力块和跨层特征融合后，取去掉寄存器和填充的 `[有效网格数,512]`，按行排列，未加解码器 PE。可用 `MirageEncoder.from_archive(a).eval()(*load_image(path))` 直接取 Tensor。
- `detect`：保留两个类别的局部峰值，阈值 0.3，至多 64 个物体和 32 个文字区域。`objects` / `regions` 是**候选列表**，不是 SDK 语义筛选后的列表；`bbox` 为原图横纵轴各自归一化至 0..1000 的 `[左,上,右,下]`。`score` 是检测分数，不是文字或名称的置信度。加 `--masks` 可取[实例掩码](https://cactuscompute.com/blog/instance-segmentation)，按原图尺寸逐个产生二值图。`mask.size` 为 `[高,宽]`，`counts` 是从背景开始的列主序游程长度，首像素为前景时首项为 0。
- `ocr`：按原图整数框裁剪文字区域，返回 `regions[].string`。独立的 [CTC 读头](https://cactuscompute.com/blog/ocr-decoding) 使用 306 个拉丁字符及符号和空白类。缩到高 48，按宽 320、步长 224 做重叠窗口，拼接有效帧后才合并重复字符。退化框为空串，超长条带（缩放后宽度 > 65,536）报错。这是本地资源限制。可用 `MirageReader.from_archive(a).eval().read(rgb, bbox)` 单测给定框。
- `describe`：生成 `description`，同时返回两类候选和 OCR，可选 `--masks`。`S`、`E`、`T`、`R`、`V` 分别标识场景、实体、文字、关系、事件。`<det:0>` 指 `objects[0]`，`<reg:0>` 指 `regions[0]`。OCR 和掩码不是语言解码器的输入。默认 `--max-new 256` 包括正文前的模型标记及 EOS，输出移除前置推理段；如果预算在此段耗尽，正文为空且 `truncated=true`。建议先使用 `en`。归档有 `en/es/fr/pt/de/it/nl/pl/ru/ar/zh` 11 种标签，不保证模型会遵循标签，尤其中文未作质量验证。**原生输出不是 SDK 的完整 JSON 协议**；需要表单约束、`extract`、多边形或官方过滤规则时仍用 `run mirage`。

**数值范围**：视觉主干、掩码和 OCR 使用反量化后的 FP32 运算，只有解码器模拟 A8/KV8。没有宣称与整数引擎逐元素一致。实测发布包在 12 张示例合成图上，SDK 输出的 14 个物体都能一对一匹配到原生候选（逐框最大坐标差 1/1000），原生另有 3 个候选。匹配掩码的原图平均 IoU 为 0.99947。两张 scikit-learn 自带照片 `china.jpg` 和 `flower.jpg` 上 19 个 SDK 物体也都能匹配，另有 5 个原生候选，平均掩码 IoU 为 0.99923。按 SDK 顺序选择同类剩余候选中坐标最大绝对差最小的一项，差超过 5/1000 不算匹配。12 张合成图的首个生成实体名与 SDK 首个物体名有 11/12 相同；照片 `china.jpg` 在 256 token 处截断。

使用 **SDK 提供的整数文字框** 单独复核读头时，38 张合成图共 245 个区域的字符串都与 SDK 相同（含 50 个跨窗区域）。**整链结果不同**：上述 12 张图的 7 个 SDK 文字框中，原生候选匹配到 6 个，对应字符串均一致；漏掉了 `OPEN`，而 `HELLO` 两边都只识别了 `O`。这些数字衡量实现一致性，不是真实 OCR、分割或描述准确率。

### Whistle

```sh
python -m mico_cactus whistle transcribe clip.wav
python -m mico_cactus whistle transcribe clip.wav --language en --max-new 80
python -m mico_cactus whistle embed clip.wav
```

输入为 16 kHz 单声道 PCM16 WAV，非空且不超过 30 秒。`--archive` 可载入可信的本地搜索产物。`embed` 返回按帧展开的浮点列表；Python 中可直接取 `[帧数, 512]`：

```python
import torch
from MiCoCact import WhistleArchive
from mico_cactus.audio import load_pcm
from models.Whistle import WhistleEncoder
from models.WhistleDecoder import WhistleDecoder

a = WhistleArchive('data/cactus/whistle.cact')
encoder = WhistleEncoder.from_archive(a).eval()
decoder = WhistleDecoder.from_archive(a).eval()
with torch.inference_mode():
    memory = encoder(load_pcm('clip.wav'))  # 尚未加位置编码
    ids = decoder.generate(memory)          # 语言标记、文本、可选 EOS；不含 BOS
print(decoder.languages[ids[0] - decoder.text], decoder.tokenizer.decode(ids[1:]))
```

前端用完整 320 点分块计算增益，居中补零、400 点对称 Hann、512 点 FFT、160 点步长、归档 mel 矩阵，逐通道做样本标准差归一化。编码器在三次下采样后做双向注意力，输出未加 PE 的帧；解码器加门控位置编码后预计算跨注意力 K/V，自注意力重算完整前缀。支持自动选语言或指定 `en/de/fr/es/it/nl/pl`。CLI 对全零 PCM 直接返回空文本，底层贪心模型本身可能对静音生成文字。不是完整 VAD，也没有复现 SDK 的 beam、偏词、时间戳或流式推理。

对照 [Porting Whistle](https://cactuscompute.com/blog/porting-whistle) 和本地引擎 4.2.2：6 条 `flite:slt` 合成英语的整段嵌入余弦 0.999534–0.999643，最差帧 0.999050；30 秒重复语音 375 帧，整段 0.999664。并非逐元素相等：2 秒 440 Hz 恒幅单音仅 0.947685，直流 0.976743。保留稳定的 PyTorch SiLU，没有为特定波形硬编码引擎行为。

### Needle 3

在已准备好本地模型和 SDK 的主机上，运行 `./needle`，输入 `Turn on the kitchen lights.` 后回车。每行是独立请求；输出智能家居工具提议，`[]` 表示没有提议，不会执行设备操作。输入 `/quit` 或按 Ctrl+D 退出。要看 MiCo 原生 C 的原始续写，用 `./needle --raw`（需要 GCC 和 Make，使用 `TARGET=host`、ROW 和 32 个生成 token 的上限，不加工具模板）。Needle 3 是工具调用模型，不是通用聊天模型。

```sh
python -m mico_cactus needle --tokens 2,10,20,30,40 --max-new 5
python -m mico_cactus slice --depth 8 --out output/needle8.cact
python -m mico_cactus needle --archive output/needle8.cact
python MiCoNeedleGen.py --archive data/needle/needle3.cact --bits from-archive --out output/roundtrip.cact
cmp data/needle/needle3.cact output/roundtrip.cact
```

```python
import torch
from MiCoCact import CactArchive
from models.Needle import SimpleAttentionNetwork
from mico_cactus.policy import NeedlePolicy

archive = CactArchive('data/needle/needle3.cact')
policy = NeedlePolicy(archive)
assert policy.size(policy.source) == archive.size
model = SimpleAttentionNetwork.from_archive(archive, device='cpu').eval()
with torch.inference_mode():
    logits = model(torch.tensor([[2, 10, 20, 30, 40]]), quant=True, kv_quant=True)
print(logits[0, -1].argmax().item())  # 455
```

`quant=True` 是 A8；`kv_quant=True` 单独打开逐头 KV8。PyTorch 重新计算完整前缀，不能用它代表有限 KV 缓存的峰值或跨窗口行为。CQ 码本与 MiCo 的均匀 INT 量化不同，不要对 CQ 权重直接套用 `set_qscheme`。`CactIndex` 只读目录；只有 `CactArchive` 支持原生文本映射。无置信度头的文本包可在 Python 中加载，调用置信度接口会明确报错。

## 4. 用真实任务搜索，而不是用位宽当分数

```sh
mkdir -p output/json
python -m mico_cactus search --depth 8 --budget-bytes 16777216 \
  --sdk-python "$SDK" --seed 1 --inits 3 --iterations 5 \
  --out output/needle8-search.cact > output/json/needle8-search.json
```

固定深度后，`NeedlePolicy` 将控制项映射到物理 CQ 张量；总字节包括目录、填充、FP16 范数和分词表。MiCoSearcher 在可行候选池中用 RF/UCB 选点。每次从同一份切片导出，逐项核对实际位宽，再让新进程里的官方引擎加载并评分。最终在含初始点的全部已测方案中选最高分，同分选小文件，重新导出比对 SHA 后才评测留出集。`slice` 和 `search` 不覆盖已有输出。报告保存候选向量、误差样本 ID、文件哈希和结果。

**口径**：对 `cactus.environments.smart_home.TEST_CASES` 的原始 `function_calls` 严格匹配顺序、工具名和参数，未套用官方示例的排序、大小写归一化或校验后过滤。截断一律记错，包括预期拒答的情况。索引从 0 起，`i % 4 == 3` 的 8 条留出，其余 24 条用于选点。每个深度单独搜索，不用留出集选择深度。此处是**发布版 CQ 权重的重编码**，不能以 CQ2 转 CQ4 代替主权重重新量化。

### 2026-12-28 首轮记录（Linux x86-64，seed=1）

| 预算 | 层数 | 实测候选 | 该深度胜出文件 / B | 校准匹配 | 留出匹配 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 MiB | 4 | 8 | 9,762,644 | 12/24 | 3/8 |
| 16 MiB | 8 | 8 | 14,427,028 | 18/24 | 5/8 |
| 32 MiB | 16 | 8 | 32,239,188 | 20/24 | 7/8 |
| 32 MiB | 20 | 2 | 33,376,212 | 19/24 | 8/8 |

完整发布包 35,335,380 B，严格匹配 **27/32**，其中 4 条标记为关键的样本未通过。16 层混合方案将切片后的 `block01/02/07`、`engram0` 设为 CQ4，其余 CQ2；8、20 层胜出方案均为 CQ2。20 层在 32 MiB 下只有两个可行配置，直接比较初始点即可。4 层在留出集上发生两次截断。样本很少，不能据此宣称模型精度提升，尤其不能据此自动执行真实设备操作。

## 5. Host C 与回归

```sh
python -m pytest -q tests/test_needle_*.py tests/test_cactus_*.py tests/test_whistle_*.py tests/test_mirage_*.py tests/test_mico_distill.py
python examples/needle_gen_cq_golden.py
python examples/needle_make_fixture.py
python examples/needle_make_fixture.py --windowed
make -C project -j4 TARGET=host MAIN=tests/cq_matmul_test BUILD=build/cq OPT=ref run-host
make -C project -j4 TARGET=host MAIN=tests/needle_forward_test BUILD=build/tiny run-host
make -C project -j4 TARGET=host MAIN=needle BUILD=build/needle NEEDLE_CACT="$PWD/data/needle/needle3.cact" needle.elf
./project/needle.elf --tokens 2,10,20,30,40 --max-new 5
```

默认 ROW 路径输出 `455 8110 624 1770 511`。改 `NEEDLE_CACT` 可以嵌入搜索产物；本轮四份产物的上述 5 个 token 均分别与对应 PyTorch 模型一致。覆盖范围是带置信度头的 CQ2/CQ4 文本归档，C 端跳过探针计算，未实现官方工具语法约束。`-DNEEDLE_CQ_MICO` 使用旋转后分组 A8，发布模型第 3 个 token 会分叉，不是等价优化。完整 KV8 正例、KV-off 负例和交叉窗口测试见 [MiCo-SW 复现说明](../project/NEEDLE.md)。扩展 Spike 的 RV32 功能验证见上方裸机部署说明，未验证 RVV、板端性能、训练或 LoRA。

父仓库和两个嵌套子仓库分别保存代码；异机使用前须先让对应的 MiCo-Lib、MiCo-SW 提交可访问，再发布父仓库指针。不要在有未保存实验的工作树里强制更新子模块。
