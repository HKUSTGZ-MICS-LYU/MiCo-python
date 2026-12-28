# 无标签 MPQ 搜索：Needle 3 和 Whistle

目标是**在给定归档字节预算下，尽量保持教师模型的行为**。这里只用自蒸馏信号给 MiCoSearcher 打分，不反向传播、不改训练权重、不需要原训练集。仍需有代表性的输入；教师犯错时，学生完全复现也会错。保留原来的 [有标签评分](CACTUS.md#4-用真实任务搜索而不是用位宽当分数) 作独立检查。

## 一次离线小实验

在 MiCo-python 根目录运行。`mico_env` 需要 PyTorch、NumPy、MiCoSearcher 依赖和 `safetensors`，不需要 JAX、Cactus 引擎或 SDK。联网准备阶段只取要用的模型。可选主权重分别是 [Needle 3 FP16](https://huggingface.co/Cactus-Compute/needle3/tree/d6c7d6a2e9655505e0f8e23339356dd1705900eb/checkpoints) 和 [Whistle FP32](https://huggingface.co/Cactus-Compute/whistle/tree/88cb00eeb8928ddbcd410b491584f938ba030b07/checkpoints)，单独校验版本、长度和 SHA-256。已有缓存可跳过 `fetch`。

```sh
conda activate mico_env
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
for artifact in needle3 needle3-master whistle whistle-master; do
    python -m mico_cactus fetch "$artifact"
done
export HF_HUB_OFFLINE=1 CACTUS_TELEMETRY=0

# 每次换一个新目录；只做文本时可去掉 --audio，不需要 FFmpeg。
D=output/cactus-demo
python examples/cactus_calibration.py "$D/inputs" --audio

# 工具定义和请求作为前缀；只比较教师在回答位置的分布。
python -m mico_cactus search --family needle3 --depth 8 --master --objective kl \
  --calibration "$D/inputs/calibration-tools.jsonl" --holdout "$D/inputs/holdout-tools.jsonl" \
  --max-new 40 --budget-bytes 16777216 --seed 1 --inits 3 --iterations 5 \
  --out "$D/needle8.cact" > "$D/needle8.json"

# 只给 WAV，不给转写。搜索编码器、跨注意力和解码器，共 30 个控制项。
python -m mico_cactus search --family whistle --master --objective kl \
  --calibration "$D/inputs/calibration-audio.jsonl" --holdout "$D/inputs/holdout-audio.jsonl" \
  --budget-bytes 16777216 --seed 1 --inits 3 --iterations 5 \
  --out "$D/whistle.cact" > "$D/whistle.json"
python -m mico_cactus whistle transcribe "$D/inputs/holdout-0.wav" --archive "$D/whistle.cact"
```

语音示例用 FFmpeg 的 `flite`，在 `slt` 和 `kal` 两个声音间轮换。生成器不使用任务标签、官方测试输入或任何真实工具。`--out` 不覆盖文件。JSON 报告给出正向损失、样本数、有效位置数、截断数、候选位宽、哈希和实际字节数。进度写到 stderr。`--holdout` 可省略，不提供时不会把校准分数当留出分数。

## 自己的数据怎么放

UTF-8 JSONL，每行只有一个字段。两种 Needle 输入可混用：

```jsonl
{"text":"<|im_start|>user\nSet a timer for ten minutes.<|im_end|>\n<|im_start|>assistant\n"}
{"tokens":[2,10,20,30,40]}
```

`text` 直接用归档 RAW BPE，不自动补 BOS、EOS、日期或对话模板。用 `tokens` 可以精确指定前缀；不可附带 padding。Whistle 使用独立的清单，WAV 路径相对清单所在目录，格式见[原生推理](CACTUS.md#whistle)：

```jsonl
{"audio":"speech/clip01.wav"}
```

校准与留出按实际 token 序列或解出的 PCM 检查重叠，同一集合内也拒绝重复。仍要自行隔离近重复、说话人和任务模板。每条单独推理，不做批填充；教师目标只在当前搜索进程内缓存。完整分布按 FP64 存储，8192 词表约 64 KiB/位置，长文本请分段并先小规模试跑。

## 选择目标和教师

- **`--objective kl`**：每个有效位置计算 `KL(softmax(teacher/T) || softmax(student/T))`，按词表求和、按所有位置平均，单位为 nat。`--temperature` 默认 1，必须有限且为正，不乘训练用的 T²。报告的 `top1_agreement` 是同一前缀上的全词表 argmax 一致率，不是任务正确率。学生不自行滚动生成，避免第一次分叉以后比较不同前缀。
- **Needle**：默认 `--max-new 0`，比较所有输入位置的下一 token 分布，包括末位。传正数则教师先贪心续写，只评分续写位置，遇 EOS 或 `<|im_end|>` 停；达到上限仍对已生成位置打分并报告 `teacher_truncated`。示例把工具定义与 `<tool_call>` 放进前缀，不执行生成的提议。KL 观察不到置信度探针，故冻结探针，保留绑定的输入/输出 embedding。只有学生做 `--depth` 阶梯切片，教师始终为全深度。
- **Whistle**：KL 用教师从音频生成的语言标记和转写前缀。BOS 后只在语言区选标记，之后从文本区贪心到 EOS 或 `--max-new`（默认 64），打分则比较每个位置的原始全词表分布。每个学生重新编码同一音频，不复用教师音频特征。全零 PCM 在转写入口绕过解码器，故不用于 KL。当前不支持语音切层。
- **`--objective cosine`**：仅 Whistle，按有效帧平均 `1 − cos(teacher, student)`，两者全零为距离 0。只搜索 8 个编码块、编码器 mHC 和 stem，冻结 90 个解码侧 CQ 记录。该模式最小 **16,821,103 B**，超过 16 MiB，不能拿整网 KL 的最小值代替。上例改用 `--objective cosine --teacher master --budget-bytes 18874368`，更换输出路径即可复现 18 MiB 特征实验。
- **`--master` 与 `--teacher` 独立**：前者控制从原浮点矩阵量化学生，否则只是对发布版 CQ 重编码，升位不能恢复信息。后者默认 `release`（发布归档的原生 PyTorch 复现），`master` 需同时传 `--master`。两种教师与学生都用相同 A8/KV8 模拟，不是拿 SDK 返回的文字冒充 logits。两个 checkpoint 都是 QAPT 产物，未量化权重不保证任务更好。Whistle 仅替换 CQ 矩阵，其余浮点记录、mel 和词表保留发布版；Needle 主权重载入全部学习参数。
- **搜索与导出**：对同一物理张量分别准备 CQ2、CQ4，固定记录逐字节保留。主权重用原 L2 范数，旧归档逆编码保留原组范数。MiCoSearcher RF/UCB 最大化负损失，在满足字节预算的初始化及迭代候选中取损失最小者，同分取较小文件。每次写出再加载，核对实际位宽、大小和胜出文件复现哈希；只有选定后才算留出分。文件预算包括对齐、范数和 RAW，不含运行内存、延迟或 teacher 缓存。

## 2026-12-29 本机 CPU 实测

每行 8 条校准、4 条独立输入，`--master --seed 1 --inits 3 --iterations 5`，每行 8 个候选。KL 教师为发布版，T=1；余弦教师为主权重。前缀行使用 `calibration.jsonl` / `holdout.jsonl` 且不续写，工具回答行用上例，16 层改 `--depth 16 --budget-bytes 33554432`。**不同位置、教师或指标的损失不能横向比较。**

| 模型 / 评分位置 | 预算 | 文件 / B | 校准损失 | 留出损失 | 另测任务 |
| --- | ---: | ---: | ---: | ---: | --- |
| Needle 8 / 输入前缀 KL | 16 MiB | 16,456,852 | 0.485420 | 0.533109 | 20/32 |
| Needle 8 / 工具回答 KL | 16 MiB | 16,456,852 | 0.170497 | 0.273578 | 22/32 |
| Needle 16 / 输入前缀 KL | 32 MiB | 33,427,284 | 0.208610 | 0.210927 | 25/32 |
| Needle 16 / 工具回答 KL | 32 MiB | 28,942,164 | 0.036088 | 0.036126 | 25/32 |
| Whistle / 解码 KL | 16 MiB | 16,722,799 | 0.002410 | 0.004490 | 原生整句 2/4 |
| Whistle / 编码余弦距离 | 18 MiB | 18,713,455 | 0.036585 | 0.034538 | 原生整句 0/4 |

**任务复核不参与模型选择。** Needle 的另测任务为官方 SDK 上全部 32 条 `smart_home` 严格工具调用匹配，8/16 层原始切片各为 23/32、25/32。输入前缀实验中把全部候选重新导出，核对 SHA 后逐一测任务；负 KL 与匹配数的 Spearman 相关系数分别为 0.22、−0.46，每组仅 8 点。工具回答实验是后续诊断，沿用同一测试套件，不是新的盲测。建议保留原切片作基准，按行为距离缩小范围后，再用少量真实任务验收。可按以下方式独立测一个已导出的 Needle：

```sh
SDK=data/cactus/venv/bin/python  # 另按 CACTUS.md 配置官方引擎
"$SDK" -m mico_cactus smart-home --archive "$D/needle8.cact" \
  --sha256 "$(sha256sum "$D/needle8.cact" | cut -d' ' -f1)"
```

Whistle 的另测任务为转写与合成句子逐字匹配，不是自然语音 WER。KL 胜出模型保留 CQ4 embedding，其余 CQ2，较发布包少 196,608 B；留出集 34/34 位置与原生发布版教师 top-1 一致，4 条自由转写也都和该教师一致，但两者都只正确转写了 2 条。与官方引擎比，KL 胜出模型同一归档的原生和官方转写有 3/4 相同。余弦实验只说明贴近主权重编码特征，不能证明 ASR 更准。

**数值边界。** 用相同发布位宽从主权重重导出，完整 Needle 与发布文件相差 17 个字节，Whistle 相差 2 个字节，均涉及 Engram 表；这和从已量化归档做逐字节往返是两件事。按 [host C 命令](CACTUS.md#5-host-c-与回归) 替换 `NEEDLE_CACT`，`TARGET=host MAIN=needle BUILD=build/needle-v2`、默认 ROW、输入 `2,10,20,30,40`：两份工具回答候选与 8 层前缀候选的前 5 个生成 token 均与 PyTorch 一致。16 层前缀候选首 token 同为 5031，第二个 C 选 8092、PyTorch 和 NumPy 选 304；相同前缀下 C 与 PyTorch logits 余弦 0.999943，排名仍有分叉。没有把它当成部署等价证明。Whistle 尚未移植到 C，未测硬件或真实语音集。
