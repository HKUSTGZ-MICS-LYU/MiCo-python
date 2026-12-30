# 用无标签输入搜索原生 MiCo 位宽

`MiCoEval` 可直接用一个模型的未量化输出作为教师，给同一模型的不同 PTQ 位宽打分。`MiCoSearcher` 在预算内**最大化负损失**，搜索本身不训练、不需要标签、训练集或 Cactus。它衡量的是学生对教师行为的保留程度，不是任务准确率；教师的错误也可能被保留。[Cactus 的 CQ 搜索](CACTUS_MPQ.md) 使用同一套 [分布和特征指标](../MiCoDistill.py)，但按物理归档分组，不使用这里的 W/A 位宽对。

## 完全离线的例子

在项目根目录、已装好 MiCo 搜索依赖的 `mico_env` 中运行：

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
python -B examples/mpq_distill.py --objective kl --seed 7
python -B examples/mpq_distill.py --objective cosine --seed 7
python -B -m unittest discover -s tests -p 'test_mico_distill.py' -b
```

[示例](../examples/mpq_distill.py) 使用固定种子下 PyTorch `nn.Linear` 的初始权重，组成 8→16→4 的小网络，不下载权重或数据。KL 用 8 条随机输入，余弦用长度 5、3、4 的三条随机序列；另生成一组输入，在选优后独立复核。搜索空间是每层 W/A 各选 2、4、8 位，以全 INT8 的 50% BOPs 为预算，用 4 个初始点和 4 次 RF/UCB 迭代。末尾 JSON 给出位宽、预算、分数和两组指标。随机权重和合成输入只用于验证流程，不代表实际任务表现。

本机 CPU（PyTorch 2.9.1，种子 7）示例结果如下。不同库版本可能选出不同的候选。

| 目标 | 位宽 `[W1,W2,A1,A2]` | BOPs / 预算 | 校准损失 | 留出损失 |
| --- | --- | ---: | ---: | ---: |
| `kl` | `[4,8,4,8]` | 6144 / 6144 | 0.000237954 | 0.000240783 |
| `cosine` | `[8,8,4,4]` | 6144 / 6144 | 0.0226641 | 0.00440966 |

### 有真实任务的离线复核（可选）

```sh
python examples/mpq_distill.py --digits --objective kl --seed 7
python examples/mpq_distill.py --digits --objective cosine --seed 7
```

`--digits` 使用 scikit-learn 随包附带的手写数字图像。只有本示例的**准备阶段**用前 1,200 张打乱后的带标签图片训练一个 64→64→32→10 的教师（Adam，75 步）。搜索只用接下来的 128 张图片，分 4 批，不传标签。选定方案后才在其余 469 张上核对教师一致性和真实分类。标准输出是 JSON，搜索日志在 stderr。

本机两种目标各 4 个初始点、6 次迭代，都选到 W=`[4,8,8]`、A=`[4,4,8]`。151,552 BOPs，低于 206,848 的预算（INT8 为 413,696）。留出 KL **0.019891**，首选类别一致 **459/469**；教师答对 454/469、学生 455/469。差一个样本不能证明量化提高准确率。余弦示例比较的是同一组分类 logits 的方向，留出距离 0.005786。使用自己的检查点时不需要复现示例训练。

## 换成自己的模型和输入

```python
from MiCoDistill import DistillBatch
from MiCoEval import MiCoEval
from searchers import MiCoSearcher

# model 是已加载权重的 MiCoModel。普通 PyTorch 模型参考上例，先用 from_torch 包装。
# batches 是一组预处理好的输入张量，不含标签；只收集有限个代表性批次。
ev = MiCoEval(model, objective='kl',
              calibration=(DistillBatch(x) for x in batches), temperature=1.0)
budget = ev.eval_bops([8] * ev.dim) * 0.5
searcher = MiCoSearcher(ev, n_inits=4, qtypes=[2, 4, 8])
bits, score = searcher.search(4, 'kl', 'bops', budget)
print(bits, score, ev.distill_metrics(bits))
```

- **权重与设备**：可直接传内存模型，也可给 `pretrained_model` 传兼容的本地状态字典文件（或含 `model` 的检查点）。默认教师是加载后的学生权重副本，关闭 MiCo 的 PTQ、QAT 和注意力量化；`teacher=other_model` 可改用另一个输出对齐的 PyTorch 模型。评估器在各自模型设备上运行私有副本，使用 `eval()` 和推理模式，不改调用者的训练状态或量化开关。不要传需要在线获取权重的模型名。实际部署前请把 `bits[:ev.n_layers]` 和 `bits[ev.n_layers:]` 作为权重与激活位宽显式应用到目标模型；搜索不会改写原模型。
- **输入**：单批可直接传 `calibration=x`。多批必须逐批构造 `DistillBatch(x)`，不能直接传 `(x, label)`、列表式监督批次或带标签的字典。从有标签的数据载入器取输入时应显式写 `(DistillBatch(x) for x, _ in loader)`。初始化时一次性复制输入和掩码到 CPU，此后所有方案使用相同样本与批次划分；不要传无限迭代器。
- **输出**：默认执行 `model(batch.inputs)`，期望 `[B,C]` 或 `[B,T,C]` 的浮点 logits/特征，最后一维是通道。序列未传掩码时所有位置有效；有填充时用布尔 `mask`，形状必须正好是输出的 `[B,T]`，每批至少一个 `True`。掩码默认只用于选取计分位置，不会自动作为注意力掩码传给模型。需要不同调用方式或提取结构化输出时，两端共用 `forward_fn(model, batch)`，例如：

```python
ev = MiCoEval(model, objective='cosine', teacher=other_model,
              calibration=[DistillBatch(tokens, mask=valid)],
              forward_fn=lambda net, b: net(b.inputs, attention_mask=b.mask).last_hidden_state)
```

确保两端使用相同的输入、位置、词表或特征语义；接口只能核对形状，不能判断语义。适配器应无状态、确定性，不应让教师和学生分别自回归生成不同前缀。对 `[B,C,H,W]` 视觉特征可用 `lambda net, b: net(b.inputs).flatten(2).transpose(1, 2)` 转成 `[B,H*W,C]`。此入口是 Python API，不会改变原先有标签的 `examples/mpq_search.py` 数据集加载逻辑。

## 分数和缓存

- `kl`：逐有效位置计算 `KL(softmax(teacher/T) || softmax(student/T))`，通道求和、位置求均值，单位为 nat。`temperature` 必须有限且为正，默认 1，不乘训练时的 T²。`top1_agreement` 是和教师的 argmax 一致率，不是真值准确率。
- `cosine`：逐有效位置计算 `1 − cos(teacher, student)` 后取均值，不用温度。两边全零的距离为 0，仅一边全零为 1。`cosine` 和 `worst_frame_cosine` 分别为平均和最小相似度。
- `ev.eval(bits)`、`ev.eval_f(bits)` 和搜索返回值均为 `-loss`，越大越好；`ev.distill_metrics(bits)` 返回非负 `loss`、`positions`、`samples` 以及诊断指标。位置等权，不对批均值再次平均。`ev.baseline_score` 是初始化目标的 INT8 分数；蒸馏时 `baseline_acc`、`fp_acc` 等标签指标为 `None`。
- 教师目标默认仅在同一个评估器内按批次和目标缓存在 CPU。KL 缓存 FP64 对数概率，每有效位置约需 `8 × C` 字节；内存紧张时设 `cache_teacher=False`，每个候选重新做教师前向。更换数据、权重、适配器或温度时重新构建评估器。原有 JSON/CSV 分数键不含这些信息，因此蒸馏模式不读写磁盘分数缓存，`offline=True`（要求只读已有分数）会报错；这不影响无网络运行，也不改变原有准确率缓存。
- 常用约束是 `bops`、`cbops`、`size`；这里沿用 MiCo 的逐层成本定义，线性层按一次矩阵向量运算计，不是整批序列的实测延迟。硬件仿真和训练式搜索仍需各自的数据与环境。蒸馏选优包含可行初始化点。搜索空间不超过 4096 个方案时先枚举可行位宽池，只给被选中的方案做学生前向，耗尽即停。更大空间若预算比例不高于采样区间上限，默认采样器改用偏向低位宽的有界随机池。
