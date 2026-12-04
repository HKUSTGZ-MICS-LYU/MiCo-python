# MiCoPruning

MiCoPruning 提供两种结构化剪枝：普通 `Conv2d`/`Linear` channel pruning，以及保持 hidden dimension 不变的 Attention head/group pruning。两者都在 FP 模型上按 L1 magnitude 选择保留单元并 materialize 更小的 dense projection，因此结果可以继续使用 MiCo 的量化和 CodeGen 流程。

## 当前支持范围

当前支持：

- `LeNet`、`LeNetBN` 和简单的顺序式 `nn.Sequential` channel pruning。
- `BertSelfAttention`、ViT `MultiHeadSelfAttention`、CCT/`LinearAttention`。
- LLaMA 和 ParameterGolf 的 MHA/GQA attention；GQA 按 KV group 成组裁剪。
- `nn.Conv2d`、`nn.Linear`，以及中间的 ReLU、pooling、Flatten、Dropout、BatchNorm。
- `groups == 1` 的卷积，以及按层序列或 qualified module path mapping 提供 ratio。
- `MiCoEval`/`MiCoSearcher` 的联合 `[W..., A..., P..., H...]` 搜索。

当前明确不支持：

- 普通 channel pruning 的残差/add、concat、分支图和需要 dependency group 的模型。
- depthwise/grouped convolution、`Conv1d`、WaveFormer CLCA 等非 Linear QKV projection。
- 仅置零但不改变执行维度的 mask-only 模式。量化后的 dense `BitLinear`/`BitConv2d` 现在可以继续执行 materialized pruning。
- 非结构化稀疏 kernel、稀疏 latency speedup 和稀疏 C CodeGen。
- 扩展 pruning 向量下的旧 `BayesSearcher`、`HAQSearcher` 等 searcher；当前由 `MiCoSearcher` 消费。

不支持的结构会抛出 `UnsupportedPruningGraphError`，而不是生成一个可能 shape 错误的模型。

## 使用方式

可以通过统一函数一次传入 pruning、precision 和执行顺序。默认顺序是 pruning 后 quantization；需要比较另一种顺序时设置 `order="quantize_then_prune"`。两种顺序都应在 Conv-BN fusion 前执行：

```python
import torch

from models import LeNet
from MiCoPruning import (
    PruningSpec,
    apply_pruning,
    discover_prunable_layers,
    sparsity_statistics,
)
from MiCoUtils import fuse_model

model = LeNet(1)
model, pruning_result = apply_pruning(
    model,
    PruningSpec(ratios=[0.25, 0.50, 0.25, 0.50, 0.0]),
)

# Optional: use the model convenience API instead.
# pruning_result = model.set_pruning([0.25, 0.50, 0.25, 0.50, 0.0])

model = fuse_model(model)
model.set_qscheme(
    [[8] * model.n_layers, [8] * model.n_layers],
    device=torch.device("cpu"),
)
model.eval()

output = model(torch.randn(1, 1, 28, 28))
print(output.shape)
print(sparsity_statistics(model))
```

`apply_pruning()` 默认返回深拷贝，适合为不同候选构造隔离模型。`model.set_pruning()` 原地修改模型并返回 `PruningResult`。Attention 使用同样的 API，但返回 `AttentionPruningResult`：

```python
from MiCoPruning import AttentionPruningSpec, apply_attention_pruning
from models.ViT import TinyViT1M

model = TinyViT1M()
model, attention_result = apply_attention_pruning(
    model,
    AttentionPruningSpec(ratios=[0.25] * len(model.enc)),
)
# 每个 attention module 至少保留一个 head；hidden/residual width 不变。
print(attention_result.to_dict())
```

也可以通过统一模型 API 执行：

```python
model.set_compression_scheme(
    qscheme=[[8] * model.n_layers, [8] * model.n_layers],
    attention_pscheme=[0.25] * len(model.enc),
    attention_pruning_mode="heads",
)
```

`set_compression_scheme()` 支持显式选择顺序：

```python
# 方式一：先 pruning，再 quantization（默认）
model.set_compression_scheme(
    qscheme=[[8] * model.n_layers, [8] * model.n_layers],
    pscheme=[0.0, 0.5, 0.25, 0.5, 0.0],
    pruning_mode="structured",
    order="prune_then_quantize",
)

# 方式二：先 quantization，再 materialized pruning
model.set_compression_scheme(
    qscheme=[[8] * model.n_layers, [8] * model.n_layers],
    pscheme=[0.0, 0.5, 0.25, 0.5, 0.0],
    pruning_mode="structured",
    order="quantize_then_prune",
)
```

也提供函数式入口；默认返回深拷贝，不修改原模型：

```python
from MiCoModel import apply_compression

compressed_model, result = apply_compression(
    model,
    qscheme=[[8] * model.n_layers, [8] * model.n_layers],
    pscheme=channel_ratios,
    attention_pscheme=attention_ratios,
    order="quantize_then_prune",
)
```

`quantize_then_prune` 会保留 `BitLinear`/`BitConv2d` 的 qtype、activation qtype、QAT/QForward 设置，并清除旧 shape 对应的量化权重 cache。更重要的是，该顺序使用量化层实际 forward 使用的 `Qweight` 计算 importance；`prune_then_quantize` 则使用 FP weight，因此两种顺序可能产生不同的 channel/head mask 和 Accuracy。

### W32A32 FP Sentinel

`W32A32` 是显式的“不量化”规约，而不是一个 32-bit `Bit*` 层。转换时该层保持原生 `nn.Linear`/`nn.Conv1d`/`nn.Conv2d`，CodeGen 也会生成 `MiCo_linear_*`/`MiCo_conv1d_*`/`MiCo_conv2d_*` 的 FP operator。这样可以在同一个模型中混合 W32A32 和低 bit 层：

```python
model.set_qscheme(
    [[32, 4, 32], [32, 8, 32]],
)
```

### Process Pass

上述统一 API 会把参数转换成显式的 `CompressionPipeline`。也可以直接组合已有 Pass，或插入自定义 Pass：

```python
from MiCoPasses import (
    CompressionPipeline,
    PruningPass,
    QuantizationPass,
)
from MiCoPruning import PruningSpec

pipeline = CompressionPipeline([
    QuantizationPass([[8] * model.n_layers, [8] * model.n_layers]),
    PruningPass(PruningSpec(channel_ratios)),
])
pass_results = pipeline(model)
```

每个 Pass 原地修改传入模型并返回自己的结果；`CompressionPipeline` 返回按 Pass 名称组织的结果字典。`MiCoProcessPass` 是扩展接口，因此 calibration、fusion、QAT 或 CodeGen 前处理都可以作为独立 Pass 插入。

## Ratio 与层路径

ratio 是目标删除比例，范围为 `[0, 1)`。每层至少保留一个输出 channel/feature，因此小层的实际比例可能与目标比例不同。`PruningResult.layers` 同时记录 `target_ratio` 和 `realized_ratio`。

sequence ratio 的顺序与 MiCo 量化层遍历顺序一致：

```python
paths = [path for path, _ in discover_prunable_layers(model)]
# {'layers.3': 0.5} means all other discovered layers keep ratio 0.
model.set_pruning({paths[1]: 0.5})
```

默认最后一个 quantizable layer 受到保护，避免删除分类输出。第一层的输入通道也不会被修改；第一层的输出仍可剪枝。标准 pipeline 中，`prune_then_quantize` 使用 `weight` 做 L1 importance；`quantize_then_prune` 使用量化层的 `qweight()` 做 L1 importance，并在结果中记录 `result.importance == "qweight"`。

Attention ratio 的顺序与 `discover_attention_layers(model)` 一致。普通 MHA 以单个 head 为 pruning unit；GQA 以一个 KV head 及其对应的 query heads 为 pruning unit，保证 Q/K/V 的 reshape 和 `repeat_kv` 关系始终有效。Attention pruning 不改变 block 的 hidden dimension，所以不需要修改残差分支。

## 联合搜索

`MiCoEval` 可为每个候选从保存的 FP base model 重新 materialize pruning，再执行量化和 accuracy/cost evaluation：

```python
from MiCoEval import MiCoEval
from searchers import MiCoSearcher

evaluator = MiCoEval(
    model, epochs, train_loader, test_loader, checkpoint,
    pruning_mode="structured",
    order="quantize_then_prune",  # use Qweight for pruning importance
    pruning_types=[0.0, 0.25, 0.5],
    attention_pruning_mode="heads",
    attention_pruning_types=[0.0, 0.25, 0.5],
)
searcher = MiCoSearcher(
    evaluator,
    n_inits=16,
    qtypes=[4, 6, 8],
    pruning_types=[0.0, 0.25, 0.5],
    attention_pruning_types=[0.0, 0.25, 0.5],
)
best_scheme, best_acc = searcher.search(
    32, "ptq_acc", "bops", evaluator.eval_bops([8] * evaluator.n_layers * 2 + [0.0] * (evaluator.pruning_dim + evaluator.attention_pruning_dim))
)
```

扩展 scheme 的固定布局为 `[W_0...W_N, A_0...A_N, P_0...P_P, H_0...H_H]`。`P` 是 channel ratio，`H` 是 Attention head/group ratio。没有启用 pruning 时仍使用原来的 `[W..., A...]` 布局。CLI 等价用法：

```bash
conda run -n mico_env python examples/mpq_search.py vit_model \
  --methods mico --pruning --attention-pruning \
  --pruning-types 0,0.25,0.5 \
  --attention-pruning-types 0,0.25,0.5
```

搜索候选不会复用上一个候选的 materialized module；`MiCoEval` 的 cache key 也保留浮点 pruning ratio，避免 `0.25` 和 `0.5` 冲突。

## 统计

```python
from MiCoAnalysis import (
    pruning_statistics,
    per_layer_structural_sparsity,
)

stats = pruning_statistics(model)
per_layer = per_layer_structural_sparsity(model)
```

`global_sparsity` 是按 weight parameter count 计算的结构化稀疏度。结构化模型已经删除了通道，因此不能通过 materialized 模型中的零值数量重新推断这个指标。

需要解析 dense per-layer MAC 值时：

```python
from MiCoPruning import estimate_effective_macs

effective_macs = estimate_effective_macs(
    pruning_result,
    dense_macs=[...],
)
```

## 与 CodeGen 的顺序

推荐执行顺序为：

```text
load FP checkpoint
-> apply_compression / set_compression_scheme
   (prune_then_quantize 或 quantize_then_prune)
-> fuse_model (optional)
-> MiCoCodeGen.forward
-> MiCoCodeGen.convert
```

结构化 MVP 不需要修改 `MiCoCodeGen` 或 C operator。CodeGen 读取 materialized 后的实际 tensor shape，所以生成的 dense kernel 会使用较小的维度。

## 后续工作

后续阶段可以加入 ResNet/MobileNet 等残差 dependency group、attention 与 FFN 的联合结构搜索、稀疏 backend/profile，以及非结构化 mask。没有 sparse backend/profile 时，非结构化 sparsity 只应报告 NNZ、存储和 metadata，不应直接报告 latency reduction。
