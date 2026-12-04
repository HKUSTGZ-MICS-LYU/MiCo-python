import os
import tempfile
import unittest

import torch
from torch import nn

from MiCoPruning import (
    AttentionPruningSpec,
    PruningError,
    apply_attention_pruning,
    attention_pruning_statistics,
    discover_attention_layers,
)
from MiCoModel import MiCoModel
from models.BERT import BertArgs, MiCoBERT
from models.LLaMa import TinyLLaMa1M
from models.ParameterGolfGPT import ParameterGolfConfig, ParameterGolfGPT
from models.ViT import TinyViT1M


class TestAttentionPruning(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)

    def test_bert_heads_are_materialized_and_keep_residual_width(self):
        model = MiCoBERT(
            BertArgs(vocab_size=32, max_seq_len=8, dim=16, n_layers=1, n_heads=4, hidden_dim=32)
        )
        inputs = torch.randint(1, 32, (2, 8))
        original = model(inputs)
        pruned, result = apply_attention_pruning(
            model, AttentionPruningSpec(ratios=[0.5])
        )
        output = pruned(inputs)

        self.assertEqual(tuple(original.shape), tuple(output.shape))
        attention = pruned.layers[0].attn
        self.assertEqual(attention.n_heads, 2)
        self.assertEqual(attention.q.out_features, 8)
        self.assertEqual(attention.o.in_features, 8)
        self.assertEqual(result.layers[0].remaining_heads, 2)
        self.assertAlmostEqual(result.head_sparsity, 0.5)

    def test_vit_updates_dynamic_packed_width(self):
        model = TinyViT1M()
        inputs = torch.randn(2, 3, 32, 32)
        pruned, result = apply_attention_pruning(
            model,
            AttentionPruningSpec(ratios=[0.5] * len(discover_attention_layers(model))),
        )
        output = pruned(inputs)

        self.assertEqual(tuple(output.shape), (2, 10))
        self.assertEqual(pruned.enc[0].msa.head, 2)
        self.assertEqual(pruned.enc[0].msa.feats, 64)
        self.assertEqual(result.remaining_heads, result.original_heads // 2)

    def test_gqa_prunes_query_and_kv_groups_together(self):
        model = TinyLLaMa1M()
        inputs = torch.randint(0, 4096, (2, 8))
        pruned, result = apply_attention_pruning(
            model,
            AttentionPruningSpec(
                ratios=[0.5] * len(discover_attention_layers(model))
            ),
        )
        output = pruned(inputs)
        attention = pruned.layers[0].attention

        self.assertEqual(tuple(output.shape), (2, 1, 4096))
        self.assertEqual(attention.n_local_heads, 4)
        self.assertEqual(attention.n_local_kv_heads, 2)
        self.assertEqual(attention.n_rep, 2)
        self.assertEqual(attention.wq.out_features, 4 * attention.head_dim)
        self.assertEqual(attention.wk.out_features, 2 * attention.head_dim)
        self.assertEqual(result.layers[0].remaining_heads, 4)
        self.assertEqual(result.layers[0].remaining_kv_heads, 2)

    def test_parametergolf_slices_per_head_gain(self):
        model = ParameterGolfGPT(
            ParameterGolfConfig(
                vocab_size=32,
                num_layers=1,
                model_dim=32,
                num_heads=4,
                num_kv_heads=2,
                max_seq_len=8,
            )
        )
        inputs = torch.randint(0, 32, (2, 8))
        pruned, _ = apply_attention_pruning(model, AttentionPruningSpec([0.5]))
        output = pruned(inputs)

        self.assertEqual(tuple(output.shape), (2, 1, 32))
        self.assertEqual(pruned.blocks[0].attn.q_gain.numel(), 2)
        self.assertEqual(pruned.blocks[0].attn.proj.in_features, 16)

    def test_attention_quantization_can_follow_pruning(self):
        model = MiCoBERT(
            BertArgs(vocab_size=32, max_seq_len=8, dim=16, n_layers=1, n_heads=4, hidden_dim=32)
        )
        result = model.set_compression_scheme(
            qscheme=[[8] * model.n_layers, [8] * model.n_layers],
            attention_pscheme=[0.5],
            attention_pruning_mode="heads",
        )
        output = model(torch.randint(1, 32, (2, 8)))

        self.assertIsNotNone(result)
        self.assertEqual(result.importance, "weight")
        self.assertEqual(tuple(output.shape), (2, 8, 32))
        self.assertEqual(model.layers[0].attn.n_heads, 2)
        self.assertEqual(attention_pruning_statistics(model)["remaining_heads"], 2)

    def test_quantize_then_prune_keeps_attention_precision_and_shape(self):
        from MiCoQLayers import BitAttentionScore, BitLinear

        model = TinyViT1M()
        result = model.set_compression_scheme(
            qscheme=[[8] * model.n_layers, [8] * model.n_layers],
            attention_qscheme={"q": 8, "kv": 8, "score": 8},
            attention_pscheme=[0.5] * len(discover_attention_layers(model)),
            attention_pruning_mode="heads",
            order="quantize_then_prune",
        )
        output = model(torch.randn(2, 3, 32, 32))
        attention = model.enc[0].msa

        self.assertIsNotNone(result)
        self.assertEqual(result.importance, "qweight")
        self.assertEqual(tuple(output.shape), (2, 10))
        self.assertEqual(attention.head, 2)
        self.assertEqual(attention.q.out_features, 64)
        self.assertEqual(attention.o.in_features, 64)
        self.assertIsInstance(attention.q, BitLinear)
        self.assertEqual(attention.q.qtype, 8)
        self.assertIsInstance(attention.attn_score, BitAttentionScore)
        self.assertEqual(attention.attn_score.q_qtype, 8)

    def test_mapping_and_invalid_attention_requests(self):
        model = MiCoBERT(
            BertArgs(vocab_size=16, max_seq_len=8, dim=16, n_layers=1, n_heads=4, hidden_dim=32)
        )
        path = discover_attention_layers(model)[0][0]
        pruned, result = apply_attention_pruning(
            model, AttentionPruningSpec(ratios={path: 0.5})
        )
        self.assertEqual(result.layers[0].target_ratio, 0.5)
        self.assertEqual(pruned.layers[0].attn.n_heads, 2)
        with self.assertRaises(PruningError):
            apply_attention_pruning(model, AttentionPruningSpec([1.0]))
        with self.assertRaises(PruningError):
            apply_attention_pruning(model, AttentionPruningSpec({"missing": 0.5}))


if __name__ == "__main__":
    unittest.main()
