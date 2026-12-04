import copy
import unittest

import torch
from torch import nn

from MiCoPruning import (
    CompressionScheme,
    PruningError,
    PruningSpec,
    UnsupportedPruningGraphError,
    apply_pruning,
    discover_prunable_layers,
    discover_pruning_groups,
    estimate_effective_macs,
    sparsity_statistics,
)
from MiCoModel import MiCoModel, apply_compression
from MiCoPasses import CompressionPipeline, PruningPass, QuantizationPass
from MiCoQLayers import BitLinear
from models import LeNet, LeNetBN, MLP, resnet_alt_8, resnet_alt_18


class BranchedModel(MiCoModel):
    def __init__(self):
        super().__init__()
        self.left = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1))
        self.right = nn.Sequential(nn.Conv2d(3, 4, 3, padding=1))
        self.n_layers = 2

    def forward(self, x):
        return self.left(x) + self.right(x)


class GroupedModel(MiCoModel):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1, groups=4))
        self.n_layers = 1

    def forward(self, x):
        return self.layers(x)


class TestMiCoPruningCore(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_lenet_materializes_conv_and_linear_dependencies(self):
        model = LeNet(1)
        original = copy.deepcopy(model)
        pruned, result = apply_pruning(
            model,
            PruningSpec(ratios=[0.25, 0.5, 0.25, 0.5, 0.0]),
        )

        self.assertIsNot(pruned, model)
        self.assertEqual(pruned.layers[0].out_channels, 5)
        self.assertEqual(pruned.layers[3].in_channels, 5)
        self.assertEqual(pruned.layers[3].out_channels, 8)
        self.assertEqual(pruned.layers[7].in_features, 8 * 25)
        self.assertEqual(pruned.layers[9].in_features, pruned.layers[7].out_features)
        self.assertEqual(pruned.layers[11].out_features, 10)
        self.assertEqual(pruned.n_layers, 5)

        with torch.no_grad():
            output = pruned(torch.randn(3, 1, 28, 28))
        self.assertEqual(tuple(output.shape), (3, 10))
        self.assertEqual(tuple(original.layers[11].weight.shape), (10, 32))
        self.assertAlmostEqual(result.layers[0].realized_ratio, 1 / 6)
        self.assertGreater(result.global_sparsity, 0.0)

    def test_lenet_bn_keeps_batch_norm_state_for_retained_channels(self):
        model = LeNetBN(1)
        model.layers[4].weight.data.copy_(torch.arange(16, dtype=torch.float32))
        model.layers[4].bias.data.copy_(torch.arange(16, dtype=torch.float32) + 20)
        model.layers[4].running_mean.copy_(torch.arange(16, dtype=torch.float32) + 40)
        model.layers[4].running_var.copy_(torch.arange(16, dtype=torch.float32) + 80)

        pruned, result = apply_pruning(
            model,
            PruningSpec(ratios=[0.0, 0.5, 0.0, 0.0, 0.0]),
        )

        kept = torch.tensor(result.layers[1].output_indices)
        self.assertEqual(pruned.layers[4].num_features, 8)
        torch.testing.assert_close(pruned.layers[4].weight, model.layers[4].weight[kept])
        torch.testing.assert_close(pruned.layers[4].bias, model.layers[4].bias[kept])
        torch.testing.assert_close(
            pruned.layers[4].running_mean, model.layers[4].running_mean[kept]
        )
        torch.testing.assert_close(
            pruned.layers[4].running_var, model.layers[4].running_var[kept]
        )
        self.assertEqual(tuple(pruned(torch.randn(2, 1, 28, 28)).shape), (2, 10))

    def test_linear_chain_propagates_features_and_preserves_values(self):
        model = MLP(16, {"Layers": [12, 8, 4]})
        original = copy.deepcopy(model)
        pruned, result = apply_pruning(
            model,
            PruningSpec(ratios=[0.25, 0.5, 0.0]),
        )

        self.assertEqual([layer.out_features for layer in pruned.layers if isinstance(layer, nn.Linear)], [9, 4, 4])
        self.assertEqual(pruned.layers[2].in_features, 9)
        self.assertEqual(pruned.layers[4].in_features, 4)
        first_kept = torch.tensor(result.layers[0].output_indices)
        second_kept = torch.tensor(result.layers[1].output_indices)
        torch.testing.assert_close(
            pruned.layers[2].weight,
            original.layers[2].weight[second_kept][:, first_kept],
        )
        self.assertEqual(tuple(pruned(torch.randn(2, 16)).shape), (2, 4))

    def test_mapping_ratios_use_stable_qualified_paths(self):
        model = LeNet(1)
        paths = [path for path, _ in discover_prunable_layers(model)]
        pruned, result = apply_pruning(
            model,
            PruningSpec(ratios={paths[1]: 0.5}),
        )
        self.assertEqual(result.layers[0].target_ratio, 0.0)
        self.assertEqual(result.layers[1].target_ratio, 0.5)
        self.assertEqual(pruned.layers[3].out_channels, 8)

    def test_statistics_and_effective_macs(self):
        model = MLP(16, {"Layers": [12, 8, 4]})
        pruned, result = apply_pruning(
            model,
            PruningSpec(ratios=[0.25, 0.5, 0.0]),
        )
        stats = sparsity_statistics(pruned)
        self.assertEqual(stats["remaining_params"], result.remaining_params)
        self.assertAlmostEqual(stats["global_sparsity"], result.global_sparsity)
        effective = estimate_effective_macs(result, [16 * 12, 12 * 8, 8 * 4])
        expected = 16 * 9 + 9 * 4 + 4 * 4
        self.assertEqual(effective, expected)

    def test_quantization_and_compression_api_work_after_pruning(self):
        model = LeNet(1)
        result = model.set_compression_scheme(
            qscheme=CompressionScheme(
                weight_bits=(8, 8, 4, 4, 8),
                activation_bits=(8, 8, 8, 8, 8),
                pruning=PruningSpec(ratios=(0.0, 0.5, 0.25, 0.5, 0.0)),
            )
        )
        self.assertIsNotNone(result)
        self.assertEqual(len(model.get_qlayers()), model.n_layers)
        self.assertEqual(model.n_layers, 5)
        self.assertEqual(tuple(model(torch.randn(2, 1, 28, 28)).shape), (2, 10))

    def test_zero_ratio_is_a_shape_preserving_copy(self):
        model = MLP(8, {"Layers": [6, 4]})
        pruned, result = apply_pruning(model, PruningSpec(ratios=[0.0, 0.0]))
        self.assertEqual(result.global_sparsity, 0.0)
        for before, after in zip(model.parameters(), pruned.parameters()):
            torch.testing.assert_close(before, after)

    def test_invalid_and_protected_requests_are_rejected(self):
        with self.assertRaises(PruningError):
            apply_pruning(LeNet(1), PruningSpec(ratios=[0.0, 0.0, 0.0, 0.0, 1.0]))
        with self.assertRaises(PruningError):
            apply_pruning(LeNet(1), PruningSpec(ratios=[-0.1, 0.0, 0.0, 0.0, 0.0]))
        with self.assertRaises(PruningError):
            apply_pruning(LeNet(1), PruningSpec(ratios=[0.0, 0.0]))
        with self.assertRaises(PruningError):
            apply_pruning(
                LeNet(1),
                PruningSpec(ratios=[0.0] * 5, materialize=False),
            )

    def test_unsupported_graphs_fail_before_mutation(self):
        branched = BranchedModel()
        with self.assertRaises(UnsupportedPruningGraphError):
            apply_pruning(branched, PruningSpec(ratios=[0.5, 0.5]), inplace=True)
        self.assertEqual(branched.left[0].out_channels, 4)

        with self.assertRaises(UnsupportedPruningGraphError):
            apply_pruning(GroupedModel(), PruningSpec(ratios=[0.5]))

        resnet = resnet_alt_8(10)
        resnet_paths = [path for path, _ in discover_prunable_layers(resnet)]
        # Residual block interiors are prunable, but the stem and block outputs
        # are coupled to residual paths and must be rejected.
        with self.assertRaises(UnsupportedPruningGraphError):
            apply_pruning(
                resnet,
                PruningSpec(ratios=[0.5] + [0.0] * (len(resnet_paths) - 1)),
            )

    def test_resnet_groups_expose_only_block_interiors(self):
        model = resnet_alt_18(10)
        groups = discover_pruning_groups(model)
        prunable = [group for group in groups if group.prunable]

        self.assertEqual(len(groups), model.n_layers)
        self.assertEqual(
            [group.head_index for group in prunable],
            [1, 3, 5, 8, 10, 13, 15, 18],
        )
        self.assertEqual([group.channels for group in prunable], [64, 64, 128, 128, 256, 256, 512, 512])
        for group in prunable:
            self.assertEqual(group.batch_norm_paths, (group.head_path.rsplit(".", 1)[0] + ".1",))
            self.assertEqual(len(group.consumer_paths), 1)

    def test_resnet_group_pruning_materializes_and_forwards(self):
        torch.manual_seed(3)
        model = resnet_alt_18(10)
        original = copy.deepcopy(model)
        inputs = torch.randn(2, 3, 32, 32)
        with torch.no_grad():
            reference = original(inputs)

        ratios = [0.0] * model.n_layers
        ratios[1] = 0.5
        pruned, result = apply_pruning(model, PruningSpec(ratios=ratios))
        block = pruned.conv2_x[0]

        self.assertEqual(block.residual_function[0].out_channels, 32)
        self.assertEqual(block.residual_function[1].num_features, 32)
        self.assertEqual(block.residual_function[3].in_channels, 32)
        self.assertEqual(block.residual_function[3].out_channels, 64)
        self.assertEqual(pruned.conv2_x[1].residual_function[0].in_channels, 64)
        with torch.no_grad():
            output = pruned(inputs)
        self.assertEqual(tuple(output.shape), (2, 10))
        self.assertEqual(len(result.layers[1].output_indices), 32)
        self.assertEqual(result.layers[2].input_indices, result.layers[1].output_indices)
        self.assertGreater(result.global_sparsity, 0.0)

        zero_ratios = [0.0] * model.n_layers
        identity, _ = apply_pruning(model, PruningSpec(ratios=zero_ratios))
        with torch.no_grad():
            self.assertTrue(torch.allclose(reference, identity(inputs), atol=1e-6))

    def test_resnet_prunes_all_eight_groups(self):
        model = resnet_alt_18(10)
        ratios = [0.0] * model.n_layers
        for index in (1, 3, 5, 8, 10, 13, 15, 18):
            ratios[index] = 0.5

        pruned, result = apply_pruning(model, PruningSpec(ratios=ratios))

        self.assertAlmostEqual(result.global_sparsity, 0.49, places=2)
        self.assertLess(
            sum(parameter.numel() for parameter in pruned.parameters()),
            sum(parameter.numel() for parameter in model.parameters()),
        )
        with torch.no_grad():
            self.assertEqual(tuple(pruned(torch.randn(1, 3, 32, 32)).shape), (1, 10))

    def test_resnet_classifier_output_stays_protected(self):
        model = resnet_alt_18(10)
        ratios = [0.0] * model.n_layers
        ratios[-1] = 0.5
        with self.assertRaises(PruningError):
            apply_pruning(model, PruningSpec(ratios=ratios))

    def test_quantize_then_prune_preserves_quantized_layers_and_forward(self):
        model = MLP(8, {"Layers": [6, 4]})
        model.set_compression_scheme(
            qscheme=[[4, 6], [8, 8]],
            pscheme=[0.5, 0.0],
            order="quantize_then_prune",
        )

        self.assertIsInstance(model.layers[0], BitLinear)
        self.assertIsInstance(model.layers[2], BitLinear)
        self.assertEqual(model.layers[0].out_features, 3)
        self.assertEqual(model.layers[0].qtype, 4)
        self.assertEqual(model.layers[0].act_q, 8)
        self.assertTrue(model.layers[0].qforward)
        self.assertEqual(tuple(model(torch.randn(2, 8)).shape), (2, 4))

    def test_functional_compression_order_keeps_source_model_unchanged(self):
        model = MLP(8, {"Layers": [6, 4]})
        compressed, result = apply_compression(
            model,
            qscheme=[[4, 6], [8, 8]],
            pscheme=[0.5, 0.0],
            order="quantize_then_prune",
        )

        self.assertIsNot(compressed, model)
        self.assertEqual(model.layers[0].out_features, 6)
        self.assertEqual(compressed.layers[0].out_features, 3)
        self.assertIsInstance(compressed.layers[0], BitLinear)
        self.assertIsNotNone(result)

    def test_custom_process_pass_pipeline_is_reorderable(self):
        model = MLP(8, {"Layers": [6, 4]})
        results = CompressionPipeline(
            [
                QuantizationPass([[4, 6], [8, 8]]),
                PruningPass(PruningSpec([0.5, 0.0])),
            ]
        ).apply(model)

        self.assertEqual(tuple(results), ("pruning",))
        self.assertIsInstance(model.layers[0], BitLinear)
        self.assertEqual(model.layers[0].out_features, 3)

    def test_quantize_then_prune_ranks_qweight_not_fp_weight(self):
        source = MLP(4, {"Layers": [3, 2]})
        source.layers[0].weight.data.copy_(torch.tensor([
            [0.2, 0.2, 0.2, 0.2],
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1, 0.1],
        ]))
        source.layers[0].bias.data.zero_()
        source.layers[2].weight.data.copy_(torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
        source.layers[2].bias.data.zero_()
        kwargs = {
            "qscheme": [[1, 1], [8, 8]],
            "pscheme": [1 / 3, 0.0],
        }

        fp_order, fp_result = apply_compression(
            source, order="prune_then_quantize", **kwargs
        )
        q_order, q_result = apply_compression(
            source, order="quantize_then_prune", **kwargs
        )

        self.assertEqual(fp_result.importance, "weight")
        self.assertEqual(q_result.importance, "qweight")
        self.assertEqual(fp_result.layers[0].output_indices, (0, 1))
        self.assertEqual(q_result.layers[0].output_indices, (0, 2))
        self.assertFalse(torch.equal(fp_order.layers[0].weight, q_order.layers[0].weight))
        self.assertFalse(torch.equal(fp_order(torch.ones(1, 4)), q_order(torch.ones(1, 4))))

    def test_qweight_order_supports_mixed_w32a32_layers(self):
        model = MLP(4, {"Layers": [3, 2]})
        compressed, result = apply_compression(
            model,
            qscheme=[[4, 32], [8, 32]],
            pscheme=[1 / 3, 0.0],
            order="quantize_then_prune",
        )

        self.assertEqual(result.importance, "qweight")
        self.assertIsInstance(compressed.layers[0], BitLinear)
        self.assertIs(type(compressed.layers[2]), nn.Linear)
        self.assertTrue(getattr(compressed.layers[2], "_mico_no_quantize"))
        self.assertEqual(compressed(torch.randn(1, 4)).shape, (1, 2))

    def test_qweight_importance_requires_quantized_layers(self):
        with self.assertRaises(PruningError):
            apply_pruning(
                MLP(4, {"Layers": [3, 2]}),
                PruningSpec([1 / 3, 0.0], importance="qweight"),
            )


if __name__ == "__main__":
    unittest.main()
