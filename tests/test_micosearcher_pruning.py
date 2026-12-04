import os
import tempfile
import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from MiCoEval import MiCoEval
from models import MLP, resnet_alt_8
from searchers.MiCoSearcher import MiCoSearcher


class MixedSpaceEvaluator:
    n_layers = 2
    dim = 6
    pruning_dim = 2
    attention_pruning_dim = 1
    pruning_types = [0.0, 0.5]
    pruning_choices_by_dim = [[0.0, 0.5], [0.0]]
    attention_pruning_types = [0.0, 0.5]
    attention_pruning_choices_by_dim = [[0.0, 0.5]]
    layer_macs = [1.0, 3.0]
    pruning_layer_macs = [1.0, 3.0]
    attention_pruning_layer_macs = [2.0]

    def set_eval(self, objective):
        self.objective = objective

    def set_constraint(self, constraint):
        self.constraint = constraint

    def eval(self, scheme):
        # Higher is better; pruning has a small accuracy penalty.
        return float(100.0 - sum(float(value) for value in scheme[4:]))

    def constr(self, scheme):
        weight = np.asarray(scheme[:2], dtype=float)
        activation = np.asarray(scheme[2:4], dtype=float)
        pruning = np.asarray(scheme[4:6], dtype=float)
        attention = float(scheme[6])
        return float(
            np.dot(weight * activation, self.layer_macs)
            * (1.0 - 0.5 * np.mean(pruning))
            * (1.0 - 0.25 * attention)
        )


class TestMiCoSearcherPruning(unittest.TestCase):
    def test_micoeval_materializes_extended_scheme_per_candidate(self):
        torch.manual_seed(5)
        model = MLP(4, {"Layers": [6, 3]})
        inputs = torch.randn(12, 4)
        labels = torch.randint(0, 3, (12,))
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=4)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = os.path.join(tmpdir, "model.pth")
            cache = os.path.join(tmpdir, "cache.json")
            torch.save(model.state_dict(), checkpoint)
            evaluator = MiCoEval(
                model,
                1,
                loader,
                loader,
                checkpoint,
                output_json=cache,
                pruning_mode="structured",
                pruning_types=[0.0, 0.5],
            )
            dense_scheme = [8, 8, 8, 8, 0.0, 0.0]
            pruned_scheme = [8, 8, 8, 8, 0.5, 0.0]
            dense_cost = evaluator.eval_bops(dense_scheme)
            pruned_cost = evaluator.eval_bops(pruned_scheme)
            self.assertEqual(evaluator.dim, 6)
            self.assertLess(pruned_cost, dense_cost)
            evaluator.eval(pruned_scheme, use_cache=False)
            self.assertEqual(evaluator.model.layers[0].out_features, 3)
            evaluator.eval(dense_scheme, use_cache=False)
            self.assertEqual(evaluator.model.layers[0].out_features, 6)

    def test_micoeval_resnet_pruning_exposes_only_residual_safe_dims(self):
        torch.manual_seed(11)
        model = resnet_alt_8(10)
        inputs = torch.randn(4, 3, 32, 32)
        labels = torch.randint(0, 10, (4,))
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=2)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = os.path.join(tmpdir, "resnet.pth")
            torch.save(model.state_dict(), checkpoint)
            evaluator = MiCoEval(
                model,
                1,
                loader,
                loader,
                checkpoint,
                output_json=os.path.join(tmpdir, "cache.json"),
                pruning_mode="structured",
                pruning_types=[0.0, 0.125, 0.25, 0.375, 0.5],
            )

            self.assertEqual(evaluator.pruning_dim, evaluator.n_layers)
            self.assertEqual(evaluator.dim, evaluator.n_layers * 3)
            active = [
                index
                for index, choices in enumerate(evaluator.pruning_choices_by_dim)
                if len(choices) > 1
            ]
            self.assertEqual(active, [1, 3, 6, 9])

            base = [8] * (evaluator.n_layers * 2) + [0.0] * evaluator.pruning_dim
            dense_cost = evaluator.eval_bops(base)
            pruned = list(base)
            pruned[evaluator.n_layers * 2 + 1] = 0.5
            self.assertLess(evaluator.eval_bops(pruned), dense_cost)

            evaluator.eval(pruned, use_cache=False)
            block = evaluator.model.conv2_x[0]
            self.assertEqual(block.residual_function[0].out_channels, 32)
            self.assertEqual(block.residual_function[3].in_channels, 32)
            self.assertEqual(block.residual_function[3].out_channels, 64)

    def test_micoeval_order_selects_qweight_importance(self):
        torch.manual_seed(17)
        model = MLP(4, {"Layers": [3, 2]})
        model.layers[0].weight.data.copy_(torch.tensor([
            [0.2, 0.2, 0.2, 0.2],
            [1.0, 0.0, 0.0, 0.0],
            [0.1, 0.1, 0.1, 0.1],
        ]))
        inputs = torch.randn(8, 4)
        labels = torch.randint(0, 2, (8,))
        loader = DataLoader(TensorDataset(inputs, labels), batch_size=4)
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint = os.path.join(tmpdir, "model.pth")
            torch.save(model.state_dict(), checkpoint)
            fp_evaluator = MiCoEval(
                model,
                1,
                loader,
                loader,
                checkpoint,
                output_json=os.path.join(tmpdir, "fp.json"),
                pruning_mode="structured",
                pruning_types=[1 / 3],
                order="prune_then_quantize",
            )
            q_evaluator = MiCoEval(
                model,
                1,
                loader,
                loader,
                checkpoint,
                output_json=os.path.join(tmpdir, "q.json"),
                pruning_mode="structured",
                pruning_types=[1 / 3],
                order="quantize_then_prune",
            )
            scheme = [1, 1, 8, 8, 1 / 3, 0.0]
            fp_candidate, _, _, fp_result, _, _ = fp_evaluator._candidate_from_scheme(scheme)
            q_candidate, _, _, q_result, _, _ = q_evaluator._candidate_from_scheme(scheme)

            self.assertEqual(fp_result.importance, "weight")
            self.assertEqual(q_result.importance, "qweight")
            self.assertEqual(fp_result.layers[0].output_indices, (0, 1))
            self.assertEqual(q_result.layers[0].output_indices, (0, 2))
            self.assertEqual(fp_candidate.layers[0].out_features, 2)
            self.assertEqual(q_candidate.layers[0].out_features, 2)

    def test_mixed_search_space_uses_w_a_p_h_encoding(self):
        evaluator = MixedSpaceEvaluator()
        searcher = MiCoSearcher(
            evaluator,
            n_inits=4,
            qtypes=[4, 8],
            pruning_types=[0.0, 0.5],
            attention_pruning_types=[0.0, 0.5],
            initial_method="orth",
            sample_method="random",
            ucb=False,
        )
        self.assertEqual(searcher.base_dim, 4)
        self.assertEqual(searcher.search_dim, 7)
        self.assertEqual(searcher.dims, 7)
        initial = searcher.initial(4)
        self.assertEqual(len(initial), 4)
        self.assertTrue(all(len(scheme) == 7 for scheme in initial))
        self.assertTrue(all(scheme[4] in [0.0, 0.5] for scheme in initial))
        self.assertTrue(all(scheme[5] == 0.0 for scheme in initial))
        self.assertTrue(all(scheme[6] in [0.0, 0.5] for scheme in initial))

    def test_feature_expansion_keeps_pruning_features(self):
        evaluator = MixedSpaceEvaluator()
        searcher = MiCoSearcher(
            evaluator,
            n_inits=2,
            qtypes=[4, 8],
            pruning_types=[0.0, 0.5],
            attention_pruning_types=[0.0, 0.5],
            feature_en=True,
            ucb=False,
        )
        features = searcher.feature_expand([[8, 8, 8, 8, 0.5, 0.0, 0.5]])
        # W/A + MAC-weighted W/A + P/weighted P + H/weighted H.
        self.assertEqual(features.shape, (1, 14))
        self.assertEqual(features[0, 8], 0.5)
        self.assertEqual(features[0, 12], 0.5)

    def test_search_evaluates_full_scheme(self):
        evaluator = MixedSpaceEvaluator()
        searcher = MiCoSearcher(
            evaluator,
            n_inits=3,
            qtypes=[4, 8],
            pruning_types=[0.0, 0.5],
            attention_pruning_types=[0.0, 0.5],
            initial_method="random",
            sample_method="random",
            ucb=False,
            rf_n_estimators=8,
        )
        searcher.NUM_SAMPLES = 8
        scheme, score = searcher.search(1, "ptq_acc", "bops", 1000.0)
        self.assertEqual(len(scheme), 7)
        self.assertIsInstance(score, float)
        self.assertEqual(len(searcher.sampled_X), 4)


if __name__ == "__main__":
    unittest.main()
