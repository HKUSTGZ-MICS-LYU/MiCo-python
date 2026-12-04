import os
import tempfile
import unittest

import torch

from MiCoCodeGen import MiCoCodeGen
from MiCoPruning import PruningSpec
from MiCoUtils import fuse_model
from models import LeNet


class TestMiCoPruningIntegration(unittest.TestCase):
    def test_materialized_lenet_runs_quantized_codegen(self):
        torch.manual_seed(11)
        model = LeNet(1)
        result = model.set_pruning([0.25, 0.5, 0.25, 0.5, 0.0])
        model = fuse_model(model)
        model.set_qscheme(
            [[8] * model.n_layers, [8] * model.n_layers],
            device=torch.device("cpu"),
        )
        model.eval()

        example_input = torch.randn(1, 1, 28, 28)
        codegen = MiCoCodeGen(model, align_to=16)
        generated_output = codegen.forward(example_input)
        with tempfile.TemporaryDirectory(prefix="mico_pruning_codegen_") as output_dir:
            codegen.convert(output_dir, "pruned_lenet", verbose=False)
            self.assertTrue(os.path.isfile(os.path.join(output_dir, "pruned_lenet.h")))
            self.assertTrue(os.path.isfile(os.path.join(output_dir, "pruned_lenet.bin")))

        self.assertEqual(tuple(generated_output.shape), (1, 10))
        self.assertGreater(result.global_sparsity, 0.0)
        self.assertEqual(model.n_layers, 5)


if __name__ == "__main__":
    unittest.main()
