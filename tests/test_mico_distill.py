"""Offline, native MiCoEval + MiCoSearcher regression tests (no model zoo)."""

from copy import deepcopy
import json
import math
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from MiCoDistill import DistillBatch, DistillationMetrics, distances, log_probs
from MiCoEval import MiCoEval
from MiCoModel import MiCoModel, from_torch
from searchers import MiCoSearcher


class TinyNet(MiCoModel):
    def __init__(self):
        super().__init__()
        self.n_layers = 2
        self.net = nn.Sequential(nn.Linear(5, 6), nn.ReLU(), nn.Dropout(.75), nn.Linear(6, 3))

    def forward(self, x):
        return self.net(x)


class TestMetrics(unittest.TestCase):
    def test_kl_direction_temperature_and_position_reduction(self):
        teacher = torch.tensor([[.8, .2]], dtype=torch.double)
        student = torch.tensor([[.3, .7]], dtype=torch.double)
        expected = .8 * math.log(.8 / .3) + .2 * math.log(.2 / .7)
        metrics = DistillationMetrics('kl', 2.)
        ref = log_probs(teacher.log() * 2, 2.)
        metrics.update(ref, student.log() * 2)
        metrics.update(ref.repeat(3, 1), (teacher.log() * 2).repeat(3, 1))
        result = metrics.result()
        self.assertAlmostEqual(result['kl'], expected / 4, places=12)
        self.assertEqual((result['samples'], result['positions'], result['top1_agreement']), (2, 4, .75))

    def test_cosine_zeros_and_invalid_values(self):
        a = torch.tensor([[0., 0.], [0., 0.], [1., 0.]])
        b = torch.tensor([[0., 0.], [1., 0.], [-1., 0.]])
        torch.testing.assert_close(distances(a, b, 'cosine', 1.), torch.arange(3, dtype=torch.double))
        metrics = DistillationMetrics('cosine')
        metrics.update(a, b)
        self.assertEqual(metrics.result()['worst_frame_cosine'], -1.)
        for temp in (0., -1., math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, 'temperature'):
                log_probs(a, temp)
        for bad in (a[:1], a.T, a + math.nan, a + math.inf):
            with self.assertRaises(ValueError):
                distances(a, bad, 'kl', 1.)


class TestDistillEval(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.model = TinyNet()
        self.x = torch.randn(7, 5)
        self.int8 = [8] * 4
        self.fp = [32] * 4

    def test_frozen_batch_teacher_switches_and_no_training(self):
        for qat in (False, True):
            source = deepcopy(self.model)
            source.set_qscheme([[2, 2], [2, 2]], qat=qat)
            source.train()
            layer = source.net[0]
            qweight = layer.qw
            calls = []

            def forward(model, batch):
                self.assertTrue(torch.is_inference_mode_enabled())
                self.assertFalse(any(m.training for m in model.modules()))
                calls.append(True)
                return model(batch.inputs.add_(1))  # must not corrupt later candidates

            x = self.x.clone()
            ev = MiCoEval(source, 0, object(), object(), objective='kl', teacher=source,
                          calibration=x, forward_fn=forward)
            self.assertEqual(len(calls), 2)  # teacher + INT8 baseline
            x.zero_()
            self.assertEqual(ev.eval(self.fp), 0.)
            self.assertEqual(ev.eval(self.int8), ev.baseline_score)
            self.assertLess(ev.eval([2] * 4), 0.)
            self.assertEqual(len(calls), 5)  # teacher cached, one forward per new score
            self.assertTrue(source.training)
            self.assertIs(source.net[0], layer)
            self.assertEqual((layer.qat, layer.qforward), (qat, not qat))
            self.assertIs(layer.qw, qweight)
            self.assertIsNone(ev.fp_acc)
            self.assertIsNone(ev.baseline_acc)

    def test_masked_variable_lengths_and_external_teacher_without_cache(self):
        class Teacher(nn.Linear):
            def forward(self, x):
                return {'logits': super().forward(x)}

        teacher = Teacher(5, 3)
        batches = [DistillBatch(torch.randn(2, 3, 5), mask=torch.tensor([[1, 0, 0], [1, 0, 1]]).bool()),
                   DistillBatch(torch.randn(1, 2, 5), mask=torch.tensor([[0, 1]]).bool())]
        logits = torch.cat([teacher(b.inputs)['logits'][b.mask] for b in batches]).double()
        student = self.model.eval()
        predictions = torch.cat([student(b.inputs)[b.mask] for b in batches]).double()
        expected = F.kl_div((predictions / 2).log_softmax(-1), (logits / 2).softmax(-1),
                            reduction='batchmean').item()
        calls = []

        def adapt(model, batch):
            output = model(batch.inputs)
            if isinstance(model, Teacher):
                calls.append(True)
                output = output['logits']
            return output.masked_fill(~batch.mask.unsqueeze(-1), math.nan)

        ev = MiCoEval(student, objective='kl', calibration=iter(batches), teacher=teacher,
                      forward_fn=adapt, cache_teacher=False, temperature=2.)
        with torch.no_grad():
            teacher.weight.zero_()
        for batch in batches:
            batch.mask.zero_()
        result = ev.distill_metrics(self.fp)
        self.assertAlmostEqual(result['loss'], expected, places=12)
        self.assertEqual((result['positions'], result['samples']), (4, 3))
        self.assertEqual(len(calls), 4)  # two batches each for INT8 and FP
        self.assertTrue(teacher.training)

    def test_masked_cosine_and_objective_switch(self):
        x = self.x[None]
        mask = torch.tensor([[1, 0, 0, 1, 0, 0, 0]]).bool()
        ev = MiCoEval(self.model, objective='kl', calibration=DistillBatch(x, mask=mask))
        ev.set_eval('cosine')
        score = ev.eval([2] * 4)
        a = self.model.eval()(x)[mask].double()
        b = ev.model(x)[mask].double()
        self.assertAlmostEqual(score, F.cosine_similarity(a, b).mean().item() - 1., places=12)
        self.assertEqual(ev.distill_metrics(self.fp)['cosine'], 1.)
        ev.set_eval('kl')
        self.assertEqual(ev.eval(self.int8), ev.baseline_score)

    def test_reject_implicit_labels_bad_masks_and_bad_outputs(self):
        x = self.x
        labels = torch.zeros(len(x), dtype=torch.long)
        for bad in (None, [], (x, labels), [(x, labels)], [[x, labels]], [{'inputs': x, 'labels': labels}],
                    DistillBatch(x[:0]), DistillBatch(x, mask=labels),
                    DistillBatch(x, mask=torch.zeros(len(x), 1, dtype=torch.bool)),
                    DistillBatch(x, mask=torch.ones(len(x), 1, dtype=torch.bool))):
            with self.assertRaises((ValueError, TypeError)):
                MiCoEval(self.model, objective='kl', calibration=bad)
        for adapt in (lambda m, b: {'logits': m(b.inputs)}, lambda m, b: m(b.inputs)[0],
                      lambda m, b: m(b.inputs).long(),
                      lambda m, b: m(b.inputs) + math.inf):
            with self.assertRaises(ValueError):
                MiCoEval(self.model, objective='kl', calibration=x, forward_fn=adapt)
        with self.assertRaisesRegex(ValueError, 'same shape'):
            MiCoEval(self.model, objective='kl', calibration=x, teacher=nn.Linear(5, 4))
        with self.assertRaisesRegex(ValueError, 'temperature'):
            MiCoEval(self.model, objective='cosine', calibration=x, temperature=2.)

    def test_checkpoint_and_existing_accuracy_cache_are_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'results.json'
            ckpt = Path(tmp) / 'weights.pt'
            torch.save({'model': self.model.state_dict()}, ckpt)
            labels = self.model.eval()(self.x).argmax(-1)
            old = MiCoEval(deepcopy(self.model), 1, None, [(self.x, labels)], ckpt, output_json=path)
            acc = old.eval(self.int8)
            self.assertEqual((old.fp_acc, old.baseline_acc), (1., acc))
            trace = json.loads(path.read_text())
            trace['8,8,8,8']['kl'] = -1234.
            path.write_text(json.dumps(trace))
            before = path.read_bytes()
            other = TinyNet()
            ev = MiCoEval(other, pretrained_model=ckpt, objective='kl', calibration=self.x,
                          output_json=path)
            self.assertEqual(ev.eval(self.int8), ev.baseline_score)
            self.assertEqual(ev.eval(self.fp), 0.)
            with self.assertRaisesRegex(ValueError, 'cache'):
                ev.eval(self.int8, offline=True)
            changed = MiCoEval(other, objective='kl', calibration=self.x + 1, teacher=self.model,
                               output_json=path)
            self.assertNotEqual(changed.eval(self.int8), ev.baseline_score)
            self.assertEqual(before, path.read_bytes())
            self.assertEqual(old.eval(self.int8, offline=True), acc)

    def test_real_search_maximizes_negative_loss_including_feasible_starts(self):
        random.seed(7)
        np.random.seed(7)
        ev = MiCoEval(self.model, objective='kl', calibration=self.x)
        budget = ev.eval_bops(self.int8) / 2
        for objective in ('kl', 'cosine'):
            searcher = MiCoSearcher(ev, n_inits=4, qtypes=[2, 8], rf_n_estimators=8)
            best, score = searcher.search(3, objective, 'bops', budget)
            self.assertEqual(len(searcher.sampled_y), 7)
            self.assertLessEqual(ev.constr(best), budget)
            feasible = [y for x, y in zip(searcher.sampled_X, searcher.sampled_y) if ev.constr(x) <= budget]
            self.assertLess(score, 0.)
            self.assertEqual(score, max(feasible))
            self.assertEqual(score, -ev.distill_metrics(best)['loss'])
            self.assertEqual(searcher.best_trace, sorted(searcher.best_trace))
            self.assertEqual(searcher.best_trace[-1], score)
            self.assertEqual(searcher.search(0, objective, 'bops', ev.eval_bops([2] * 4))[0], [2] * 4)

    def test_binary_grid_and_exhausted_feasible_pool(self):
        ev = MiCoEval(self.model, objective='kl', calibration=self.x)
        search = MiCoSearcher(ev, n_inits=3, qtypes=[4, 8], rf_n_estimators=8)
        # Exactly the minimum scheme and four single-bitwidth upgrades fit.
        budget = ev.eval_bops([8, 4, 4, 4])
        _, best = search.search(10, 'kl', 'bops', budget)
        self.assertEqual(len(search.sampled_y), 5)
        self.assertEqual(len(set(map(tuple, search.sampled_X))), 5)
        self.assertEqual(best, max(search.sampled_y))
        with self.assertRaisesRegex(ValueError, 'constraint'):
            search.search(1, 'kl', 'bops', 1)

    def test_low_budget_below_roi_in_large_space(self):
        np.random.seed(17)
        model = from_torch(nn.Sequential(*(nn.Linear(5, 5) for _ in range(7))))
        ev = MiCoEval(model, objective='kl', calibration=self.x)
        search = MiCoSearcher(ev, n_inits=3, qtypes=[2, 8], rf_n_estimators=8)
        budget = ev.eval_bops([8] * ev.dim) * .15  # 2**14 candidates, ROI grows past .15
        best, score = search.search(3, 'kl', 'bops', budget)
        self.assertEqual(len(search.best_trace), 3)
        self.assertLessEqual(ev.constr(best), budget)
        self.assertEqual(score, ev.eval(best))


if __name__ == '__main__':
    unittest.main()
