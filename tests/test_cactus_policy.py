"""Exercise Needle budgets against real exports, without a downloaded checkpoint."""

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from MiCoCact import CactArchive, slice_archive
from MiCoNeedleGen import archive_bit_map, export_cact
from mico_cactus.policy import CactusEvaluator, NeedlePolicy
from models.Needle import NeedleTiny, SimpleAttentionNetwork


class TestNeedlePolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.tmp = Path(directory.name)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            cls.model = NeedleTiny()
        path = cls.tmp / "source.cact"
        export_cact(cls.model, path, tokenizer=b"odd-sized RAW")
        cls.archive = CactArchive(path)
        cls.policy = NeedlePolicy(cls.archive)

    def test_each_knob_changes_export_and_reloaded_parameters(self):
        p = self.policy
        groups = {"embedding": 1, "block00": 5, "block01": 5,
                  "mhc": 3, "engram0": 3, "head": 3}
        self.assertEqual(set(p.knobs), set(groups))
        self.assertEqual(p.size(p.source), self.archive.size)
        original = archive_bit_map(self.archive.path)
        self.assertEqual(p.bits(p.source), original)
        reference = SimpleAttentionNetwork.from_archive(self.archive)
        path = self.tmp / "changed.cact"
        for i, knob in enumerate(p.knobs):
            with self.subTest(knob=knob):
                scheme = list(p.source)
                scheme[i] = 6 - scheme[i]
                widths = p.bits(scheme)
                changed = {n for n in original if original[n] != widths[n]}
                self.assertEqual(len(changed), groups[knob])
                export_cact(self.model, path, source_archive=self.archive, per_tensor_bits=widths)
                self.assertEqual(p.size(scheme), path.stat().st_size)
                self.assertNotEqual(p.size(scheme), self.archive.size)
                self.assertEqual(archive_bit_map(path), widths)
                loaded = SimpleAttentionNetwork.from_archive(path)
                self.assertNotEqual(loaded.cq_bits, reference.cq_bits)
                # Every logical parameter driven by a changed physical CQ record
                # must differ, including the tied embedding and stacked mHC maps.
                affected = {n for n, bits in loaded.cq_bits.items() if bits != reference.cq_bits[n]}
                self.assertEqual(len(affected), 6 if knob == "mhc" else groups[knob])
                parameters = dict(loaded.named_parameters())
                for name in affected:
                    key = name if name in parameters else name + ".weight"
                    self.assertFalse(torch.equal(loaded.get_parameter(key), reference.get_parameter(key)))

    def test_unmapped_cq_is_frozen(self):
        # Simulate a backend which can only alter the embedding.
        with patch("mico_cactus.policy._knob", side_effect=lambda n: n if n == "embedding" else None):
            restricted = NeedlePolicy(self.archive)
        self.assertEqual(restricted.knobs, ("embedding",))
        expected = archive_bit_map(self.archive.path)
        expected["embedding"] = 2
        self.assertEqual(restricted.bits([2]), expected)
        path = self.tmp / "embedding.cact"
        export_cact(self.model, path, source_archive=self.archive, per_tensor_bits=expected)
        self.assertEqual(restricted.size([2]), path.stat().st_size)

    def test_already_mixed_group_keeps_source_widths(self):
        path = self.tmp / "mixed.cact"
        export_cact(self.model, path, bits=2, per_tensor_bits={"layer00.q_proj": 4},
                    source_archive=self.archive)
        p = NeedlePolicy(CactArchive(path))
        self.assertEqual(p.bits(p.source), archive_bit_map(path))
        self.assertEqual(p.size(p.source), path.stat().st_size)

    def test_rejects_bad_widths_and_lengths(self):
        p = self.policy
        for bad in (None, p.source[:-1], p.source + (2,),
                    *((v,) + p.source[1:] for v in (3, 5, 2.5, "2", True))):
            with self.subTest(scheme=bad), self.assertRaises(ValueError):
                p.bits(bad)
            with self.assertRaises(ValueError):
                p.size(bad)
        path = self.tmp / "cq3.cact"
        export_cact(self.model, path, bits=3, source_archive=self.archive)
        with self.assertRaisesRegex(ValueError, "CQ2/CQ4"):
            NeedlePolicy(CactArchive(path))

    def test_recheck_initial_points_and_cache(self):
        p = self.policy
        seen = []

        def score(widths):
            seen.append(widths)
            return sum(widths.values())

        ev = CactusEvaluator(p, score)
        ev.eval([4] * ev.dim)
        with self.assertRaisesRegex(ValueError, "no scored scheme"):
            ev.best_feasible(self.archive.size)
        initial = ev.eval(p.source)
        self.assertEqual(ev.eval(np.array(p.source)), initial)
        self.assertEqual(seen, [p.bits((4,) * ev.dim), p.bits(p.source)])
        self.assertEqual(ev.best_feasible(self.archive.size), (p.source, initial))
        with self.assertRaises(ValueError):
            ev.set_eval("loss")
        with self.assertRaises(ValueError):
            ev.set_constraint("latency")
        with self.assertRaisesRegex(ValueError, "finite"):
            CactusEvaluator(p, lambda _: float("nan")).eval(p.source)

    def test_tight_budget_and_seeded_search(self):
        p = self.policy
        ev = CactusEvaluator(p, lambda widths: -sum(widths.values()))
        cheapest = (2,) * ev.dim
        minimum = p.size(cheapest)
        with self.assertRaisesRegex(ValueError, f"minimum {minimum}"):
            ev.search(minimum - 1)
        self.assertFalse(ev.scores)
        self.assertEqual(ev.search(minimum)[0], cheapest)
        self.assertEqual(len(ev.scores), 1)
        # MiCoSearcher normally ignores initial scores in its final selection.
        # Here the first point is optimal and no over-budget point may be scored.
        with contextlib.redirect_stdout(io.StringIO()):
            winner, score = ev.search(self.archive.size, n_inits=3, n_iter=2, seed=7)
        self.assertEqual(len(ev.scores), 5)
        self.assertTrue(all(ev.constr(s) <= self.archive.size for s in ev.scores))
        self.assertEqual((winner, score), (cheapest, ev.scores[cheapest]))

    def test_published_archive_and_slice_if_available(self):
        src = ROOT / "data/needle/needle3.cact"
        if not src.is_file():
            self.skipTest("no local Needle 3 archive")
        short = self.tmp / "slice.cact"
        slice_archive(src, 8, short)
        for path, count, size in ((src, 28, 35335380), (short, 13, 16155796)):
            with self.subTest(path=path):
                p = NeedlePolicy(CactArchive(path))
                self.assertEqual(len(p.knobs), count)
                self.assertEqual(p.bits(p.source), archive_bit_map(path))
                self.assertEqual(p.size(p.source), path.stat().st_size)
                self.assertEqual(p.size(p.source), size)


if __name__ == "__main__":
    unittest.main()
