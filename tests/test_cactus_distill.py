"""Unlabeled search regression tests: no downloaded weights, SDK or labels."""

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import wave

import torch

from examples.needle_make_fixture import TINY, _build_tensors
from MiCoCact import CactArchive, CactConfig, write_cact
from mico_cactus.artifacts import file_sha256
from mico_cactus.audio import load_pcm
from mico_cactus.distill import Distillation, _distances, _log_probs
from mico_cactus.evaluate import search_cq
from mico_cactus.policy import NeedlePolicy


class TestDistances(unittest.TestCase):
    def test_forward_kl_not_reverse_or_vocab_mean(self):
        teacher = torch.tensor([[.8, .2], [.5, .5]], dtype=torch.float64)
        student = torch.tensor([[.3, .7], [.5, .5]], dtype=torch.float64)
        expected = .8 * math.log(.8 / .3) + .2 * math.log(.2 / .7)
        for t in (0.25, 1., 3.):
            ref = _log_probs(teacher.log() * t, t)
            got = _distances(ref, student.log() * t, 'kl', t)
            self.assertAlmostEqual(got[0].item(), expected, places=12)
            self.assertEqual(got[1].item(), 0.)
        x = torch.tensor([[10000., -10000.]])
        self.assertEqual(_distances(_log_probs(x, 1), -x, 'kl', 1).item(), 20000.)

    def test_cosine_is_per_frame_and_handles_zeros(self):
        a = torch.tensor([[1., 2.], [0., 0.], [0., 0.], [-1., 0.]])
        b = torch.tensor([[5., 10.], [0., 0.], [1., 0.], [1., 0.]])
        torch.testing.assert_close(_distances(a, b, 'cosine', 1.),
                                   torch.tensor([0., 0., 1., 2.], dtype=torch.float64))

    def test_reject_misaligned_nonfinite_or_empty(self):
        a = torch.zeros(3, 2)
        for temp in (0., -1., math.inf, math.nan):
            with self.assertRaisesRegex(ValueError, 'temperature'):
                _log_probs(a, temp)
        for b in (a[:1], a[:0], a.T, a[None], a + math.nan, a + math.inf):
            with self.assertRaises(ValueError):
                _distances(a, b, 'kl', 1.)

    def test_wav_must_be_untruncated_16k_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'audio.wav'
            for rate, channels, length in ((8000, 1, 10), (16000, 2, 10), (16000, 1, 0),
                                           (16000, 1, 480001), (16000, 1, 4)):
                with wave.open(str(path), 'wb') as wav:
                    wav.setparams((channels, 2, rate, 0, 'NONE', ''))
                    wav.writeframes(b'\x00\x80' * length)
                if length == 4:
                    torch.testing.assert_close(load_pcm(path), -torch.ones(4))
                    path.write_bytes(path.read_bytes()[:-2])
                with self.assertRaises(ValueError):
                    load_pcm(path)


class TestTeacherSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cfg = CactConfig(**TINY)
        pieces = [b'<pad>', b'</s>', b'<s>', b'<unk>', b'a', b'b']
        raw = struct.pack('<5IBB2x', len(pieces), 0, 1, 2, 3, 0, 0)
        for i, piece in enumerate(pieces):
            raw += struct.pack('<fBH', 0., 2 if i < 4 else 0, len(piece)) + piece
        src = cls.root / 'release.cact'
        write_cact(src, cfg, _build_tensors(cfg), raw)
        cls.source = CactArchive(src)
        cls.calibration = cls.root / 'calibration.jsonl'
        cls.calibration.write_text('{"text":"aba"}\n{"tokens":[2,5]}\n')
        cls.holdout = cls.root / 'holdout.jsonl'
        cls.holdout.write_text('{"text":"ba"}\n')

    def test_teacher_cached_and_no_prompt_padding_or_holdout(self):
        distill = Distillation(self.source, 'kl', self.calibration, holdout=self.holdout)
        decoder = distill.teacher[1]
        with patch.object(decoder, 'forward', wraps=decoder.forward) as forward:
            for _ in range(2):
                result = distill.score(self.source)
                self.assertEqual((result['kl'], result['top1_agreement'], result['positions']), (0., 1., 5))
            self.assertEqual(forward.call_count, 2)
            self.assertNotIn('holdout', distill.cache)
            self.assertEqual(distill.score(self.source, 'holdout')['positions'], 2)
            self.assertEqual(forward.call_count, 3)
        with patch.object(self.source, 'blob', return_value=b'other vocabulary'):
            with self.assertRaisesRegex(ValueError, 'same tokenizer'):
                distill.score(self.source)

    def test_rollout_skips_prompt_logits_and_stops_at_eos(self):
        distill = Distillation(self.source, 'kl', self.calibration, max_new=3)
        with torch.inference_mode():
            result = distill.score(self.source)
            self.assertEqual(result['kl'], 0.)
            self.assertLessEqual(result['positions'], 6)
            teacher = distill.teacher[1]
            pred = torch.zeros(1, 3, 128)
            pred[0, -1, distill.tokenizer.eos] = 10
            with patch.object(teacher, 'forward', return_value=pred) as forward:
                ref = distill._reference(torch.tensor([[2, 4, 5]]))
                self.assertEqual(ref.target.shape, (1, 128))
                self.assertFalse(ref.truncated)
                self.assertEqual(forward.call_count, 1)

    def test_input_contract_and_no_holdout_leakage(self):
        bad = self.root / 'invalid.jsonl'
        for row in (None, {}, {'text': ''}, {'text': 'a', 'label': 1}, {'tokens': [2, 0]},
                    {'tokens': [-1]}, {'tokens': [128]}, {'tokens': [True]}, {'tokens': [2] * 33}):
            bad.write_text(json.dumps(row))
            with self.subTest(row=row), self.assertRaises(ValueError):
                Distillation(self.source, 'kl', bad)
        bad.write_text('{"tokens":[4,5,4]}\n')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            Distillation(self.source, 'kl', self.calibration, holdout=bad)
        bad.write_text('')
        with self.assertRaisesRegex(ValueError, 'empty'):
            Distillation(self.source, 'kl', bad)

    def test_negative_loss_is_maximized_and_probe_frozen(self):
        policy = NeedlePolicy(self.source, freeze_head=True)
        self.assertEqual(len(policy.frozen), 3)
        self.assertNotIn('head', policy.knobs)
        dst = self.root / 'winner.cact'
        kwargs = dict(family='needle3', objective='kl', calibration=self.calibration,
                      holdout=self.holdout, budget=self.source.size, n_inits=3, n_iter=2, seed=7)
        with patch('mico_cactus.evaluate._score_in_worker', side_effect=AssertionError('no SDK')):
            result = search_cq(self.source.path, dst, **kwargs)
        self.assertEqual(len(result['trials']), 5)
        self.assertGreater(result['trials'][0]['loss'], 0)
        self.assertEqual(result['calibration_loss'], 0.)
        self.assertEqual(result['holdout']['loss'], 0.)
        self.assertEqual(result['sha256'], file_sha256(self.source.path))
        self.assertEqual(dst.read_bytes(), self.source.raw)
        self.assertTrue(all(t['bytes'] <= self.source.size for t in result['trials']))
        with self.assertRaises(FileExistsError):
            search_cq(self.source.path, dst, **kwargs)

    def test_invalid_search_never_publishes(self):
        out = self.root / 'unsafe.cact'
        for kwargs in ({'teacher': 'master'}, {'objective': 'cosine'}, {'budget': 1},
                       {'calibration': None}, {'holdout': self.calibration}, {'temperature': math.inf}):
            opts = dict(family='needle3', objective='kl', calibration=self.calibration, budget=self.source.size)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                search_cq(self.source.path, out, **(opts | kwargs))
            self.assertFalse(out.exists())
