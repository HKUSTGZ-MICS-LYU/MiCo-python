"""Image input, prefix alignment, archive mapping and byte-budget regressions."""

import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from PIL import Image
import torch

from MiCoCact import CactIndex, MirageArchive, WhistleArchive, _REC_BYTES, cq_tensor
from mico_cactus.artifacts import file_sha256, verify
from mico_cactus.distill import Distillation
from mico_cactus.evaluate import search_cq
from mico_cactus.policy import MiragePolicy
from mico_cactus.variants import MirageMaster, VariantBank
from mico_cactus.vision import _description, _rle, run_mirage


class TestImageTargets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.inputs = self.root / 'cal.jsonl'
        self.inputs.write_text('{"image":"a.png"}\n')
        for filename, size in [('a.png', (96, 48)), ('b.bmp', (96, 48)), ('c.png', (48, 96))]:
            Image.new('RGB', size, (128, 128, 128)).save(self.root / filename)
        pieces = (b'<pad>', b'</s>', b'<s>', b'<unk>', b'a', b'<|en|>')
        raw = struct.pack('<5IBB2x', len(pieces), 0, 1, 2, 3, 0, 0)
        for i, piece in enumerate(pieces):
            raw += struct.pack('<fBH', 0., 2 if i < 4 else 0, len(piece)) + piece
        self.source = SimpleNamespace(family='mirage', config=SimpleNamespace(max_seq_len=16),
                                      blob={'tokenizer': raw}.__getitem__)

    def test_only_image_paths_and_distinct_model_inputs(self):
        other = self.root / 'other.jsonl'
        for row in ({'image': 'a.png', 'target': 'answer'}, {'audio': 'a.png'}, {'image': ''}):
            other.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                Distillation(self.source, 'kl', other)
        other.write_text('{"image":"b.bmp"}\n')
        with self.assertRaisesRegex(ValueError, 'overlap'):
            Distillation(self.source, 'kl', self.inputs, holdout=other)
        # Even an all-grey canvas has a valid extent that must enter its identity.
        other.write_text('{"image":"c.png"}\n')
        model = Mock(return_value=torch.ones(128, 2))
        with patch('mico_cactus.distill._model', return_value=(model, None)):
            distill = Distillation(self.source, 'cosine', self.inputs, holdout=other)
            result = distill.score(self.source)
            self.assertEqual(result['positions'], 128)
            self.assertEqual(result['worst_cell_cosine'], 1.)
            self.assertNotIn('holdout', distill.cache)
            self.assertEqual(model.call_args.args[1], (256, 512))

    def test_kl_skips_language_and_rebuilds_student_memory(self):
        # A student changes the conditional language logits and loses a box.
        # Force teacher tokens, including a reference, and compare all output
        # channels, but never use the language prompt as a prediction target.
        def pair(count):
            enc = Mock(return_value=(torch.ones(2 + count, 3), {'objects': [{}] * count, 'regions': []}))
            logits = torch.zeros(1, 3, 8)
            logits[0, 0, 4] = count * 100.
            dec = Mock(bos=2, eos=1, languages=('en',), return_value=logits)
            dec.generate.return_value = [5, 6, 1]
            return enc, dec

        teacher, student = pair(1), pair(0)
        with patch('mico_cactus.distill._model', side_effect=[teacher, student, student]):
            distill = Distillation(self.source, 'kl', self.inputs, max_new=4)
            result = distill.score(self.source)
            self.assertEqual((result['kl'], result['positions'], result['teacher_truncated']), (0., 2, 0))
            student[1].return_value[0, 1, 7] = 5.
            self.assertGreater(distill.score(self.source)['kl'], 0.)
        self.assertEqual(teacher[0].call_count, 1)
        self.assertEqual(teacher[1].generate.call_args.kwargs['num_detections'], 1)
        self.assertEqual(student[0].call_count, 2)
        student[1].generate.assert_not_called()
        tokens, memory = student[1].call_args.args
        self.assertEqual(tokens.tolist(), [[2, 5, 6]])
        self.assertEqual(memory.shape[0], 2)

    def test_compact_body_and_column_major_masks(self):
        self.assertEqual(_description('<think>unfinished'), '')
        self.assertEqual(_description('<think>...</think>\nE1 sign *<det:0>'), 'E1 sign *<det:0>')
        self.assertEqual(_description('S background=white'), 'S background=white')
        mask = torch.tensor([[True, True, False], [True, False, True]])
        self.assertEqual(_rle(mask), {'size': [2, 3], 'counts': [0, 3, 2, 1]})
        self.assertEqual(_rle(~mask)['counts'], [3, 2, 1])
        self.assertEqual(_rle(torch.zeros_like(mask))['counts'], [6])
        for kwargs in (dict(task='extract'), dict(task='ocr', masks=True), dict(task='detect', language='en')):
            with self.assertRaises(ValueError):
                run_mirage(None, None, **kwargs)


CACHE = Path(__file__).resolve().parents[1] / 'data/cactus'


@unittest.skipUnless((CACHE / 'mirage.cact').is_file(), 'requires the pinned Mirage archive')
class TestMirageSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = MirageArchive(verify('mirage', CACHE))

    def test_pinned_directory_and_tampered_tail(self):
        a = self.archive
        self.assertEqual((len(a.names), len(set(a.names)), a.check()), (806, 806, []))
        with self.assertRaisesRegex(ValueError, 'whistle required'):
            WhistleArchive(a.path)
        bad = bytearray(a.raw)
        struct.pack_into('<f', bad, a.record('vision.manifest')['offset'] + 20 * 4, 65.)
        with self.assertRaisesRegex(ValueError, 'Mirage manifest'):
            CactIndex(bad)
        for name in ('dense/edge/kernel', 'reader/mix_3'):
            bad = bytearray(a.raw)
            r = a.record(name)
            # Same byte count, wrong orientation; generic bounds checks alone pass.
            pos = a.header['directory_offset'] + r['index'] * _REC_BYTES
            struct.pack_into('<2I', bad, pos + 4, *reversed(r['shape']))
            with self.assertRaisesRegex(ValueError, f"tensor {r['index']}"):
                CactIndex(bad)

    def test_tight_budget_and_lossless_release_export(self):
        a = self.archive
        p = MiragePolicy(a)
        self.assertEqual((len(p.knobs), len(p.frozen)), (33, 12))
        self.assertTrue(all(k.startswith('reader/') for k in p.frozen))
        self.assertEqual(p.size([2] * len(p.knobs)), 20450467)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'winner.cact'
            bank = VariantBank(a, p, root)
            self.assertEqual(bank.export(path, p.bits(p.source)).raw, a.raw)
            self.assertEqual(file_sha256(path), file_sha256(a.path))
            for opts in (dict(budget=20450466), dict(depth=8, budget=a.size),
                         dict(budget=a.size - 1, objective='cosine')):
                args = dict(family='mirage', objective='kl', calibration='unused')
                with self.assertRaises(ValueError):
                    search_cq(a.path, root / 'invalid.cact', **(args | opts))
            self.assertFalse((root / 'invalid.cact').exists())

    def test_real_prompt_truncation_masks_and_teacher_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = Image.new('RGB', (512, 512), 'white')
            img.paste('red', (120, 120, 392, 392))
            img.save(root / 'square.png')
            r = run_mirage(self.archive, root / 'square.png', masks=True, max_new=1)
            self.assertTrue(r['truncated'])
            self.assertEqual(r['description'], '')
            self.assertEqual(r['image_size'], [512, 512])
            mask = r['objects'][0]['mask']
            self.assertEqual(sum(mask['counts']), 512 ** 2)
            self.assertGreater(sum(mask['counts'][1::2]), 40000)
            inputs = root / 'cal.jsonl'
            inputs.write_text('{"image":"square.png"}\n')
            scorer = Distillation(self.archive, 'kl', inputs, language='en', max_new=2)
            metrics = scorer.score(self.archive)
            self.assertEqual((metrics['positions'], metrics['teacher_truncated']), (2, 1))
            self.assertEqual((metrics['kl'], metrics['top1_agreement']), (0., 1.))

    @unittest.skipUnless((CACHE / 'mirage.safetensors').is_file(), 'requires Mirage FP32')
    def test_master_map_and_feature_only_search(self):
        a = self.archive
        ckpt = verify('mirage-master', CACHE)
        master = MirageMaster(a.path, ckpt)
        policy = MiragePolicy(a, encoder_only=True)
        self.assertEqual((len(policy.knobs), len(policy.frozen)), (12, 103))
        self.assertEqual(set(master.matrices), set(policy.bits(policy.source)))
        for name in ('top_7/self_attn/k_proj/kernel', 'slot_pool/kernel',
                     'reader/up_3/kernel', 'layer04.cross.v_proj', 'mhc_phi_pre'):
            self.assertEqual(cq_tensor(name, master.f32(name), a.record(name)['bits']).blob, a.blob(name))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (48, 96), 'white').save(root / 'test.png')
            inputs = root / 'cal.jsonl'
            inputs.write_text('{"image":"test.png"}\n')
            result = search_cq(a.path, root / 'out.cact', family='mirage', objective='cosine',
                               calibration=inputs, budget=a.size, checkpoint=ckpt, n_inits=1, n_iter=0)
            self.assertEqual(result['calibration_loss'], 0.)
            self.assertEqual(result['trials'][0]['positions'], 128)
            self.assertEqual(result['sha256'], file_sha256(a.path))
