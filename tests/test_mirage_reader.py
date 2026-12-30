"""Offline Mirage reader checks, with optional real-weight and SDK tests."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from MiCoCact import MirageArchive, _mirage_layout, _MIRAGE_MANIFEST
from models.MirageGrounding import resize
from models.MirageReader import MirageReader, _strip
from needle_ref import _silu, zcrmsnorm


_FULL = (0, 0, 1000, 1000)


def _fixture():
    # Generate just the reader records, without needing a .cact or SDK.
    cfg = SimpleNamespace(vocab_size=8299, out_vocab=8299, d_model=512, num_layers=8,
                          num_heads=8, qk_head_dim=48, v_head_dim=64, qkv_conv_taps=3,
                          hada_n=512, max_seq_len=1536)
    rng = np.random.default_rng(281)
    weights = {name: rng.normal(0, .08, shape).astype(np.float32)
               for name, _, shape in _mirage_layout(cfg, _MIRAGE_MANIFEST)
               if name.startswith('reader/')}
    weights['reader/alphabet'] = np.arange(306, dtype=np.float32) + ord('A')
    return SimpleNamespace(f32=weights.__getitem__)


def _reference(archive, pixels):
    """NHWC patches in archive order; no PyTorch convolutions or state dict."""
    def weight(key):
        return archive.f32('reader/' + key)

    x = pixels.astype(np.float32) / 127.5 - 1
    for i, stride in enumerate((2, 2, 1, 1)):
        h, w, _ = x.shape
        pad = np.pad(x, ((1, 1), (1, 1), (0, 0)))
        patches = np.stack([pad[y:y+h:2, col:col+w:stride]
                            for y in range(3) for col in range(3)], axis=-2)
        if not i:
            x = patches.reshape(*patches.shape[:2], 27) @ weight('w0')
        else:
            x = (patches * weight(f'dw_{i-1}')).sum(-2) @ weight(f'pw_{i-1}/kernel').T
        x = _silu(zcrmsnorm(x, weight(f'stage_norm_{i}/scale')))
    x = x.mean(0)
    for i in range(4):
        pad = np.pad(zcrmsnorm(x, weight(f'norm_{i}/scale')), ((2, 2), (0, 0)))
        mixed = sum(tap * pad[j:j+len(x)] for j, tap in enumerate(weight(f'mix_{i}')))
        value, gate = np.split(mixed @ weight(f'up_{i}/kernel').T, 2, axis=-1)
        x += (value * _silu(gate)) @ weight(f'down_{i}/kernel').T
    return zcrmsnorm(x, weight('final_norm/scale')) @ weight('out/kernel').T + weight('out/bias')


class TestMirageReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _fixture()
        cls.reader = MirageReader.from_archive(cls.archive).eval()

    @torch.inference_mode()
    def test_convolutions_norm_glu_and_logits(self):
        pixels = np.random.default_rng(12).integers(256, size=(48, 81, 3), dtype=np.uint8)
        actual = self.reader(torch.from_numpy(pixels))
        self.assertEqual(actual.shape, (21, 307))
        np.testing.assert_allclose(actual.numpy(), _reference(self.archive, pixels),
                                   rtol=3e-5, atol=1e-5)

    def test_crop_rounding_and_degenerate_boxes(self):
        rgb = np.random.default_rng(31).integers(256, size=(201, 401, 3), dtype=np.uint8)
        # Source bounds [80.2, 40.2, 240.6, 100.5] must expand outwards.
        actual = _strip(rgb, [200, 200, 600, 500])
        np.testing.assert_array_equal(actual, resize(rgb[40:101, 80:241], 48, 127))
        for w, used in ((13, 6), (15, 8)):  # 6.5 and 7.5 round to even
            self.assertEqual(_strip(rgb[:96, :w], _FULL).shape, (48, used, 3))
        self.assertEqual(self.reader.read(rgb, [10, 20, 10, 35]), '')
        self.assertEqual(self.reader.frame_logits(rgb, [0, 0, 100, 0]).shape, (0, 307))
        for box in ([1, 2], [0, 0, 1001, 600], [0, 0, 1, np.nan]):
            with self.assertRaises(ValueError):
                self.reader.read(rgb, box)
        with self.assertRaises(ValueError):
            self.reader.read(rgb.astype(np.float32), _FULL)
        with self.assertRaisesRegex(ValueError, '65536'):
            self.reader.read(np.zeros((1, 1366, 3), np.uint8), _FULL)

    @torch.inference_mode()
    def test_retained_logits_equal_whole_padded_strip(self):
        rng = np.random.default_rng(10)
        for width, padded in ((1, 320), (320, 320), (321, 544), (544, 544), (545, 768), (1200, 1216)):
            with self.subTest(width=width):
                strip = rng.integers(256, size=(48, width, 3), dtype=np.uint8)
                full = np.pad(strip, ((0, 0), (0, padded - width), (0, 0)), constant_values=127)
                expected = self.reader(torch.from_numpy(full))[:(width + 3) // 4]
                torch.testing.assert_close(self.reader.frame_logits(strip, _FULL), expected,
                                           atol=1e-5, rtol=3e-5)

    def test_ctc_keeps_previous_label_and_blank_across_seams(self):
        scores = torch.zeros(3, 80, 307)
        # Keep [0:68], [12:68], [12:25]. A spans the first seam; a blank
        # at the second seam separates two Bs. Discard every C in the margins.
        scores[0, 66:68, 1] = scores[1, 12, 1] = 1
        scores[1, 67, 2] = scores[2, 13, 2] = 1
        scores[:2, 68:, 3] = scores[1:, :12, 3] = scores[2, 25:, 3] = 1
        with patch.object(self.reader, 'forward', side_effect=list(scores)):
            self.assertEqual(self.reader.read(np.zeros((48, 545, 3), np.uint8), _FULL), 'ABB')

    def test_rejects_invalid_unicode(self):
        archive = _fixture()
        archive.f32('reader/alphabet')[20] = 0xd800
        with self.assertRaisesRegex(ValueError, 'alphabet'):
            MirageReader.from_archive(archive)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/cactus'
WEIGHTS = CACHE / 'mirage.cact'
SDK = CACHE / 'venv/bin/python'


@unittest.skipUnless(WEIGHTS.is_file(), 'requires local Mirage weights')
class TestRealMirageReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.font = ImageFont.truetype('DejaVuSans.ttf', 44)
        except OSError:
            raise unittest.SkipTest('requires the DejaVu Sans font')
        cls.reader = MirageReader.from_archive(MirageArchive(WEIGHTS)).eval()

    def test_rendered_short_repeated_and_long_lines(self):
        for text in ('HELLO', 'bookkeeper', 'éclair', 'HELLO WORLD 2026', '1234567890' * 5):
            with self.subTest(text=text):
                l, t, r, b = self.font.getbbox(text)
                image = Image.new('RGB', (r - l + 12, b - t + 10), 'white')
                ImageDraw.Draw(image).text((6 - l, 5 - t), text, 'black', font=self.font)
                self.assertEqual(self.reader.read(np.asarray(image), _FULL), text)

    @unittest.skipUnless(SDK.is_file() and (CACHE / 'libcactus.so').is_file(),
                         'requires the local pinned Mirage SDK and engine')
    def test_sdk_reader_at_reported_boxes(self):
        image = Image.new('RGB', (1024, 440), 'white')
        draw = ImageDraw.Draw(image)
        font = self.font.font_variant(size=60)
        for i, line in enumerate(('HELLO', 'Cactus 123', 'bookkeeper', 'Hello World 2026')):
            draw.text((48, 30 + i * 100), line, 'black', font=font)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'text.png'
            image.save(path)
            request = {'image': str(path), 'options': {'sections': ['text'], 'fields': ['bbox', 'score']}}
            result = subprocess.check_output(
                [str(SDK), '-m', 'mico_cactus', 'run', 'mirage', 'describe', '--json', json.dumps(request)],
                cwd=ROOT, env=dict(os.environ, HF_HUB_OFFLINE='1', CACTUS_TELEMETRY='0'), text=True)
        lines = json.loads(result)['result']['text']
        self.assertIn('HELLO', [line['string'] for line in lines])
        for line in lines:
            with self.subTest(box=line['bbox']):
                self.assertEqual(self.reader.read(np.asarray(image), line['bbox']), line['string'])
