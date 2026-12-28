"""Mirage mask geometry, local coefficients and optional pinned SDK oracle."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from MiCoCact import MirageArchive
from models.Mirage import MirageEncoder, stage_mask
from models.MirageGrounding import MirageGrounding, letterbox
from models.MirageMasks import MirageMasks


class TestMirageMasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(217)
            cls.head = MirageMasks().eval()

    @torch.inference_mode()
    def test_local_coefficients_match_full_grid_including_edges(self):
        x = torch.randn(6, 9, 128, generator=torch.Generator().manual_seed(3))
        y, xidx = torch.meshgrid(torch.arange(6), torch.arange(9), indexing='ij')
        actual = self.head._coefficients(x, xidx.flatten(), y.flatten())
        torch.testing.assert_close(actual, self.head.coef(x).flatten(0, 1))

    @torch.inference_mode()
    def test_centre_support_and_empty_input(self):
        # All logits are exactly zero. At threshold 0.5 this isolates support.
        feat, edge = torch.zeros(2, 4, 128), torch.zeros(4, 8, 64)
        boxes = [[250, 125, 625, 625], [751, 251, 752, 252], [1000] * 4]
        actual = self.head(feat, edge, boxes, (16, 32))
        expected = torch.zeros(3, 4, 8, dtype=torch.bool)
        expected[0, :3, 2:5] = True  # inclusive edges through cell centres
        expected[1, 1, 6] = True     # no cell centre inside this tiny box
        expected[2, 3, 7] = True     # clamped centre at the far corner
        torch.testing.assert_close(actual, expected)
        empty = self.head(feat, edge, [], (13, 17))
        self.assertEqual(empty.shape, (0, 4, 5))
        self.assertEqual(empty.dtype, torch.bool)
        self.assertEqual(list(self.head.bitmaps(feat, edge, [], (13, 17), (26, 34))), [])

    def test_round_canvas_not_source_coordinates(self):
        feat, edge = torch.zeros(8, 8, 128), torch.zeros(16, 16, 64)
        # x=62.6 on the source is 31.3 on the canvas: round to 31 before
        # mapping onto the grid (0.496). The first cell is therefore inside.
        mask = self.head(feat, edge, [[62.6, 0, 500, 500]], (64, 32))
        self.assertTrue(mask[0, 0, 0])
        for boxes in ([[1, 2, 3]], [[5, 5, 4, 4]], [[0, 0, 1001, 0]]):
            with self.assertRaisesRegex(ValueError, 'boxes'):
                self.head(feat, edge, boxes, (64, 32))

    @torch.inference_mode()
    def test_valid_crop_matches_masked_padded_branches(self):
        rng = torch.Generator().manual_seed(13)
        feat = torch.randn(8, 8, 128, generator=rng)
        edge = torch.randn(16, 16, 64, generator=rng)
        extent = (31, 44)
        actual = self.head.probabilities(feat, edge, [[0, 0, 1000, 1000]], extent)
        # Independent full-canvas evaluation with nonzero padding in the input.
        coarse = stage_mask(extent, 8, 8)[..., None]
        fine = stage_mask(extent, 16, 4)[..., None]
        lifted = feat.repeat_interleave(2, 0).repeat_interleave(2, 1)
        proto = self.head.proto((lifted + self.head.edge(edge)) * fine, fine)
        coef = self.head.coef(feat * coarse, coarse)[1, 2]
        expected = (proto[:8, :11] @ coef).sigmoid()
        torch.testing.assert_close(actual, expected[None])

    def test_bitmap_interpolates_probabilities_once_then_clips(self):
        # Between 0.4 and 0.9 even the 25% blend is foreground. Resizing a
        # pre-thresholded grid would instead discard that second column.
        probs = torch.tensor([[[.4, .9]], [[1., 1.]]])
        boxes = [[0, 0, 1000, 1000], [125, 250, 750, 750]]
        feat = torch.zeros(1, 1, 128)
        with patch.object(self.head, 'probabilities', return_value=probs) as compute:
            stream = self.head.bitmaps(feat, None, boxes, (4, 8), (2, 4))
            compute.assert_not_called()
            first = next(stream)
            second = next(stream)
            compute.assert_called_once()
        expected = torch.tensor([[False, True, True, True]]).expand(2, -1)
        torch.testing.assert_close(first, expected)
        torch.testing.assert_close(second, expected & torch.tensor([[False], [True]]))


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/cactus'
SDK = CACHE / 'venv/bin/python'
WEIGHTS = CACHE / 'mirage.cact'


@unittest.skipUnless(all(p.is_file() for p in (SDK, WEIGHTS, CACHE / 'libcactus.so')),
                     'requires the local pinned Mirage SDK, engine and archive')
class TestMirageMasksSDK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        archive = MirageArchive(WEIGHTS)
        cls.encoder = MirageEncoder.from_archive(archive).eval()
        cls.ground = MirageGrounding.from_archive(archive).eval()
        cls.head = MirageMasks.from_archive(archive).eval()

    @torch.inference_mode()
    def _compare(self, image):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'shapes.png'
            image.save(path)
            payload = {'image': str(path), 'options': {'sections': ['objects'], 'mask_format': 'bitmap'}}
            output = subprocess.check_output(
                [str(SDK), '-m', 'mico_cactus', 'run', 'mirage', 'describe', '--json', json.dumps(payload)],
                cwd=ROOT, env=dict(os.environ, HF_HUB_OFFLINE='1', CACTUS_TELEMETRY='0'), text=True)
        objects = json.loads(output)['result']['objects']
        self.assertTrue(objects)
        # Supply SDK boxes to isolate the mask head from proposal selection.
        boxes = [obj['bbox'] for obj in objects]
        pixels, extent = letterbox(np.asarray(image))
        enc, _, stages = self.encoder.features(pixels, extent)
        feat = self.ground.dense(enc, stages, extent)[-1]
        masks = self.head(feat, stages[4], boxes, extent)
        bitmaps = self.head.bitmaps(feat, stages[4], boxes, extent, image.size[::-1])
        self.assertEqual(masks.shape, (len(objects), extent[0] // 4, extent[1] // 4))
        for obj, pred in zip(objects, masks):
            # SDK bitmaps are column-major RLE, starting with a background run.
            rle = obj['mask']
            self.assertEqual(rle['size'], list(image.size[::-1]))
            counts = rle['counts']
            bitmap = np.repeat(np.arange(len(counts)) % 2, counts).reshape(image.size).T
            ref = torch.tensor(bitmap, dtype=torch.bool)
            actual = next(bitmaps)
            self.assertGreater(((actual & ref).sum() / (actual | ref).sum()).item(), .99)
            ref = F.interpolate(ref[None, None].float(), pred.shape,
                                mode='bilinear', align_corners=False)[0, 0] >= .5
            self.assertGreater(((pred & ref).sum() / (pred | ref).sum()).item(), .97)
        self.assertIsNone(next(bitmaps, None))

    def test_two_objects_and_a_thin_ring(self):
        image = Image.new('RGB', (512, 384), 'white')
        draw = ImageDraw.Draw(image)
        draw.ellipse((20, 40, 240, 260), fill='red')
        draw.rectangle((300, 110, 470, 350), fill='blue')
        self._compare(image)
        image = Image.new('RGB', (512, 416), 'white')
        draw = ImageDraw.Draw(image)
        draw.ellipse((75, 18, 438, 381), fill='black')
        draw.ellipse((95, 38, 418, 361), fill='white')
        self._compare(image)
