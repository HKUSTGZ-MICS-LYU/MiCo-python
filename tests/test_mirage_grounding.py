"""Offline Mirage image/grounding checks, with a cached SDK oracle when present."""

from io import BytesIO
import json
import math
import os
from pathlib import Path
import subprocess
import unittest

import numpy as np
from PIL import Image
import torch

from MiCoCact import MirageArchive
from models.Mirage import MirageEncoder, stage_mask
from models.MirageGrounding import (
    MirageGrounding, _box_pool, _proposals, letterbox, load_image, read_rgb, resize,
)


class TestMirageImage(unittest.TestCase):
    def test_exif_rgb_snap_and_top_left_padding(self):
        buf = BytesIO()
        image = Image.new('RGBA', (2, 1))
        image.putdata([(249, 1, 2, 0), (3, 244, 4, 255)])
        exif = image.getexif()
        exif[274] = 6  # 90 degrees clockwise; measure after rotating
        image.save(buf, format='PNG', exif=exif)
        np.testing.assert_array_equal(read_rgb(buf), [[[249, 1, 2]], [[3, 244, 4]]])
        pixels, extent = load_image(buf)
        self.assertEqual((pixels.shape, pixels.dtype, extent), ((512, 512, 3), torch.uint8, (512, 256)))
        self.assertEqual(pixels[0, 0].tolist(), [249, 1, 2])
        self.assertEqual(pixels[-1, 255].tolist(), [3, 244, 4])
        self.assertTrue((pixels[:, 256:] == 128).all())
        for h, w, snapped in ((7, 10, 384), (1, 3, 160), (1, 900, 32)):
            pixels, extent = letterbox(np.zeros((h, w, 3), np.uint8))
            self.assertEqual(extent, (snapped, 512))
            self.assertTrue((pixels[snapped:] == 128).all())

    def test_resize_reference_bytes(self):
        # Pinned upstream results: 2x shrink, fractional area, mixed axes,
        # then fixed-point linear upsampling (not Pillow's rounding).
        plane = np.array([[250, 2, 3, 4], [0, 2, 1, 6], [11, 12, 99, 14], [15, 16, 17, 18]], np.uint8)
        rgb = np.repeat(plane[..., None], 3, axis=2)
        expected = (
            [[64, 4], [14, 37]],
            [[95, 4], [6, 30], [14, 27]],
            [[188, 48, 2, 3, 5], [6, 7, 29, 40, 10], [14, 15, 26, 32, 17]],
            [[250, 76, 2, 3, 4], [75, 24, 2, 2, 5], [6, 6, 29, 38, 10],
             [12, 13, 44, 56, 15], [15, 16, 16, 17, 18]],
        )
        for values in expected:
            actual = resize(rgb, len(values), len(values[0]))
            np.testing.assert_array_equal(actual[..., 0], values)


class TestMirageGrounding(unittest.TestCase):
    @torch.inference_mode()
    def test_no_detections_compacts_noncontiguous_cells_after_pe(self):
        model = MirageGrounding().eval()
        model.out.weight.zero_()
        model.out.bias.fill_(1)
        model.out.bias[:2].fill_(-1)  # sigmoid(-1) is below the .3 cutoff
        extent = (512, 96)
        enc = torch.arange(256, dtype=torch.float32)[:, None].expand(-1, 512)
        valid = stage_mask(extent, 16, 32).flatten()
        stages = {8: torch.ones(64, 64, 128), 16: torch.ones(32, 32, 256)}
        heat, size, offset, feat = model.dense(enc, stages, extent)
        self.assertTrue((heat[:, 12:] == -1e4).all())
        for tensor in (size, offset, feat):
            self.assertEqual(tensor[:, 12:].count_nonzero(), 0)
        memory, found = model(enc, valid, stages, extent)
        self.assertEqual(found, {'objects': [], 'regions': []})
        self.assertEqual((memory.shape, memory.dtype), ((48, 512), torch.float32))
        # Compact row 5 still encodes original grid position (1, 2), not (0, 5).
        freq = torch.logspace(0, -4, 128)
        pe = torch.cat((freq.sin(), freq.cos(), (2 * freq).sin(), (2 * freq).cos()))
        torch.testing.assert_close(memory[5], 18 + .5 * pe)

    @torch.inference_mode()
    def test_reading_order_source_boxes_and_rounded_canvas_slots(self):
        extent = (256, 512)
        valid = stage_mask(extent, 16, 32).flatten()
        enc = torch.zeros(256, 512)
        enc[:, 201] = torch.arange(1, 257)
        heat = torch.full((64, 64, 2), -10.)
        size = torch.zeros(64, 64, 4)
        offset = torch.zeros_like(size)
        feat = torch.zeros(64, 64, 128)
        feat[0, 2, 0] = 2
        heat[1, 2, 0], heat[1, 3, 0] = 0, -.1  # weaker neighbour is suppressed
        heat[0, 7, 0], heat[4, 8, 0] = 1, 2  # reading order, not score or y order
        size[1, 2, :2] = torch.tensor([-4., 2.])
        offset[1, 2, :2] = torch.tensor([.25, -.5])
        heat[31, 63, 1] = 2
        size[31, 63, 2:] = torch.tensor([4., 8.])
        offset[31, 63, 2:] = torch.tensor([.5, .25])

        model = MirageGrounding().eval()
        model.slot_proj.weight.copy_(torch.eye(512, 192))
        model.slot_pool.weight.copy_(torch.eye(512))
        model.slot_embedding.weight.zero_()
        model.slot_embedding.weight[:, 200] = torch.arange(96)
        memory, found = model.memory(enc, valid, extent, (heat, size, offset, feat))
        json.dumps(found, allow_nan=False)
        self.assertEqual(memory.shape, (128 + 3 + 1, 512))
        self.assertEqual([b['bbox'][0] for b in found['objects']], [3.90625, 109.375, 125.])
        self.assertEqual(found['objects'][0]['bbox'], [3.90625, 0., 66.40625, 46.875])
        self.assertEqual(found['regions'][0]['bbox'], [960.9375, 851.5625, 1000., 1000.])
        self.assertEqual(found['objects'][0]['score'], .5)
        # Tags use separate, fixed vocabulary ranges, even with only three objects.
        torch.testing.assert_close(memory[-4:, 200], torch.tensor([0., 1., 2., 64.]) * math.sqrt(512))
        slot = torch.zeros(512)
        slot[0], slot[201] = 2, 1  # picked fine cell and pooled unpositioned encoder cell
        angles = torch.outer(torch.tensor([.004, 0., .066, .023]), math.pi * 2. ** torch.arange(8))
        slot[128:192] = torch.cat([angles.sin(), angles.cos()], 1).flatten()
        torch.testing.assert_close(memory[128], slot / (slot.square().mean() + 1e-6).sqrt())

    def test_pool_inclusive_centres_validity_and_tiny_box_fallback(self):
        enc = torch.arange(256, dtype=torch.float32)[:, None]
        valid = stage_mask((64, 64), 16, 32).flatten()
        boxes = torch.tensor([[1/32, 1/32, 5/32, 3/32], [.1, .01, .1, .01]])
        torch.testing.assert_close(_box_pool(enc, valid, boxes), torch.tensor([[8.5], [1.]]))

    def test_top_k_precedes_reading_order_with_row_major_ties(self):
        heat = torch.zeros(64, 64, 2)
        heat[-1, -1] = 2
        zeros = torch.zeros(64, 64, 4)
        groups = _proposals(heat, zeros, zeros, (512, 512))
        for (boxes, scores), limit in zip(groups, (64, 32)):
            self.assertEqual(len(boxes), limit)
            torch.testing.assert_close(boxes[:-1, 0], torch.arange(limit - 1) * (1000 / 64))
            self.assertEqual(scores[-1], scores.max())


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/cactus'
SDK = CACHE / 'venv/bin/python'
WEIGHTS = CACHE / 'mirage.cact'
IMAGE = ROOT / 'doc/icon_v1.jpg'


@unittest.skipUnless(all(p.is_file() for p in (SDK, WEIGHTS, CACHE / 'libcactus.so', IMAGE)),
                     'requires the local pinned Mirage SDK, engine, archive and icon')
class TestMirageGroundingSDK(unittest.TestCase):
    @torch.inference_mode()
    def test_released_archive_proposes_the_sdk_boxes(self):
        oracle = subprocess.check_output(
            [str(SDK), '-B', '-m', 'mico_cactus', 'run', 'mirage', 'describe',
             '--json', json.dumps({'image': str(IMAGE)})], cwd=ROOT, text=True,
            env=dict(os.environ, HF_HUB_OFFLINE='1', CACTUS_TELEMETRY='0'))
        expected = json.loads(oracle)['result']
        archive = MirageArchive(WEIGHTS)
        pixels, extent = load_image(IMAGE)
        features = MirageEncoder.from_archive(archive).eval().features(pixels, extent)
        memory, found = MirageGrounding.from_archive(archive).eval()(*features, extent)
        self.assertTrue(torch.isfinite(memory).all())
        # The SDK decoder can omit proposals and turns region slots into text.
        for output, candidates in (('objects', 'objects'), ('text', 'regions')):
            targets = [b for b in expected[output] if b.get('score', 0) >= .4]
            self.assertTrue(targets)
            for target in targets:
                self.assertTrue(any(np.max(np.abs(np.subtract(b['bbox'], target['bbox']))) < 2
                                    and abs(b['score'] - target['score']) < .01
                                    for b in found[candidates]), target)
