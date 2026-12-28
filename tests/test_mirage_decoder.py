"""Offline Mirage decoder checks, independent of the encoder and SDK."""

from pathlib import Path
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples.needle_make_fixture import TINY
from MiCoCact import CactConfig, MirageArchive, _cross_layout, _decoder_layout
from models.MirageDecoder import MirageDecoder
from needle_ref import fake_quant_act, zcrmsnorm


def _tiny():
    # Text [0,11), languages [11,13), detections [13,16), regions [16,18).
    pieces = ("<s>", "<pad>", "<unk>", "</s>", "a", "▁b", "<think>", "</think>",
              "<0xE7>", "<0x8C>", "<0xAB>", "<|en|>", "<|zh|>")
    raw = struct.pack("<5IBB2x", len(pieces), 1, 3, 0, 2, 0, 1)
    for piece, kind in zip(pieces, (2, 2, 1, 2, 0, 0, 3, 3, 4, 4, 4, 3, 3)):
        data = piece.encode()
        raw += struct.pack("<fBH", 0., kind, len(data)) + data
    cfg = CactConfig(**dict(TINY, vocab_size=18, out_vocab=18, qk_head_dim=8))
    manifest = (4721, 11) + (0,) * 17 + (2, 3, 2) + (0,) * 14
    rng = np.random.default_rng(37)
    tensors = {name: rng.normal(0, .2, shape).astype(np.float32)
               for name, _, shape in (*_decoder_layout(cfg), *_cross_layout(cfg))
               if name != "pe_gate"}  # PE belongs to grounding, not the decoder.
    for key in ("hada_p1", "hada_p2"):
        tensors[key] = rng.permutation(cfg.hada_n).astype(np.float32)
    return SimpleNamespace(config=cfg, manifest=manifest, head_codes=(), f32=tensors.__getitem__,
                           blob={"tokenizer": raw}.__getitem__, record=lambda key: {"bits": 4})


class TestMirageDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.archive = _tiny()
        cls.model = MirageDecoder.from_archive(cls.archive).eval()
        cls.memory = torch.randn(5, 32, generator=torch.Generator().manual_seed(23))

    @torch.inference_mode()
    def test_vision_memory_and_full_vocab_logits(self):
        original = self.memory.clone()
        mem = fake_quant_act(original.numpy())
        for i, (k, v) in enumerate(self.model._prepare(self.memory)):
            prefix = f"layer{i:02d}."
            keys = (mem @ self.archive.f32(prefix + "cross.k_proj").T).reshape(5, 2, 8)
            keys = zcrmsnorm(keys, self.archive.f32(prefix + "cross_k_norm"))
            values = (mem @ self.archive.f32(prefix + "cross.v_proj").T).reshape(5, 2, 16)
            for got, expected in ((k, keys), (v, values)):
                np.testing.assert_allclose(got[0].transpose(0, 1).numpy(), fake_quant_act(expected), atol=2e-6)

        tokens = torch.tensor([[0, 11, 6, 4, 13, 17, 7, 5]])
        logits = self.model(tokens, self.memory)
        self.assertEqual(logits.shape, (1, 8, 18))
        self.assertTrue(torch.isfinite(logits).all())
        torch.testing.assert_close(self.model(tokens[:, :4], self.memory), logits[:, :4])
        self.assertFalse(torch.allclose(self.model(tokens, -self.memory), logits))
        torch.testing.assert_close(original, self.memory)

    def test_prompt_references_and_eos(self):
        def scores(*order):
            logits = torch.zeros(1, 1, 18)
            for rank, token in enumerate(order):
                logits[..., token] = len(order) - rank
            return logits

        steps = [scores(11, 15, 17, 13), scores(12, 14, 16), scores(17, 3)]
        with patch.object(self.model, "_logits", side_effect=steps) as step:
            ids = self.model.generate(self.memory, language="zh", max_new_tokens=8,
                                      num_detections=1, num_regions=1)
            self.assertEqual(ids, [12, 13, 16, 3])
            self.assertEqual(step.call_args_list[0].args[0].tolist(), [[0, 12]])
            self.assertEqual(step.call_args.args[0].tolist(), [[0, 12, 13, 16]])
        with patch.object(self.model, "_logits", return_value=scores(12, 17, 13, 5)):
            self.assertEqual(self.model.generate(self.memory, max_new_tokens=1), [11, 17])
            ids = self.model.generate(self.memory, max_new_tokens=1, num_detections=0, num_regions=0)
            self.assertEqual(ids, [11, 5])

    def test_decode_bytes_controls_and_slot_boundaries(self):
        ids = [0, 12, 6, 8, 9, 10, 7, 13, 15, 5, 16, 17, 3, 4]
        self.assertEqual(self.model.decode(ids), "<think>猫</think><det:0><det:2> b<reg:0><reg:1>")
        for bad in (-1, 18, 5.5):
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                self.model.decode([bad])

    def test_invalid_inputs(self):
        for options in (dict(language="fr"), dict(language=None), dict(num_detections=4),
                        dict(num_regions=-1), dict(num_regions=True), dict(num_detections=.5)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.model.generate(self.memory, max_new_tokens=1, **options)
        for budget in (0, 31, True):
            with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                self.model.generate(self.memory, max_new_tokens=budget)
        for mem in (self.memory[None], self.memory[:0], self.memory.double(), self.memory * torch.nan):
            with self.assertRaisesRegex(ValueError, "memory"):
                self.model(torch.tensor([[0]]), mem)
        with self.assertRaisesRegex(ValueError, "Mirage archive"):
            MirageDecoder.from_archive(SimpleNamespace(manifest=(3246, 1)))


WEIGHTS = Path(__file__).resolve().parents[1] / "data/cactus/mirage.cact"


@unittest.skipUnless(WEIGHTS.is_file(), "requires the local Mirage archive")
class TestMirageArchiveDecoder(unittest.TestCase):
    @torch.inference_mode()
    def test_release_vocabulary_and_unforced_first_token(self):
        model = MirageDecoder.from_archive(MirageArchive(WEIGHTS)).eval()
        self.assertEqual(model.languages, ("en", "es", "fr", "pt", "de", "it", "nl", "pl", "ru", "ar", "zh"))
        self.assertEqual(model.decode([8203, 8266, 8267, 8298]), "<det:0><det:63><reg:0><reg:31>")
        memory = torch.randn(8, 512, generator=torch.Generator().manual_seed(42))
        logits = model(torch.tensor([[model.bos, 8192]]), memory)
        self.assertEqual(logits.shape, (1, 2, 8299))
        self.assertEqual(logits.dtype, torch.float32)
        ids = model.generate(memory, max_new_tokens=1)
        self.assertEqual(ids, [8192, logits[0, -1].argmax().item()])
        self.assertEqual(model.decode(ids), "<think>")
