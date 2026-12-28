"""Offline native decoder/export checks with no SDK, binary or checkpoint."""

import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from MiCoCact import CactArchive, slice_archive, write_cact
from MiCoNeedleGen import archive_bit_map, cq_size_report, export_cact
from models.Needle import NeedleConfig, SimpleAttentionNetwork, archive_tensor_map
from needle_ref import NeedleRef


class TestNativeNeedle(unittest.TestCase):
    ids = [2, 10, 20, 30, 40]
    raw = b"\x00\xffsynthetic RAW\x00\x00"

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        # 96-wide rows exercise a partially visible CQ group. The resulting
        # 128-wide Monarch has unequal factors; Q/K and V differ as in Needle 3.
        cfg = NeedleConfig(num_layers=5, d_model=96, vocab_size=128,
                           num_heads=2, num_kv_heads=1, qk_head_dim=48,
                           v_head_dim=64, max_seq_len=32, engram_layers=(1, 4),
                           global_layers=(2, 4), engram_slots=64, mhc_lanes=2,
                           sliding_window=3, rope_theta=10000.)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            fresh = SimpleAttentionNetwork(cfg)
        cls.path = cls.root / "source.cact"
        export_cact(fresh, cls.path, tokenizer=cls.raw,
                    per_tensor_bits={"layer04.q_proj": 4, "engram1.tables": 4})
        cls.archive = CactArchive(cls.path)
        cls.model = SimpleAttentionNetwork.from_archive(cls.archive, device="cpu").eval()

    @torch.inference_mode()
    def test_numpy_parity_and_kv_switch(self):
        tokens = torch.tensor([self.ids])
        outputs = []
        for quant, kv in ((False, False), (True, False), (True, True)):
            with self.subTest(quant=quant, kv_quant=kv):
                ref = NeedleRef(self.archive, kv_quant=kv)
                logits = self.model(tokens, quant=quant, kv_quant=kv)
                self.assertEqual(logits.shape, (1, 5, 128))
                np.testing.assert_allclose(logits[0].numpy(), ref.forward(self.ids, quant=quant),
                                           atol=2e-6, rtol=1e-5)
                confidence = self.model.forward_confidence(tokens, quant=quant, kv_quant=kv)
                self.assertAlmostEqual(confidence.item(), ref.confidence(self.ids, quant=quant),
                                       delta=2e-6)
                outputs.append(logits)
        self.assertGreater((outputs[1] - outputs[2]).abs().max().item(), 1e-4)
        torch.testing.assert_close(self.model(tokens, quant=True), outputs[1], rtol=0, atol=0)

    @torch.inference_mode()
    def test_depth_slices_remap_weights_and_match_logits(self):
        via_export, via_slice = self.root / "d2.cact", self.root / "slice.cact"
        info = export_cact(self.model, via_export, depth=2, source_archive=self.archive,
                           per_tensor_bits=archive_bit_map(self.archive))
        slice_archive(self.path, 2, via_slice)
        self.assertEqual(info["kept_layers"], (0, 4))
        self.assertEqual(info["global_layers"], (1,))
        self.assertEqual(info["engram_sites"], (1,))
        self.assertEqual(info["size_report"], cq_size_report(self.model, depth=2))
        self.assertEqual(via_export.read_bytes(), via_slice.read_bytes())
        bits = archive_bit_map(via_export)
        self.assertEqual(bits["layer01.q_proj"], 4)
        self.assertEqual(bits["engram0.tables"], 4)
        direct = SimpleAttentionNetwork.from_archive(self.path, depth=2)
        reloaded = SimpleAttentionNetwork.from_archive(via_export)
        tokens = torch.tensor([self.ids])
        for fn in ("forward", "forward_confidence"):
            torch.testing.assert_close(getattr(direct, fn)(tokens, quant=True),
                                       getattr(reloaded, fn)(tokens, quant=True), rtol=0, atol=0)

    def test_nested_depth_keeps_original_bisection_order(self):
        # The saved four-block order is (0, 3, 2, 1), not (0, 3, 1, 2).
        four = SimpleAttentionNetwork.from_archive(self.path, depth=4)
        nested = self.root / "nested.cact"
        direct = self.root / "direct.cact"
        export_cact(four, nested, depth=3, source_archive=self.archive)
        slice_archive(self.path, 3, direct)
        self.assertEqual(nested.read_bytes(), direct.read_bytes())

    def test_binary_tokenizer_override_and_fixed_point(self):
        out = self.root / "again.cact"
        export_cact(self.model, out, source_archive=self.path)
        self.assertEqual(self.archive.raw, out.read_bytes())
        blob = self.root / "raw.bin"
        blob.write_bytes(self.raw[::-1])
        export_cact(self.model, out, source_archive=self.archive, tokenizer=blob)
        self.assertEqual(CactArchive(out).blob("tokenizer"), self.raw[::-1])
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            export_cact(self.model, out, tokenizer=b"")

    def test_raw_zero_output_vocabulary_is_not_rewritten(self):
        src, out = self.root / "zero.cact", self.root / "zero_again.cact"
        records = [self.archive.as_tensor(n) for n in self.archive.names[:-1]]
        write_cact(src, replace(self.archive.config, out_vocab=0), records, tokenizer=self.raw)
        model = SimpleAttentionNetwork.from_archive(src)
        self.assertEqual(model.config.out_vocab, model.config.vocab_size)
        export_cact(model, out, source_archive=src)
        self.assertEqual(CactArchive(out).header["out_vocab"], 0)
        self.assertEqual(src.read_bytes(), out.read_bytes())

    def test_reject_invalid_inputs_before_attention(self):
        for tokens in (torch.zeros(1, 33, dtype=torch.long), torch.tensor([[128]]),
                       torch.tensor([[-1]]), torch.tensor([1]), torch.zeros(1, 3)):
            with self.assertRaises(ValueError):
                self.model(tokens)
        with self.assertRaisesRegex(ValueError, "non-padding"):
            self.model.forward_confidence(torch.zeros(1, 3, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "probe-head"):
            NeedleConfig(head_codes=(3,))
        with self.assertRaisesRegex(ValueError, "CQ width"):
            cq_size_report(self.model, bits=5)

    @torch.inference_mode()
    def test_headless_prefixes_across_context_boundaries(self):
        cfg = replace(self.model.config, num_layers=2, head_codes=(), engram_layers=(),
                      global_layers=(1,), qkv_conv_taps=0, max_seq_len=1025,
                      kv_window=256, sliding_window=1024)
        self.assertNotIn("heads.manifest", [p.archive for p in archive_tensor_map(cfg)])
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            model = SimpleAttentionNetwork(cfg).eval()
        path = self.root / 'headless.cact'
        export_cact(model, path, tokenizer=self.raw)
        archive = CactArchive(path)
        self.assertEqual(archive.head_codes, ())
        self.assertNotIn('heads.manifest', archive.names)
        model = SimpleAttentionNetwork.from_archive(archive).eval()
        tokens = (torch.arange(1025) % 127 + 1)[None, :]
        logits = model(tokens)
        self.assertEqual(logits.shape, (1, 1025, 128))
        for length in (255, 256, 257, 513, 1024):
            with self.subTest(length=length):
                torch.testing.assert_close(model(tokens[:, :length]), logits[:, :length])
        with self.assertRaisesRegex(ValueError, "no confidence head"):
            model.forward_confidence(tokens)


if __name__ == "__main__":
    unittest.main()
