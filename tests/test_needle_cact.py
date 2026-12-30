"""Tests for the ``.cact`` container reader/writer (``MiCoCact``).

Assertions against the published archive skip cleanly when it has not been
downloaded; the writer/reader round-trip assertions always run.
"""

import os
import struct
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from MiCoCQ import CQ_GROUP_SIZE
from MiCoCact import (
    CACT_TAG,
    CACT_TAG_NEEDLE2,
    CQ,
    CactArchive,
    CactConfig,
    check_layout,
    cq_tensor,
    fp16_tensor,
    fp32_tensor,
    read_directory,
    read_header,
    tensor_names,
    write_cact,
)

ARCHIVE = os.path.join("data", "needle", "needle3.cact")


def _archive_available():
    return os.path.exists(ARCHIVE)


def _tiny_config(**over) -> CactConfig:
    base = dict(
        vocab_size=256, out_vocab=256, d_model=64, num_heads=2, num_kv_heads=1,
        num_layers=2, qk_head_dim=32, v_head_dim=32, max_seq_len=64, hada_n=64,
        mhc_lanes=2, sliding_window=0, global_layers=(), qkv_conv_taps=3,
        engram_slots=512, engram_sub_dim=32, num_engram_tables=2,
        engram_conv_taps=4, engram_conv_dilation=3, engram_seed_heads=0,
        engram_orders=(2, 3), engram_sites=(1,), rope_theta=10000.0,
        kv_bits=8, kv_window=0, num_tensors=0, cb_len=28,
    )
    base.update(over)
    return CactConfig(**base)


def _tiny_tensors(config: CactConfig, rng):
    """Build a structurally valid tensor list for the tiny config."""
    d = config.d_model
    n_kv = config.num_kv_heads
    qk, v = config.qk_head_dim, config.v_head_dim
    tensors = [cq_tensor("embedding", rng.standard_normal((256, d)), 4)]
    for _ in range(config.num_layers):
        tensors += [
            fp16_tensor("norm_in", np.zeros(d, np.float16)),
            cq_tensor("q_proj", rng.standard_normal((config.num_heads * qk, d)), 2),
            cq_tensor("k_proj", rng.standard_normal((n_kv * qk, d)), 2),
            cq_tensor("v_proj", rng.standard_normal((n_kv * v, d)), 2),
            fp16_tensor("q_taps", np.zeros((3, config.num_heads * qk))),
            fp16_tensor("k_taps", np.zeros((3, n_kv * qk))),
            fp16_tensor("v_taps", np.zeros((3, n_kv * v))),
            fp16_tensor("q_norm", np.zeros(qk)),
            fp16_tensor("k_norm", np.zeros(qk)),
            cq_tensor("gate_proj", rng.standard_normal((d, d)), 2),
            cq_tensor("out_proj", rng.standard_normal((d, d)), 2),
            fp16_tensor("post_norm", np.zeros(d)),
            fp16_tensor("attn_gate", np.zeros(1)),
            fp16_tensor("pre_hada", np.zeros(d)),
            *[fp16_tensor(f"d{i}", np.ones(config.hada_n)) for i in range(1, 3)],
            fp16_tensor("b2", np.zeros(config.hada_n)),
            fp16_tensor("d3", np.ones(config.hada_n)),
            fp16_tensor("d4", np.ones(config.hada_n) * 0.02),
            *[fp16_tensor(f"w{i}{s}", np.zeros((8, 8))) for i in (1, 2, 3) for s in "ab"],
            fp16_tensor("cond_v", np.zeros((d, 8))),
            fp16_tensor("cond_u", np.zeros((8, config.hada_n))),
        ]
    lanes = config.mhc_lanes
    nC = lanes * d
    tensors += [
        fp16_tensor("mhc_a_pre", np.zeros(config.num_layers)),
        fp16_tensor("mhc_a_post", np.zeros(config.num_layers)),
        fp16_tensor("mhc_a_res", np.zeros(config.num_layers)),
        fp16_tensor("mhc_b_pre", np.zeros((config.num_layers, lanes))),
        fp16_tensor("mhc_b_post", np.zeros((config.num_layers, lanes))),
        fp16_tensor("mhc_b_res", np.zeros((config.num_layers, lanes, lanes))),
        cq_tensor("mhc_phi_pre", rng.standard_normal((config.num_layers * lanes, nC)), 4),
        cq_tensor("mhc_phi_post", rng.standard_normal((config.num_layers * lanes, nC)), 4),
        cq_tensor("mhc_phi_res", rng.standard_normal((config.num_layers * lanes * lanes, nC)), 4),
        fp32_tensor("hada_p1", np.arange(config.hada_n, dtype=np.float32)),
        fp32_tensor("hada_p2", np.arange(config.hada_n, dtype=np.float32)[::-1].copy()),
    ]
    tables = config.num_engram_tables * config.engram_slots
    for _ in range(len(config.engram_sites)):
        tensors += [
            cq_tensor("tables", rng.standard_normal((tables, config.engram_sub_dim)), 2),
            cq_tensor("key_proj", rng.standard_normal((d, d)), 2),
            cq_tensor("value_proj", rng.standard_normal((d, d)), 2),
            fp16_tensor("taps", np.zeros((config.engram_conv_taps, d))),
        ]
    tensors += [
        fp16_tensor("final_norm", np.zeros(d)),
        fp16_tensor("heads.manifest", np.array([2.0], np.float16)),
        cq_tensor("confidence_head.probes", rng.standard_normal(((config.num_layers + 1) * 4, d)), 4),
        fp16_tensor("confidence_head.gain", np.ones((config.num_layers + 1, 4))),
        cq_tensor("confidence_head.query", rng.standard_normal((4, d)), 4),
        fp16_tensor("confidence_head.row_bias", np.zeros((4, config.num_layers + 1, 4))),
        cq_tensor("confidence_head.proj", rng.standard_normal((1, 4 * d)), 4),
        fp16_tensor("confidence_head.bias", np.zeros(1)),
    ]
    return tensors


class TestHeader(unittest.TestCase):
    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_real_header_geometry(self):
        hdr = read_header(ARCHIVE)
        self.assertEqual(hdr["tag"], CACT_TAG)
        self.assertEqual(hdr["num_tensors"], 581)
        self.assertEqual(hdr["cb_len"], 28)
        cfg = CactConfig.from_header(hdr)
        self.assertEqual((cfg.vocab_size, cfg.d_model, cfg.num_layers), (8192, 768, 20))
        self.assertEqual((cfg.num_heads, cfg.num_kv_heads), (12, 2))
        self.assertEqual((cfg.qk_head_dim, cfg.v_head_dim), (48, 64))
        self.assertEqual(cfg.global_layers, (4, 9, 14, 19))
        self.assertEqual(cfg.engram_sites, (3, 7, 11, 15, 19))
        self.assertEqual(cfg.engram_orders, (2, 3))
        self.assertEqual(cfg.engram_heads, 3)
        self.assertEqual(cfg.kv_bits, 8)
        self.assertEqual(cfg.kv_window, 256)
        self.assertAlmostEqual(cfg.rope_theta, 100000.0)

    def test_refuses_needle2_tag(self):
        buf = bytearray(4096)
        struct.pack_into("<I", buf, 0, CACT_TAG_NEEDLE2)
        struct.pack_into("<I", buf, 4, 0)  # num_tensors
        struct.pack_into("<I", buf, 8, 0)  # cb_len
        with self.assertRaisesRegex(ValueError, "Needle 2"):
            read_header(bytes(buf))

    def test_refuses_unknown_tag(self):
        buf = bytearray(4096)
        struct.pack_into("<I", buf, 0, 0xDEADBEEF)
        with self.assertRaisesRegex(ValueError, "unexpected"):
            read_header(bytes(buf))


class TestTensorNames(unittest.TestCase):
    def test_tiny_name_count_matches_construction(self):
        cfg = _tiny_config()
        names = tensor_names(cfg, head_codes=(2,), has_tokenizer=True)
        rng = np.random.default_rng(0)
        tensors = _tiny_tensors(cfg, rng)
        # `_tiny_tensors` names are local; compare only counts and the tail order.
        self.assertEqual(len(tensors) + 1, len(names))  # + tokenizer
        self.assertEqual(names[-1], "tokenizer")
        self.assertEqual(names[-7:-1],
                         ["confidence_head.probes", "confidence_head.gain",
                          "confidence_head.query", "confidence_head.row_bias",
                          "confidence_head.proj", "confidence_head.bias"])
        self.assertEqual(names[len(names) - 8], "heads.manifest")
        self.assertEqual(names[len(names) - 9], "final_norm")
        self.assertEqual(names[0], "embedding")
        self.assertEqual(names[1], "layer00.norm_in")

    def test_taps_omitted_when_zero(self):
        cfg = _tiny_config(qkv_conv_taps=0)
        names = tensor_names(cfg, head_codes=(2,))
        self.assertNotIn("layer00.q_taps", names)

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_matches_the_real_archive_record_count(self):
        a = CactArchive(ARCHIVE)
        self.assertEqual(len(a.names), len(a.records))
        self.assertEqual(a.names[573], "heads.manifest")
        self.assertEqual(a.names[574], "confidence_head.probes")
        self.assertEqual(a.names[580], "tokenizer")
        self.assertEqual(a.names[547], "mhc_phi_pre")
        self.assertEqual(a.names[552], "engram0.tables")


class TestArchiveIntegrity(unittest.TestCase):
    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_layout_and_dtype_pattern_clean(self):
        a = CactArchive(ARCHIVE)
        self.assertEqual(a.check(), [])
        self.assertEqual(a.head_codes, (2,))

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_reader_extracts_expected_tensor_shapes(self):
        a = CactArchive(ARCHIVE)
        self.assertEqual(a.f32("embedding").shape, (8192, 768))
        self.assertEqual(a.f32("layer00.q_proj").shape, (576, 768))
        self.assertEqual(a.f32("layer00.v_proj").shape, (128, 768))
        self.assertEqual(a.f32("mhc_phi_res").shape, (320, 3072))
        self.assertEqual(a.f32("engram0.tables").shape, (110592, 128))
        idx, norms = a.cq_indices("layer00.q_proj")
        self.assertEqual(idx.shape, (576, 768))
        self.assertEqual(norms.shape, (576, 6))
        self.assertEqual(a.record("embedding")["bits"], 4)
        self.assertEqual(a.record("layer00.q_proj")["bits"], 2)

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_hadamard_permutations_are_permutations(self):
        a = CactArchive(ARCHIVE)
        n = a.config.hada_n
        for name in ("hada_p1", "hada_p2"):
            perm = a.f32(name).round().astype(np.int64)
            np.testing.assert_array_equal(np.sort(perm), np.arange(n))

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_attn_gate_is_a_presigmoid_logit(self):
        """The archive stores the raw gate parameter; values are far outside [0, 1]."""
        a = CactArchive(ARCHIVE)
        gates = np.array([a.f32(f"layer{l:02d}.attn_gate")[0] for l in range(20)])
        self.assertTrue(np.all(gates > 50.0),
                        msg="attn_gate should be a large pre-sigmoid logit")

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_zcrmsnorm_scales_are_raw_and_can_be_negative(self):
        a = CactArchive(ARCHIVE)
        scale = a.f32("layer00.norm_in")
        self.assertLess(scale.min(), -0.1,
                        msg="norm_in stores raw `scale`, applied as (1 + scale)")


class TestRoundTrip(unittest.TestCase):
    def _write_tiny(self, directory, **over):
        cfg = _tiny_config(**over)
        rng = np.random.default_rng(7)
        tensors = _tiny_tensors(cfg, rng)
        names = tensor_names(cfg, head_codes=(2,), has_tokenizer=True)
        self.assertEqual(len(tensors) + 1, len(names))
        path = os.path.join(directory, "tiny.cact")
        tokenizer = b"\x01\x02\x03\x04" * 8
        info = write_cact(path, cfg, tensors, tokenizer=tokenizer)
        return path, cfg, names, tensors, tokenizer, info

    def test_write_read_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, cfg, names, tensors, tokenizer, info = self._write_tiny(tmp)
            self.assertTrue(os.path.exists(path))
            a = CactArchive(path)
            self.assertEqual(len(a.records), len(names))
            self.assertEqual(a.head_codes, (2,))
            self.assertEqual(a.config.num_layers, cfg.num_layers)
            self.assertEqual(a.config.engram_sites, cfg.engram_sites)
            self.assertEqual(a.check(), [])
            self.assertEqual(a.blob("tokenizer"), tokenizer)
            # CQ tensors survive the round trip through their indices.
            for orig, name in zip(tensors, names):
                if orig.dtype == CQ:
                    rec = a.record(name)
                    self.assertEqual(rec["bits"], orig.bits)
                    self.assertEqual(rec["group"], orig.group)
                    self.assertEqual(tuple(rec["shape"]), tuple(orig.shape))
            # hada permutations come back as float indices
            np.testing.assert_array_equal(a.f32("hada_p1"),
                                          np.arange(cfg.hada_n, dtype=np.float32))

    def test_written_layout_is_64_byte_aligned(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, *_ = self._write_tiny(tmp)
            hdr = read_header(path)
            records = read_directory(path, hdr)
            self.assertEqual(check_layout(hdr, records), [])

    def test_written_cq_numerics_match_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, cfg, names, tensors, *_ = self._write_tiny(tmp)
            self.assertEqual(CactArchive(path).check(), [])
            rng = np.random.default_rng(11)
            w = rng.standard_normal((48, 128)).astype(np.float32)
            t = cq_tensor("probe", w, 2)
            # Reconstruct from the blob the same way the runtime will.
            out, in_dim = t.shape
            _, row_bytes, norms = __import__("MiCoCQ").row_layout(
                in_dim, 2, CQ_GROUP_SIZE)
            back = __import__("MiCoCQ").cq_unpack_matrix(
                t.blob[:out * row_bytes], t.blob[out * row_bytes:], t.shape, 2,
                CQ_GROUP_SIZE)
            ref = __import__("MiCoCQ").cq_dequantize(
                *__import__("MiCoCQ").cq_split(w, 2, CQ_GROUP_SIZE), in_dim, 2,
                CQ_GROUP_SIZE)
            np.testing.assert_array_equal(back, ref)

    def test_rejects_too_many_layers(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _tiny_config(num_layers=65)
            with self.assertRaisesRegex(ValueError, "64 layers"):
                write_cact(os.path.join(tmp, "bad.cact"), cfg, [])

    def test_rejects_too_many_engram_sites(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _tiny_config(engram_sites=tuple(range(17)))
            with self.assertRaisesRegex(ValueError, "16 engram sites"):
                write_cact(os.path.join(tmp, "bad.cact"), cfg, [])


if __name__ == "__main__":
    unittest.main()
