"""Tests for the Cactus Quants quantiser (``MiCoCQ``).

The strongest assertions here compare against the published ``needle3.cact``
archive, which is not checked into git.  They skip cleanly when the archive is
absent; the synthetic assertions always run.
"""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import MiCoCQ

ARCHIVE = os.path.join("data", "needle", "needle3.cact")


def _archive_available():
    return os.path.exists(ARCHIVE)


class TestCodebook(unittest.TestCase):
    def test_lloyd_max_matches_published_values(self):
        # `lloyd_max_codebook` returns the raw centroids; the archive stores them
        # divided by sqrt(group).  These are the raw 2-bit Gaussian centroids.
        cb = MiCoCQ.lloyd_max_codebook(2)
        np.testing.assert_allclose(cb, [-1.506671, -0.451441, 0.452948, 1.509933],
                                   atol=2e-3)

    def test_codebook_is_scaled_by_1_over_sqrt_group(self):
        cb = MiCoCQ.codebook(4, 128)
        raw = MiCoCQ.lloyd_max_codebook(4)
        np.testing.assert_allclose(cb.astype(np.float64), raw / np.sqrt(128),
                                   rtol=1e-6)

    def test_codebook_rejects_bad_bits(self):
        with self.assertRaises(ValueError):
            MiCoCQ.codebook(5, 128)

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_codebooks_bit_identical_to_archive(self):
        from MiCoCact import read_header

        shipped = np.asarray(read_header(ARCHIVE)["codebooks"], dtype=np.float32)
        np.testing.assert_array_equal(shipped, MiCoCQ.codebooks_blob(128))

    def test_ternary_codebook_has_three_levels(self):
        cb = MiCoCQ.codebook(MiCoCQ.TERNARY_BITS, 128)
        self.assertEqual(cb.shape[0], 3)
        self.assertAlmostEqual(cb[1], 0.0, places=6)


class TestHadamard(unittest.TestCase):
    def test_symmetric_and_orthogonal(self):
        h = MiCoCQ.hadamard(128)
        np.testing.assert_allclose(h, h.T, atol=0)
        np.testing.assert_allclose(h @ h, np.eye(128), atol=1e-5)

    def test_rejects_non_power_of_two(self):
        with self.assertRaises(ValueError):
            MiCoCQ.hadamard(100)

    def test_fwht_matches_matrix_product(self):
        for n in (1, 2, 16, 128):
            x = torch.randn(3, n)
            h = torch.from_numpy(MiCoCQ.hadamard(n))
            torch.testing.assert_close(MiCoCQ.fwht(x), x @ h, atol=1e-5, rtol=1e-5)

    def test_fwht_is_involutive_up_to_scale(self):
        x = torch.randn(4, 64)
        y = MiCoCQ.fwht(MiCoCQ.fwht(x))
        torch.testing.assert_close(y, x, atol=1e-5, rtol=1e-5)


class TestPacking(unittest.TestCase):
    def test_round_trip_all_widths(self):
        rng = np.random.default_rng(0)
        for bits in (2, 3, 4):
            in_pad = 128
            idx = rng.integers(0, 1 << bits, size=(7, in_pad)).astype(np.uint8)
            packed = MiCoCQ.pack_lsb(idx, bits)
            self.assertEqual(packed.shape, (7, in_pad * bits // 8))
            np.testing.assert_array_equal(MiCoCQ.unpack_lsb(packed, bits, in_pad), idx)

    def test_two_bit_layout_is_four_per_byte_low_first(self):
        idx = np.array([[0, 1, 2, 3, 3, 2, 1, 0]], dtype=np.uint8)
        packed = MiCoCQ.pack_lsb(idx, 2)
        # index i sits at bit offset 2*i of the little-endian word, low byte first
        self.assertEqual(packed[0, 0], 0 | (1 << 2) | (2 << 4) | (3 << 6))
        self.assertEqual(packed[0, 1], 3 | (2 << 2) | (1 << 4) | (0 << 6))

    def test_four_bit_layout_is_low_nibble_first(self):
        idx = np.array([[0xA, 0x3, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0]], dtype=np.uint8)
        packed = MiCoCQ.pack_lsb(idx, 4)
        self.assertEqual(packed[0, 0], 0x3A)
        self.assertEqual(packed[0, 1:].tolist(), [0, 0, 0])

    def test_rejects_unaligned_row(self):
        with self.assertRaises(ValueError):
            MiCoCQ.pack_lsb(np.zeros((1, 12), dtype=np.uint8), 2)

    def test_row_layout_formula(self):
        # in = 770 with group 128 pads to 896
        in_pad, row_bytes, norms = MiCoCQ.row_layout(770, 2, 128)
        self.assertEqual((in_pad, row_bytes, norms), (896, 224, 7))


class TestQuantizeRoundTrip(unittest.TestCase):
    def test_split_dequantize_is_a_fixed_point(self):
        rng = np.random.default_rng(1)
        for bits in (2, 3, 4):
            w = rng.standard_normal((16, 256)).astype(np.float32)
            idx, norms = MiCoCQ.cq_split(w, bits, 128)
            w2 = MiCoCQ.cq_dequantize(idx, norms, 256, bits, 128)
            idx2, _ = MiCoCQ.cq_split(w2, bits, 128)
            np.testing.assert_array_equal(idx, idx2)

    def test_dequantize_shapes_and_padding(self):
        rng = np.random.default_rng(2)
        # in = 200 -> in_pad 256, two groups, padding must decode to zero contribution
        w = rng.standard_normal((5, 200)).astype(np.float32)
        idx, norms = MiCoCQ.cq_split(w, 2, 128)
        self.assertEqual(idx.shape, (5, 256))
        self.assertEqual(norms.shape, (5, 2))
        out = MiCoCQ.cq_dequantize(idx, norms, 200, 2, 128)
        self.assertEqual(out.shape, (5, 200))
        # Reconstruction error of a 2-bit quantiser should be modest, not exact.
        rel = np.abs(out - w).mean() / np.abs(w).mean()
        self.assertLess(rel, 0.9)

    def test_zero_matrix_is_representable(self):
        w = np.zeros((3, 128), dtype=np.float32)
        idx, norms = MiCoCQ.cq_split(w, 2, 128)
        out = MiCoCQ.cq_dequantize(idx, norms, 128, 2, 128)
        np.testing.assert_allclose(out, 0.0, atol=1e-6)

    def test_pack_matrix_round_trip(self):
        rng = np.random.default_rng(3)
        w = rng.standard_normal((4, 512)).astype(np.float32)
        blob, shape = MiCoCQ.cq_pack_matrix(w, 2, 128)
        out, in_dim = shape
        _, row_bytes, norms = MiCoCQ.row_layout(in_dim, 2, 128)
        self.assertEqual(len(blob), out * row_bytes + out * norms * 2)
        back = MiCoCQ.cq_unpack_matrix(blob[:out * row_bytes], blob[out * row_bytes:],
                                       shape, 2, 128)
        np.testing.assert_array_equal(back, MiCoCQ.cq_dequantize(
            *MiCoCQ.cq_split(w, 2, 128), 512, 2, 128))

    def test_torch_fake_quant_preserves_shape_and_reduces_error(self):
        w = torch.randn(8, 256)
        q = MiCoCQ.cq_fake_quant(w, 4)
        self.assertEqual(q.shape, w.shape)
        self.assertEqual(q.dtype, w.dtype)
        rng = np.random.default_rng(4)
        noisy = torch.from_numpy(rng.standard_normal((8, 256)).astype(np.float32))
        self.assertLess((q - w).abs().mean(), (noisy - w).abs().mean())


class TestAgainstArchive(unittest.TestCase):
    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_every_cq_tensor_matches_the_blob_formula(self):
        from MiCoCact import read_directory, read_header

        hdr = read_header(ARCHIVE)
        records = read_directory(ARCHIVE, hdr)
        seen = set()
        for r in records:
            if r["dtype"] != 3:
                continue
            out, in_dim = r["shape"]
            in_pad, row_bytes, norms = MiCoCQ.row_layout(in_dim, r["bits"], r["group"])
            self.assertEqual(r["nbytes"], out * row_bytes + out * norms * 2,
                             msg=f"tensor {r['index']}")
            self.assertEqual(in_pad % 8, 0)
            seen.add((r["bits"], in_pad, norms))
        self.assertEqual(seen, {(2, 128, 1), (2, 768, 6), (4, 768, 6), (4, 3072, 24)})

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_pack_unpack_round_trips_real_packed_bytes(self):
        from MiCoCact import read_directory, read_header

        with open(ARCHIVE, "rb") as stream:
            raw = stream.read()
        hdr = read_header(raw)
        for r in read_directory(raw, hdr):
            if r["dtype"] != 3:
                continue
            out, in_dim = r["shape"]
            in_pad, row_bytes, _ = MiCoCQ.row_layout(in_dim, r["bits"], r["group"])
            packed = np.frombuffer(raw, np.uint8, r["nbytes"], r["offset"])[
                :out * row_bytes].reshape(out, row_bytes)
            idx = MiCoCQ.unpack_lsb(packed, r["bits"], in_pad)
            np.testing.assert_array_equal(MiCoCQ.pack_lsb(idx, r["bits"]), packed)

    @unittest.skipUnless(_archive_available(), "needle3.cact not downloaded")
    def test_dequantize_resplit_recovers_every_index(self):
        from MiCoCact import CactArchive

        a = CactArchive(ARCHIVE)
        for name in ("embedding", "layer00.q_proj", "layer00.k_proj",
                     "mhc_phi_res", "engram0.tables", "confidence_head.probes"):
            idx, norms = a.cq_indices(name)
            rec = a.record(name)
            w = a.f32(name)
            idx2, _ = MiCoCQ.cq_split(w, rec["bits"], rec["group"])
            np.testing.assert_array_equal(
                idx, idx2, err_msg=f"{name}: dequantise/resplit is not a fixed point")


if __name__ == "__main__":
    unittest.main()
