"""Acceptance tests for the PyTorch Needle 3 -> ``.cact`` bridge (``MiCoNeedleGen``).

The integration assertions need the published archive (``data/needle/needle3.cact``);
those classes skip cleanly when it is
absent.  The tiny-model class always runs, so the writer/reader contract is still
exercised in a bare checkout.

What is proven here:

* a full archive round trip is **byte-identical** — every FP16/FP32/RAW tensor
  and every CQ tensor's packed indices *and* fp16 norms, not merely a close
  dequantisation;
* the written file satisfies ``CactArchive.check()``;
* the reloaded PyTorch model reproduces the five published greedy tokens;
* ``cq_size_report`` equals what ``export_cact`` writes, field for field;
* a wider bitwidth really widens and the round trip is a fixed point;
* a ladder rung's header/name remap matches ``MiCoCact.slice_archive`` while
  writing a container the loader can actually read back.
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from MiCoCQ import row_layout, unpack_lsb  # noqa: E402
from MiCoCact import (  # noqa: E402
    CQ,
    FP16,
    FP32,
    RAW,
    CactArchive,
    ladder_layer_indices,
    slice_archive,
)
from MiCoNeedleGen import archive_bit_map, cq_size_report, export_cact  # noqa: E402
from models.Needle import NeedleTiny, SimpleAttentionNetwork  # noqa: E402

ARCHIVE = os.path.join(REPO, "data", "needle", "needle3.cact")

#: published archive's dtype census
SOURCE_DTYPES = {FP16: 456, CQ: 122, FP32: 2, RAW: 1}

#: records ``MiCoCact.slice_archive`` reslices by row (see TestDepthRungs)
_ROW_SLICED = ("mhc_phi_pre", "mhc_phi_post", "mhc_phi_res", "confidence_head.probes")


def _reference_available():
    return os.path.exists(ARCHIVE)


def _unpack_cq(archive, name):
    """``(indices, fp16 norms)`` of a CQ record, straight from the packed blob."""
    rec = archive.record(name)
    out, in_dim = rec["shape"]
    in_pad, row_bytes, norms = row_layout(in_dim, rec["bits"], rec["group"])
    blob = archive.blob(name)
    packed = np.frombuffer(blob, np.uint8, out * row_bytes).reshape(out, row_bytes)
    idx = unpack_lsb(packed, rec["bits"], in_pad)
    nrm = np.frombuffer(blob[out * row_bytes:], np.float16,
                        out * norms).reshape(out, norms)
    return idx, nrm


def _canonical_row_slice(src, name, rows):
    """Sliced rows in the container's own ``packed || norms`` layout.

    Compute both regions independently, without using either slicer.
    """
    rec = src.record(name)
    out, in_dim = rec["shape"]
    _, packed_row, norms = row_layout(in_dim, rec["bits"], rec["group"])
    blob = src.blob(name)
    packed, norm = blob[:out * packed_row], blob[out * packed_row:]
    return (b"".join(packed[r * packed_row:(r + 1) * packed_row] for r in rows)
            + b"".join(norm[r * norms * 2:(r + 1) * norms * 2] for r in rows))


_ART = {}


def _reference_artifacts():
    """Export the reference archive once per process and cache every artifact."""
    if _ART:
        return _ART
    directory = tempfile.TemporaryDirectory(prefix="needle_gen_")
    unittest.addModuleCleanup(directory.cleanup)
    unittest.addModuleCleanup(_ART.clear)
    tmp = directory.name
    model = SimpleAttentionNetwork.from_archive(ARCHIVE)
    bits = archive_bit_map(ARCHIVE)
    roundtrip = os.path.join(tmp, "roundtrip.cact")
    info_rt = export_cact(model, roundtrip, per_tensor_bits=bits,
                          source_archive=ARCHIVE)
    bits4 = os.path.join(tmp, "bits4.cact")
    info_b4 = export_cact(model, bits4, bits=4, source_archive=ARCHIVE)
    model4 = SimpleAttentionNetwork.from_archive(bits4)
    bits4_again = os.path.join(tmp, "bits4_repeat.cact")
    info_b4b = export_cact(model4, bits4_again, per_tensor_bits=archive_bit_map(bits4),
                           source_archive=bits4)
    del model4
    _ART.update(tmp=tmp, model=model, bits=bits, roundtrip=roundtrip, info_rt=info_rt,
                bits4=bits4, info_b4=info_b4, bits4_again=bits4_again,
                info_b4b=info_b4b)
    return _ART


@unittest.skipUnless(_reference_available(), "needle3.cact not downloaded")
class TestRoundTrip(unittest.TestCase):
    """A written archive must be the source archive, bit for bit."""

    @classmethod
    def setUpClass(cls):
        cls.art = _reference_artifacts()
        cls.src = CactArchive(ARCHIVE)
        cls.out = CactArchive(cls.art["roundtrip"])

    def test_whole_file_is_byte_identical(self):
        with open(ARCHIVE, "rb") as a, open(self.art["roundtrip"], "rb") as b:
            self.assertEqual(a.read(), b.read(),
                             "the round-trip export is not the source archive byte "
                             "for byte; find the first differing record with "
                             "CactArchive.blob(name)")

    def test_every_tensor_is_reproduced_bit_for_bit(self):
        seen = {FP16: 0, FP32: 0, CQ: 0, RAW: 0}
        for name in self.src.names:
            rs, ro = self.src.record(name), self.out.record(name)
            self.assertEqual(rs["dtype"], ro["dtype"], name)
            self.assertEqual(tuple(rs["shape"]), tuple(ro["shape"]), name)
            self.assertEqual((rs["bits"], rs["group"]), (ro["bits"], ro["group"]),
                             f"{name}: CQ width/group changed")
            seen[rs["dtype"]] += 1
            if rs["dtype"] == CQ:
                idx_src, norms_src = _unpack_cq(self.src, name)
                idx_out, norms_out = _unpack_cq(self.out, name)
                np.testing.assert_array_equal(idx_src, idx_out,
                                              err_msg=f"{name}: packed indices")
                np.testing.assert_array_equal(
                    norms_src.view(np.uint16), norms_out.view(np.uint16),
                    err_msg=f"{name}: fp16 norms")
            else:
                self.assertEqual(self.src.blob(name), self.out.blob(name),
                                 f"{name}: raw bytes differ")
        self.assertEqual(seen, SOURCE_DTYPES)

    def test_counts_positions_and_tokenizer(self):
        self.assertEqual(len(self.out.names), len(self.out.records))
        self.assertEqual(len(self.out.records), self.art["info_rt"]["tensors"])
        self.assertEqual(len(self.out.records), len(self.src.records))
        self.assertEqual(self.out.size, self.src.size)
        self.assertEqual(self.art["info_rt"]["bytes"], os.path.getsize(self.art["roundtrip"]))
        self.assertEqual(self.out.blob("tokenizer"), self.src.blob("tokenizer"))
        self.assertEqual(self.out.names[-1], "tokenizer")


@unittest.skipUnless(_reference_available(), "needle3.cact not downloaded")
class TestStructuralValidity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.art = _reference_artifacts()
        cls.src = CactArchive(ARCHIVE)
        cls.out = CactArchive(cls.art["roundtrip"])

    def test_written_archive_checks_clean(self):
        self.assertEqual(self.out.check(), [])
        self.assertEqual(len(self.out.names), self.art["info_rt"]["tensors"])

    def test_header_geometry_and_codebooks_survive(self):
        for key in ("num_layers", "d_model", "num_heads", "num_kv_heads",
                    "qk_head_dim", "v_head_dim", "hada_n", "mhc_lanes",
                    "sliding_window", "engram_slots", "engram_sub_dim",
                    "num_engram_tables", "engram_conv_taps", "engram_conv_dilation",
                    "qkv_conv_taps", "kv_bits", "kv_window", "vocab_size", "out_vocab"):
            self.assertEqual(self.src.header[key], self.out.header[key], key)
        self.assertEqual(self.src.config.global_layers, self.out.config.global_layers)
        self.assertEqual(self.src.config.engram_sites, self.out.config.engram_sites)
        self.assertEqual(self.src.config.engram_orders, self.out.config.engram_orders)
        self.assertEqual(self.src.head_codes, self.out.head_codes)
        np.testing.assert_array_equal(self.src.codebooks, self.out.codebooks)


@unittest.skipUnless(_reference_available(), "needle3.cact not downloaded")
class TestSizeReport(unittest.TestCase):
    """``cq_size_report`` must equal what ``export_cact`` actually wrote."""

    @classmethod
    def setUpClass(cls):
        cls.art = _reference_artifacts()

    def test_from_archive_report_equals_export(self):
        report = cq_size_report(self.art["model"], per_tensor_bits=self.art["bits"])
        self.assertEqual(report, self.art["info_rt"]["size_report"])
        self.assertEqual(report["total_bytes"], 35_197_436)
        self.assertEqual(self.art["info_rt"]["tokenizer_bytes"], 109_140)
        self.assertEqual(self.art["info_rt"]["bytes"], 35_335_380)

    def test_bits4_report_equals_export(self):
        report = cq_size_report(self.art["model"], bits=4)
        self.assertEqual(report, self.art["info_b4"]["size_report"])

    def test_breakdowns_sum_to_the_total(self):
        report = cq_size_report(self.art["model"], per_tensor_bits=self.art["bits"])
        self.assertEqual(sum(r["bytes"] for r in report["by_kind"].values()),
                         report["total_bytes"])
        self.assertEqual(sum(report["by_width"].values()), report["total_bytes"])
        self.assertEqual(sum(report["by_dtype"].values()), report["total_bytes"])
        self.assertEqual(report["total_bytes"], self.art["info_rt"]["tensor_bytes"])

    def test_from_archive_widths_match_the_documented_census(self):
        report = cq_size_report(self.art["model"], per_tensor_bits=self.art["bits"])
        self.assertAlmostEqual(report["by_width"]["2"] / 1e6, 29.90, delta=0.02)
        self.assertAlmostEqual(report["by_width"]["4"] / 1e6, 4.04, delta=0.02)
        self.assertAlmostEqual(report["by_dtype"]["fp16"] / 1e6, 1.25, delta=0.02)
        self.assertAlmostEqual(report["by_dtype"]["fp32"] / 1e6, 0.01, delta=0.005)

    def test_wider_widths_cost_more(self):
        sizes = [cq_size_report(self.art["model"], bits=b)["total_bytes"]
                 for b in (2, 3, 4)]
        self.assertLess(sizes[0], sizes[1])
        self.assertLess(sizes[1], sizes[2])


@unittest.skipUnless(_reference_available(), "needle3.cact not downloaded")
class TestBitsWidening(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.art = _reference_artifacts()

    def test_bits4_is_larger_and_all_records_are_4_bit(self):
        self.assertGreater(self.art["info_b4"]["bytes"], os.path.getsize(ARCHIVE))
        archive = CactArchive(self.art["bits4"])
        widths = {archive.record(n)["bits"] for n in archive.names
                  if archive.record(n)["dtype"] == CQ}
        self.assertEqual(widths, {4})

    def test_bits4_round_trip_is_a_fixed_point(self):
        with open(self.art["bits4"], "rb") as a, open(self.art["bits4_again"], "rb") as b:
            self.assertEqual(a.read(), b.read(),
                             "export -> from_archive -> export is not idempotent at 4 bits")

    def test_reloading_the_export_reproduces_its_weights(self):
        first = SimpleAttentionNetwork.from_archive(self.art["bits4"])
        second = SimpleAttentionNetwork.from_archive(self.art["bits4_again"])
        pa, pb = dict(first.named_parameters()), dict(second.named_parameters())
        self.assertEqual(set(pa), set(pb))
        for name in pa:
            self.assertTrue(torch.equal(pa[name], pb[name]), name)


@unittest.skipUnless(_reference_available(), "needle3.cact not downloaded")
class TestDepthRungs(unittest.TestCase):
    """A rung must remap exactly like ``slice_archive`` and still load."""

    @classmethod
    def setUpClass(cls):
        cls.art = _reference_artifacts()
        cls.src = CactArchive(ARCHIVE)
        cls.model = cls.art["model"]

    def _rows(self, depth):
        cfg = self.src.config
        lanes = cfg.mhc_lanes
        keep = list(ladder_layer_indices(cfg.num_layers, depth))
        head_rows = [0] + [layer + 1 for layer in keep]
        rows = {
            "mhc_phi_pre": [layer * lanes + j for layer in keep for j in range(lanes)],
            "mhc_phi_post": [layer * lanes + j for layer in keep for j in range(lanes)],
            "mhc_phi_res": [layer * lanes * lanes + j
                            for layer in keep for j in range(lanes * lanes)],
        }
        per = self.model.heads["confidence_head"].num_probes
        rows["confidence_head.probes"] = [r * per + j for r in head_rows for j in range(per)]
        return keep, head_rows, rows

    def test_rung_matches_slice_archive_remap_and_is_loadable(self):
        for depth in (2, 4, 8):
            with self.subTest(depth=depth):
                mine = os.path.join(self.art["tmp"], f"mine_d{depth}.cact")
                info = export_cact(self.model, mine, depth=depth,
                                   per_tensor_bits=self.art["bits"],
                                   source_archive=ARCHIVE)
                sliced = os.path.join(self.art["tmp"], f"slice_d{depth}.cact")
                slice_archive(ARCHIVE, depth, sliced)
                theirs, ours = CactArchive(sliced), CactArchive(mine)

                self.assertEqual(len(ours.records), info["tensors"])
                self.assertEqual(theirs.names, ours.names)
                self.assertEqual(ours.raw, theirs.raw,
                                 f"depth {depth}: model export differs from archive slice")
                for key, value in theirs.header.items():
                    if key == "directory_offset":
                        continue
                    self.assertEqual(value, ours.header[key], f"depth {depth}: {key}")

                keep, head_rows, rows = self._rows(depth)
                self.assertEqual(ours.config.num_layers, depth)
                self.assertEqual(ours.config.global_layers,
                                 tuple(sorted(
                                     {l: i for i, l in enumerate(keep)}[l]
                                     for l in self.src.config.global_layers if l in keep)))
                for name in theirs.names:
                    if name in _ROW_SLICED:
                        self.assertEqual(ours.blob(name),
                                         _canonical_row_slice(self.src, name, rows[name]),
                                         f"depth {depth}: {name}")
                    elif name == "confidence_head.gain":
                        self.assertEqual(theirs.blob(name), ours.blob(name))
                        self.assertEqual(tuple(ours.record(name)["shape"]),
                                         (len(head_rows),
                                          self.model.heads["confidence_head"].num_probes))
                    else:
                        self.assertEqual(theirs.blob(name), ours.blob(name),
                                         f"depth {depth}: {name}")

                rung = SimpleAttentionNetwork.from_archive(mine)
                reference = SimpleAttentionNetwork.from_archive(ARCHIVE, depth=depth)
                pa, pb = dict(rung.named_parameters()), dict(reference.named_parameters())
                self.assertEqual(set(pa), set(pb))
                for name in pa:
                    self.assertTrue(torch.equal(pa[name], pb[name]),
                                    f"depth {depth}: {name}")
                tokens = torch.tensor([[2, 10, 20, 30, 40]])
                with torch.inference_mode():
                    torch.testing.assert_close(rung(tokens, quant=True, kv_quant=True),
                                               reference(tokens, quant=True, kv_quant=True),
                                               rtol=0, atol=0)


@unittest.skipUnless(_reference_available(), "needle3.cact not downloaded")
class TestPublishedGreedyTokens(unittest.TestCase):
    @torch.inference_mode()
    def test_reload_matches_published_greedy_tokens(self):
        art = _reference_artifacts()
        source = art["model"].eval()
        reloaded = SimpleAttentionNetwork.from_archive(art["roundtrip"]).eval()
        for kv_quant in (False, True):
            with self.subTest(kv_quant=kv_quant):
                ids = [2, 10, 20, 30, 40]
                for _ in range(5):
                    tokens = torch.tensor([ids])
                    logits = reloaded(tokens, quant=True, kv_quant=kv_quant)
                    torch.testing.assert_close(logits, source(tokens, quant=True, kv_quant=kv_quant),
                                               rtol=0, atol=0)
                    ids.append(logits[0, -1].argmax().item())
                self.assertEqual(ids[5:], [455, 8110, 624, 1770, 511])


class TestTinyModelContract(unittest.TestCase):
    """Always-on checks that do not need the published archive."""

    def test_export_reload_and_fixed_point(self):
        model = NeedleTiny()
        tokenizer = bytes(range(32))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tiny.cact")
            again = os.path.join(tmp, "tiny2.cact")
            info = export_cact(model, path, bits=3, tokenizer=tokenizer)
            archive = CactArchive(path)
            self.assertEqual(archive.check(), [])
            self.assertEqual(len(archive.names), len(archive.records))
            self.assertEqual(archive.records[-1]["dtype"], RAW)
            self.assertEqual(archive.blob("tokenizer"), tokenizer)
            self.assertEqual(info["bytes"], os.path.getsize(path))
            self.assertEqual(info["tensors"], len(archive.records))

            self.assertEqual(cq_size_report(model, bits=3), info["size_report"])

            reloaded = SimpleAttentionNetwork.from_archive(path)
            export_cact(reloaded, again, bits=3, tokenizer=tokenizer)
            with open(path, "rb") as a, open(again, "rb") as b:
                self.assertEqual(a.read(), b.read())

    def test_per_tensor_bits_hook_reaches_the_records(self):
        model = NeedleTiny()
        tokenizer = b"\x00" * 8
        with tempfile.TemporaryDirectory() as tmp:
            by_name = os.path.join(tmp, "by_name.cact")
            export_cact(model, by_name, bits=2,
                        per_tensor_bits={"layer00.q_proj": 4}, tokenizer=tokenizer)
            archive = CactArchive(by_name)
            self.assertEqual(archive.record("layer00.q_proj")["bits"], 4)
            self.assertEqual(archive.record("layer01.q_proj")["bits"], 2)
            self.assertEqual(archive.record("embedding")["bits"], 2)

            by_block = os.path.join(tmp, "by_block.cact")
            export_cact(model, by_block, bits=2, per_tensor_bits={1: 3},
                        tokenizer=tokenizer)
            archive = CactArchive(by_block)
            self.assertEqual(archive.record("layer01.q_proj")["bits"], 3)
            self.assertEqual(archive.record("layer01.gate_proj")["bits"], 3)
            self.assertEqual(archive.record("layer00.q_proj")["bits"], 2)

            def pick(name, block):
                return 4 if name == "embedding" else None

            by_callable = os.path.join(tmp, "by_callable.cact")
            export_cact(model, by_callable, bits=2, per_tensor_bits=pick,
                        tokenizer=tokenizer)
            archive = CactArchive(by_callable)
            self.assertEqual(archive.record("embedding")["bits"], 4)
            self.assertEqual(archive.record("layer00.q_proj")["bits"], 2)

    def test_export_refuses_to_drop_the_tokenizer(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "tokenizer"):
                export_cact(NeedleTiny(), os.path.join(tmp, "bad.cact"), bits=2)


if __name__ == "__main__":
    unittest.main()
