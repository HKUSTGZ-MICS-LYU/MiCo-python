"""Needle 3 scanned Flax checkpoints and direct CQ export, without external weights."""

import json
import struct
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from MiCoCact import CactArchive, CactIndex, cq_tensor, slice_archive
from MiCoNeedleGen import archive_bit_map, cq_tensor_inverse, export_cact
from mico_cactus.master import export_master, load_master
from mico_cactus.policy import NeedlePolicy
from mico_cactus.variants import VariantBank
from models.Needle import NeedleConfig, SimpleAttentionNetwork


def _flax(model):
    """Build an independent, layer-scanned safetensors fixture from torch modules."""
    head = model.heads["confidence_head"]
    weights = {"embedding/embedding": model.embedding.weight,
               "stack/final_norm/scale": model.final_norm.scale,
               "confidence_head/probes": head.probes,
               "confidence_head/gain": head.gain,
               "confidence_head/query": head.query,
               "confidence_head/row_bias": head.row_bias,
               "confidence_head/proj/kernel": head.proj.weight.T,
               "confidence_head/proj/bias": head.proj.bias}
    for i, site in enumerate(model.engrams):
        weights[f"engrams_{i}/embedding"] = site.embedding
        weights[f"engrams_{i}/key_proj/kernel"] = site.key_proj.weight.T
        weights[f"engrams_{i}/value_proj/kernel"] = site.value_proj.weight.T
        weights[f"engrams_{i}/taps"] = site.taps
    for name in ("pre", "post", "res"):
        weights[f"stack/mhc_a_{name}"] = torch.cat([getattr(b.mhc, "a_" + name) for b in model.layers])
        weights[f"stack/mhc_b_{name}"] = torch.stack([getattr(b.mhc, "b_" + name) for b in model.layers])
        weights[f"stack/mhc_phi_{name}"] = torch.stack(
            [getattr(b.mhc, "phi_" + name).weight.T for b in model.layers])

    def layer(b):
        result = {"ZCRMSNorm_0/scale": b.norm_in.scale, "attn_gate": b.attn_gate[0],
                  "post_attn_norm/scale": b.post_norm.scale, "pre_hada_norm/scale": b.pre_hada.scale}
        for key, p in b.self_attn.named_parameters():
            if key.endswith(".weight"):
                key, p = key.replace(".weight", ".kernel"), p.T
            result["self_attn/" + key.replace(".", "/")] = p
        result.update(("hadamard_mlp/" + k, p) for k, p in b.hadamard_mlp.named_parameters())
        return result

    blocks = [layer(b) for b in model.layers]
    for key in blocks[0]:
        weights["stack/layers/block/" + key] = torch.stack([b[key] for b in blocks])
    return {k: p.detach().half().contiguous() for k, p in weights.items()}


class TestNeedleMaster(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cfg = NeedleConfig(vocab_size=32, d_model=128, num_heads=4, num_kv_heads=1,
                           num_layers=4, qk_head_dim=16, v_head_dim=32, max_seq_len=64,
                           engram_slots=8, engram_layers=(1, 3), global_layers=(2, 3),
                           mhc_lanes=2, confidence_probes=3, confidence_queries=2,
                           kv_window=16, rope_theta=12345.)
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(71)
            cls.original = SimpleAttentionNetwork(cfg)
            for p in cls.original.parameters():
                p.normal_(std=0.05)  # distinct scalar gates, mHC biases and probe rows too
            # The archive intentionally has unrelated learned values. Only its
            # geometry, permutations and attachments may be used by the loader.
            template = SimpleAttentionNetwork(cfg)
            template.hada_p1.copy_(template.hada_p1.roll(3))
            template.hada_p2.copy_(template.hada_p2.roll(7))
        cls.params = _flax(cls.original)
        cls.master = cls.root / "tiny.safetensors"
        cls.metadata = {"format_version": "2", "config": json.dumps(asdict(cfg))}
        save_file(cls.params, cls.master, metadata=cls.metadata)
        raw = struct.pack("<5IBBH", cfg.vocab_size, 0, 1, 2, 3, 1, 1, 0)
        raw += b"".join(struct.pack("<fBHB", 0., 0, 1, 65 + i) for i in range(cfg.vocab_size))
        src = cls.root / "full.cact"
        export_cact(template, src, tokenizer=raw)
        cls.archive = CactArchive(src)
        cls.model = load_master(cls.master, cls.archive)

    def test_every_parameter_from_safetensors(self):
        self.assertFalse(self.model.training)
        self.assertEqual(self.model.state_dict().keys(), self.original.state_dict().keys())
        for key, p in self.original.named_parameters():
            loaded = self.model.get_parameter(key)
            self.assertEqual(loaded.dtype, torch.float32)
            self.assertTrue(torch.equal(loaded, p.half().float()), key)
        for name in ("hada_p1", "hada_p2", "heads_manifest"):
            src = "heads.manifest" if name == "heads_manifest" else name
            np.testing.assert_array_equal(self.model.get_buffer(name).numpy(), self.archive.f32(src))

    def test_mixed_rung_uses_new_names_and_raw_l2_norms(self):
        dst = self.root / "mixed.cact"
        sliced = self.root / "slice.cact"
        slice_archive(self.archive.path, 2, sliced)
        ref = CactArchive(sliced)
        bits = archive_bit_map(ref)
        bits.update({"layer01.q_proj": 4, "engram0.tables": 4, "confidence_head.query": 2})
        info = export_master(self.model, self.archive, dst, depth=2, bits=bits)
        self.assertEqual(info["kept_layers"], (0, 3))
        got = CactArchive(dst)
        CactIndex(got.raw, validate_tokenizer=True)
        self.assertEqual(got.config, ref.config)
        self.assertEqual(archive_bit_map(got), bits)
        for name in ("tokenizer", "hada_p1", "hada_p2", "heads.manifest"):
            self.assertEqual(got.blob(name), ref.blob(name))
        probes = self.params["confidence_head/probes"][[0, 1, 4]].flatten(0, 1)
        phis = self.params["stack/mhc_phi_res"][[0, 3]].transpose(1, 2).flatten(0, 1)
        matrices = {"embedding": self.params["embedding/embedding"],
                    "layer01.q_proj": self.params["stack/layers/block/self_attn/q_proj/kernel"][3].T,
                    "engram0.tables": self.params["engrams_1/embedding"].flatten(0, 1),
                    "mhc_phi_res": phis, "confidence_head.probes": probes,
                    "confidence_head.query": self.params["confidence_head/query"]}
        for name, matrix in matrices.items():
            expected = cq_tensor(name, matrix.contiguous().float().numpy(), bits[name])
            self.assertEqual(got.blob(name), expected.blob, name)
        inverse = cq_tensor_inverse("embedding", matrices["embedding"].numpy(), bits["embedding"])
        self.assertNotEqual(got.blob("embedding"), inverse.blob)
        np.testing.assert_array_equal(got.f32("confidence_head.row_bias"),
                                      self.params["confidence_head/row_bias"][:, [0, 1, 4]])
        loaded = SimpleAttentionNetwork.from_archive(got).eval()
        with torch.inference_mode():
            logits = loaded(torch.tensor([[2, 3, 4]]), quant=True, kv_quant=True)
            self.assertTrue(torch.isfinite(logits).all())

    def test_full_export_is_reproducible_and_budgeted(self):
        policy = NeedlePolicy(self.archive)
        dst = self.root / "export.cact"
        outputs = []
        for widths in (policy.source, (4,) * len(policy.knobs), policy.source):
            bits = policy.bits(widths)
            export_master(self.model, self.archive, dst, depth=4, bits=bits)
            self.assertEqual(dst.stat().st_size, policy.size(widths))
            self.assertEqual(archive_bit_map(dst), bits)
            outputs.append(dst.read_bytes())
        self.assertNotEqual(outputs[0], outputs[1])
        self.assertEqual(outputs[0], outputs[2])

    def test_banked_ladder_matches_direct_mixed_export(self):
        rung = self.root / 'rung.cact'
        slice_archive(self.archive.path, 2, rung)
        archive = CactArchive(rung)
        policy = NeedlePolicy(archive)
        widths = tuple((2, 4)[i % 2] for i in range(len(policy.knobs)))
        bits = policy.bits(widths)
        bank = VariantBank(archive, policy, self.root, master=self.model, full=self.archive)
        got = bank.export(self.root / 'banked.cact', bits)
        direct = self.root / 'direct.cact'
        export_master(self.model, self.archive, direct, depth=2, bits=bits)
        self.assertEqual(got.raw, direct.read_bytes())
        self.assertEqual(got.size, policy.size(widths))

    def test_strict_checkpoint_structure_and_metadata(self):
        bad = self.root / "bad.safetensors"
        q = "stack/layers/block/self_attn/q_proj/kernel"
        config = json.loads(self.metadata["config"])
        missing = dict(self.params)
        missing.pop("confidence_head/query")
        for params, meta, error in (
            (missing, {}, "missing"), ({**self.params, "junk": torch.zeros(1)}, {}, "unexpected"),
            ({**self.params, q: self.params[q].transpose(1, 2).contiguous()}, {}, "shape"),
            ({**self.params, q: self.params[q][:-1]}, {}, "shape"),
            ({**self.params, q: self.params[q].int()}, {}, "dtype"),
            ({**self.params, "confidence_head/proj/bias": torch.tensor([float("nan")])}, {}, "non-finite"),
            (self.params, {"format_version": "9"}, "format_version"),
            (self.params, {"config": "{}"}, "config"),
            (self.params, {"config": json.dumps({**config, "rope_theta": 999.})}, "rope_theta"),
            (self.params, {"config": json.dumps({**config, "global_layers": [0, 3]})}, "global_layers"),
            (self.params, {"config": json.dumps({**config, "engram_layers": [1.1, 3]})}, "engram_layers"),
            (self.params, {"config": json.dumps({**config, "pad_token_id": 2})}, "pad_token_id"),
        ):
            with self.subTest(error=error):
                save_file(params, bad, metadata={**self.metadata, **meta})
                with self.assertRaisesRegex(ValueError, error):
                    load_master(bad, self.archive)
        with self.assertRaisesRegex(ValueError, "safetensors"):
            load_master(self.root / "unsafe.pkl", self.archive)

    def test_invalid_archive_attachments(self):
        bad = self.root / "broken.cact"
        for name in ("hada_p1", "tokenizer"):
            raw = bytearray(self.archive.raw)
            struct.pack_into("<f", raw, self.archive.record(name)["offset"], -1.)
            bad.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, name):
                load_master(self.master, CactArchive(bad))

    def test_reject_invalid_or_incomplete_policy_and_wrong_source(self):
        dst = self.root / "invalid.cact"
        bits = archive_bit_map(self.archive)
        partial = dict(bits)
        partial.pop("embedding")
        for depth, widths in ((1, bits), (5, bits), (4., bits), (2, bits), (4, partial),
                              (4, {**bits, "unknown": 2}),
                              *((4, {**bits, "embedding": n}) for n in (True, "2", 2., 3, 8))):
            with self.subTest(depth=depth), self.assertRaises(ValueError):
                export_master(self.model, self.archive, dst, depth=depth, bits=widths)
        with self.assertRaisesRegex(ValueError, "load_master"):
            export_master(SimpleAttentionNetwork.from_archive(self.archive), self.archive,
                          dst, depth=4, bits=bits)
        other = self.root / "other.cact"
        export_cact(self.original, other, source_archive=self.archive)
        with self.assertRaisesRegex(ValueError, "matching"):
            export_master(self.model, CactArchive(other), dst, depth=4, bits=bits)
        with self.assertRaisesRegex(ValueError, "encoding mode"):
            export_cact(self.model, dst, source_archive=self.archive, cq_mode="typo")
        for original in (self.master, self.archive.path):
            with self.assertRaisesRegex(ValueError, "overwrite"):
                export_master(self.model, self.archive, original, depth=4, bits=bits)
        self.assertFalse(dst.exists())


if __name__ == "__main__":
    unittest.main()
