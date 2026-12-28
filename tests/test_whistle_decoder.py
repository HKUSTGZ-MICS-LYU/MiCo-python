"""Offline Whistle decoder tests: a synthetic CQ archive and a NumPy oracle."""

import json
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import wave

import numpy as np
import torch
from safetensors.torch import save_file

from MiCoCact import (
    CQ, FP16, CactArchive, CactConfig, WhistleArchive, _decoder_layout, _whistle_layout,
    cq_tensor, fp16_tensor, fp32_tensor, write_cact,
)
from mico_cactus.audio import run_whistle
from mico_cactus.distill import Distillation
from mico_cactus.evaluate import search_cq
from mico_cactus.policy import WhistlePolicy
from mico_cactus.variants import VariantBank, WhistleMaster
from models.WhistleDecoder import WhistleDecoder
from needle_ref import NeedleRef, _sigmoid, _softmax, fake_quant_act, rms_unit, zcrmsnorm


def _fixture(path):
    # Different BOS/EOS and language IDs from the release; Q/K and V widths
    # differ and only *self* attention has fewer KV heads than queries.
    pieces = [b"<s>", b"<unk>", b"<pad>", b"</s>", b"a", b"b", b"c", b".", b"<|de|>", b"<|pt-BR|>"]
    raw = struct.pack("<5IBB2x", len(pieces), 2, 3, 0, 1, 0, 0)
    for piece, kind in zip(pieces, (2, 1, 2, 2, 0, 0, 0, 0, 3, 3)):
        raw += struct.pack("<fBH", 0., kind, len(piece)) + piece
    cfg = CactConfig(vocab_size=10, out_vocab=0, d_model=16, num_heads=2, num_kv_heads=1,
                     num_layers=2, qk_head_dim=4, v_head_dim=8, max_seq_len=8, hada_n=16,
                     mhc_lanes=2, sliding_window=0, global_layers=(), qkv_conv_taps=2,
                     engram_slots=16, engram_sub_dim=8, num_engram_tables=2, engram_conv_taps=2,
                     engram_conv_dilation=3, engram_seed_heads=0, engram_orders=(2, 3),
                     engram_sites=(1,), rope_theta=10000., kv_bits=8, kv_window=0,
                     num_tensors=0, cb_len=28)
    manifest = (3246, 1, 8, 1, 2, 3, 4, 1, 4, 16000, 16, 16, 8)
    rng = np.random.default_rng(451)
    tensors = []
    for name, kind, shape in (*_decoder_layout(cfg), *_whistle_layout(cfg, manifest)):
        if name == "audio.manifest":
            tensors.append(fp32_tensor(name, manifest))
        elif name in ("hada_p1", "hada_p2"):
            tensors.append(fp32_tensor(name, rng.permutation(cfg.hada_n)))
        else:
            arr = rng.normal(0., 0.3, shape)
            if name == 'mel':
                arr = np.abs(arr)
            if kind == CQ:
                tensors.append(cq_tensor(name, arr, 4))
            else:
                tensors.append((fp16_tensor if kind == FP16 else fp32_tensor)(name, arr))
    write_cact(path, cfg, tensors, tokenizer=raw)
    return WhistleArchive(path)


class TestWhistleSearch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = _fixture(self.root / 'tiny.cact')
        self.audio = self.root / 'clip.wav'
        with wave.open(str(self.audio), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', ''))
            stream.writeframes(np.arange(200, dtype='<i2').tobytes())
        self.inputs = self.root / 'inputs.jsonl'
        self.inputs.write_text(json.dumps({'audio': self.audio.name}))

    def test_reject_mistyped_or_scrambled_tail(self):
        with self.assertRaises(ValueError):
            CactArchive(self.source.path)
        for name in ('encoder00.pw1', 'layer00.cross.q_proj', 'encoder00.dw', 'stem.out'):
            record = self.source.record(name)
            raw = bytearray(self.source.raw)
            offset = self.source.header['directory_offset'] + record['index'] * 44
            # Same allocation for transposed FP16, or CQ with one more logical
            # input within the padded group. Must fail at the semantic schema.
            rows, cols = record['shape']
            new_shape = (cols, rows) if record['dtype'] == FP16 else (rows, cols + 1)
            struct.pack_into('<2I', raw, offset + 4, *new_shape)
            bad = self.root / 'bad.cact'
            bad.write_bytes(raw)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'expected'):
                WhistleArchive(bad)

    def test_feature_policy_preserves_decoder_and_raw_out_vocab(self):
        p = WhistlePolicy(self.source, encoder_only=True)
        self.assertEqual(p.knobs, ('encoder00', 'encoder_mhc', 'stem'))
        self.assertIn('layer00.cross.q_proj', p.frozen)
        self.assertIn('embedding', p.frozen)
        bank = VariantBank(self.source, p, self.root)
        path = self.root / 'export.cact'
        self.assertEqual(bank.export(path, p.bits(p.source)).raw, self.source.raw)
        for i in range(len(p.knobs)):
            widths = list(p.source)
            widths[i] = 2
            candidate = bank.export(path, p.bits(widths))
            self.assertEqual(candidate.header['out_vocab'], 0)
            self.assertEqual(candidate.size, p.size(widths))
            self.assertLess(candidate.size, self.source.size)
            for key in p.frozen:
                self.assertEqual(candidate.blob(key), self.source.blob(key))
        distill = Distillation(self.source, 'cosine', self.inputs)
        self.assertEqual(distill.score(self.source)['cosine'], 1.)
        self.assertLess(distill.score(candidate)['cosine'], 1.)

    def test_audio_kl_search_scores_language_and_text_without_labels(self):
        policy = WhistlePolicy(self.source)
        self.assertFalse(policy.frozen)
        self.assertIn('cross01', policy.knobs)
        self.assertIn('encoder00', policy.knobs)
        result = search_cq(self.source.path, self.root / 'best.cact', family='whistle',
                           objective='kl', calibration=self.inputs, max_new=3,
                           budget=self.source.size, n_inits=2, n_iter=0)
        self.assertEqual(result['calibration_loss'], 0.)
        self.assertGreater(result['trials'][0]['loss'], 0.)
        self.assertTrue(2 <= result['trials'][0]['positions'] <= 4)
        self.assertIsNone(result['holdout'])
        with self.assertRaisesRegex(ValueError, 'overlap'):
            Distillation(self.source, 'kl', self.inputs, holdout=self.inputs, max_new=3)

    def test_master_matrix_layout_and_incomplete_checkpoint(self):
        # This synthetic encoder has one block, the decoder has two. K/V are
        # grouped in self-attention, but not in cross-attention.
        params = {'embedding/embedding': (10, 16), 'stem/out/kernel': (8, 16),
                  'engrams_0/embedding': (2, 16, 8), 'engrams_0/key_proj/kernel': (16, 16),
                  'engrams_0/value_proj/kernel': (16, 16), 'encoder/layers/block/pw1/kernel': (1, 16, 32),
                  'encoder/layers/block/pw2/kernel': (1, 16, 16)}
        for section, count in (('stack', 2), ('encoder', 1)):
            for kind, width in (('pre', 2), ('post', 2), ('res', 4)):
                params[f'{section}/mhc_phi_{kind}'] = (count, 32, width)
            for kind, width in (('q', 8), ('k', 4), ('v', 8), ('gate', 16), ('out', 16)):
                params[f'{section}/layers/block/self_attn/{kind}_proj/kernel'] = (count, 16, width)
                if section == 'stack':
                    out = width * 2 if kind in ('k', 'v') else width
                    params[f'stack/layers/block/cross_attn/{kind}_proj/kernel'] = (count, 16, out)
        g = torch.Generator().manual_seed(7)
        params = {key: torch.randn(shape, generator=g) for key, shape in params.items()}
        config = dict(text=8, dim=16, kv_heads=1, qk_dim=4, v_dim=8, enc_layers=1, dec_layers=2,
                      conv_kernel=3, taps=2, lanes=2, enc_lanes=2, sites=[1], orders=[2, 3],
                      slots=16, hashes=1, stem=4, stem_stages=1, rope=10000., mels=4, rate=16000,
                      fft=16, win=16, hop=8, max_tokens=8, pad=2, eos=3, bos=0)
        path = self.root / 'master.safetensors'
        save_file(params, path, metadata={'config': json.dumps(config)})
        master = WhistleMaster(self.source.path, path)
        full = WhistlePolicy(self.source)
        self.assertEqual(set(master.matrices), set(full.bits(full.source)))
        np.testing.assert_array_equal(master.f32('encoder00.pw1'), params['encoder/layers/block/pw1/kernel'][0].T)
        np.testing.assert_array_equal(master.f32('layer01.cross.k_proj'),
                                      params['stack/layers/block/cross_attn/k_proj/kernel'][1].T)
        np.testing.assert_array_equal(master.f32('mhc_phi_res'), params['stack/mhc_phi_res'].transpose(1, 2).flatten(0, 1))
        np.testing.assert_array_equal(master.f32('mel'), self.source.f32('mel'))
        policy = WhistlePolicy(self.source, encoder_only=True)
        bank = VariantBank(self.source, policy, self.root, master=master)
        got = bank.export(self.root / 'master.cact', policy.bits(policy.source))
        expected = cq_tensor('encoder00.pw1', params['encoder/layers/block/pw1/kernel'][0].T.contiguous(), 4)
        self.assertEqual(got.blob('encoder00.pw1'), expected.blob)
        self.assertEqual(got.blob('layer01.cross.k_proj'), self.source.blob('layer01.cross.k_proj'))
        params.pop('encoder/layers/block/pw2/kernel')
        save_file(params, self.root / 'bad.safetensors', metadata={'config': json.dumps(config)})
        with self.assertRaisesRegex(ValueError, 'missing Whistle master parameter'):
            WhistleMaster(self.source.path, self.root / 'bad.safetensors')

    def test_silence_is_not_an_asr_target(self):
        with wave.open(str(self.audio), 'wb') as stream:
            stream.setparams((1, 2, 16000, 0, 'NONE', ''))
            stream.writeframes(bytes(400))
        result = run_whistle(self.source, self.audio, max_new=2)
        self.assertTrue(result['digital_silence'])
        self.assertEqual(result['text'], '')
        with self.assertRaisesRegex(ValueError, 'silence'):
            Distillation(self.source, 'kl', self.inputs, max_new=2).score(self.source)


class _AudioRef(NeedleRef):
    """Insert the independent NumPy cross branch into the Needle oracle."""

    def __init__(self, archive, memory):
        super().__init__(archive, kv_quant=True)
        angles = np.outer(np.arange(len(memory)), np.geomspace(1., 1e-4, self.d // 2))
        pe = np.concatenate([np.sin(angles), np.cos(angles)], axis=-1)
        self.mem = fake_quant_act(memory + _sigmoid(archive.f32("pe_gate")) * pe)

    def _block(self, x, li, mask, rope, taps_ok, ek, ev, sflags, quant, trace=None):
        w = self.layers[li]
        alpha = _sigmoid(np.einsum("td,std->st", rms_unit(x), rms_unit(ek)) / np.sqrt(self.d))
        x = x + np.einsum("s,st,std->td", sflags, alpha, ev)
        h = self._attention(zcrmsnorm(x, w["norm_in"]), li, mask, rope, taps_ok, quant)
        x = x + _sigmoid(w["attn_gate"]) * zcrmsnorm(h, w["post_norm"])

        def get(key):
            return self.archive.f32(f"layer{li:02d}.{key}")

        def project(value, key):
            z = (value @ get(f"cross.{key}_proj").T).reshape(len(value), self.h, -1)
            if key != "v":
                z = zcrmsnorm(z, get(f"cross_{key}_norm"))
            return fake_quant_act(z) if key == "q" else self._quant_kv(z, quant)

        h = fake_quant_act(zcrmsnorm(x, get("cross_norm")))
        q, k, v = project(h, "q"), project(self.mem, "k"), project(self.mem, "v")
        probs = _softmax(np.einsum("thd,fhd->htf", q, k) / np.sqrt(self.qk))
        out = np.einsum("htf,fhd->thd", probs, v).reshape(len(x), -1)
        out = fake_quant_act(out * _sigmoid(h @ get("cross.gate_proj").T)) @ get("cross.out_proj").T
        x = x + _sigmoid(get("cross_gate")) * zcrmsnorm(out, get("post_cross_norm"))
        return x + self._hadamard_mlp(zcrmsnorm(x, w["pre_hada"]), li)


class TestWhistleDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            cls.archive = _fixture(Path(folder) / "tiny.cact")
        cls.model = WhistleDecoder.from_archive(cls.archive).eval()
        cls.memory = torch.randn(5, 16, generator=torch.Generator().manual_seed(16))

    @torch.inference_mode()
    def test_numpy_parity_and_causality(self):
        tokens = torch.tensor([[0, 9, 4, 6, 4, 5, 6, 5]])
        original = self.memory.clone()
        logits = self.model(tokens, self.memory)
        self.assertEqual(logits.shape, (1, 8, 10))
        expected = _AudioRef(self.archive, self.memory.numpy()).forward(tokens[0].tolist())
        np.testing.assert_allclose(logits[0].numpy(), expected, atol=3e-6, rtol=1e-5)
        torch.testing.assert_close(self.model(tokens[:, :4], self.memory), logits[:, :4])
        self.assertFalse(torch.allclose(self.model(tokens, self.memory.flip(0)), logits))
        torch.testing.assert_close(self.memory, original)

    @torch.inference_mode()
    def test_greedy_prefixes_match_forward(self):
        model = self.model
        self.assertEqual(model.languages, ("de", "pt-BR"))
        ids = model.generate(self.memory, max_new_tokens=6)
        tokens = torch.tensor([[0, *ids[:-1]]])
        logits = model(tokens, self.memory)[0]
        self.assertEqual(ids[0], 8 + logits[0, 8:].argmax().item())
        self.assertEqual(ids[1:], logits[1:, :8].argmax(-1).tolist())
        self.assertTrue(len(ids) == 7 or ids[-1] == 3)

    @torch.inference_mode()
    def test_float_kv_still_quantizes_activations_and_queries(self):
        tokens = torch.tensor([[0, 8, 5]])
        with patch.object(self.archive, "config", replace(self.archive.config, kv_bits=0)):
            model = WhistleDecoder.from_archive(self.archive).eval()
            ref = _AudioRef(self.archive, self.memory.numpy())
            expected = ref.forward(tokens[0].tolist())
        logits = model(tokens, self.memory)
        np.testing.assert_allclose(logits[0].numpy(), expected, atol=3e-6, rtol=1e-5)
        self.assertFalse(torch.allclose(logits, self.model(tokens, self.memory)))

    def test_restrict_tags_force_language_and_stop_on_eos(self):
        # The highest logit always belongs to the wrong region of the vocabulary.
        def scores(best, allowed):
            logits = torch.zeros(1, 1, 10)
            logits[..., best], logits[..., allowed] = 10, 5
            return logits

        with patch.object(self.model, "_logits", side_effect=[scores(4, 9), scores(9, 5), scores(8, 3)]):
            self.assertEqual(self.model.generate(self.memory, max_new_tokens=6), [9, 5, 3])
        with patch.object(self.model, "_logits", return_value=scores(9, 6)) as step:
            self.assertEqual(self.model.generate(self.memory, language="de", max_new_tokens=1), [8, 6])
            self.assertEqual(step.call_args.args[0].tolist(), [[0, 8]])

    def test_invalid_inputs_and_layout(self):
        model = self.model
        for tokens in (torch.tensor([0]), torch.zeros(1, 1), torch.ones(2, 1, dtype=torch.long),
                       torch.tensor([[]], dtype=torch.long), torch.zeros(1, 9, dtype=torch.long),
                       torch.tensor([[-1]]), torch.tensor([[10]])):
            with self.assertRaises(ValueError):
                model(tokens, self.memory)
        for mem in (self.memory[None], self.memory[:0], self.memory[:, :15], self.memory.double(),
                    torch.full_like(self.memory, float("nan"))):
            with self.assertRaisesRegex(ValueError, "memory"):
                model(torch.tensor([[0]]), mem)
        for budget in (0, 7, True, 1.5):
            with self.assertRaisesRegex(ValueError, "max_new_tokens"):
                model.generate(self.memory, max_new_tokens=budget)
        with self.assertRaisesRegex(ValueError, "language"):
            model.generate(self.memory, language="en", max_new_tokens=1)
        with patch.object(model, "_logits", return_value=torch.full((1, 1, 10), float("nan"))):
            with self.assertRaisesRegex(ValueError, "non-finite"):
                model.generate(self.memory, max_new_tokens=1)
        with self.assertRaisesRegex(ValueError, "language tags"):
            WhistleDecoder(model.config, 7, model.tokenizer)
        with self.assertRaisesRegex(ValueError, "KV"):
            WhistleDecoder(replace(model.config, kv_bits=4), 8, model.tokenizer)
