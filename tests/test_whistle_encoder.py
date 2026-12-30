"""Offline Whistle feature/encoder tests plus an optional pinned SDK oracle."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np
import torch
import torch.nn.functional as F

from examples.needle_make_fixture import TINY
from MiCoCact import CactConfig, WhistleArchive, _whistle_layout
from models.Whistle import WhistleEncoder, WhistleFrontend, _level
from needle_ref import _silu, fake_quant_act


class TestWhistleFrontend(unittest.TestCase):
    def test_gain_sanitises_and_selects_complete_blocks_only(self):
        # Three blocks select index floor(.99 * 2) == 1. A short, louder tail
        # must be scaled but cannot affect the order statistic.
        x = torch.tensor([0.5, 0.1, -0.25]).repeat_interleave(320)
        x = torch.cat((x, torch.tensor([1., -1., float('nan'), float('inf'), -65536., 65536.])))
        expected = x.clone()
        expected[-4:] = 0.
        torch.testing.assert_close(_level(x), expected * 0.4)
        quiet = torch.full((640,), 1e-7)
        torch.testing.assert_close(_level(quiet), quiet)

    def test_zero_padding_symmetric_hann_power_floor_and_sample_std(self):
        rng = np.random.default_rng(381)
        pcm = rng.normal(0, .02, 13 * 160 + 17).astype(np.float32)
        mel = np.zeros((257, 5), np.float32)
        mel[[0, 2, 35, 88, 256], np.arange(5)] = [1, .01, .1, 1e-9, 1]
        mel[34, 2] = .5
        frontend = WhistleFrontend(torch.from_numpy(mel))
        actual = frontend(torch.from_numpy(pcm))

        # Independent frame-by-frame NumPy DFT reference, including the short
        # final tail and a band with energy comparable to the log floor.
        rms = np.sqrt(np.mean(pcm[:1920].astype(np.float64).reshape(-1, 320) ** 2, axis=1))
        scaled = pcm * np.float32(.1 / np.sort(rms)[4])
        padded = np.pad(scaled, 200)
        spectrum = np.array([np.fft.rfft(np.hanning(400) * padded[t:t+400], n=512)
                             for t in range(0, 13 * 160, 160)])
        # Near the floor a one-ULP change in the float32 log is visible after
        # standardisation. Round the log energies and the reduction outputs.
        log_mel = np.log((np.abs(spectrum) ** 2 @ mel).astype(np.float32) + 2.0 ** -24)
        mean = log_mel.mean(0, dtype=np.float64).astype(np.float32)
        std = log_mel.std(0, ddof=1, dtype=np.float64).astype(np.float32)
        expected = (log_mel - mean) / (std + 1e-5)
        np.testing.assert_allclose(actual.numpy(), expected, atol=3e-5, rtol=1e-5)

    def test_lengths_silence_and_invalid_audio(self):
        frontend = WhistleFrontend(torch.ones(257, 4))
        for samples in (0, 1, 159, 160, 319, 320, 479, 480, 1439, 1440, 16000):
            with self.subTest(samples=samples):
                x = frontend(torch.zeros(samples))
                self.assertEqual(x.shape, (max(2, samples // 160), 4))
                self.assertEqual(x.count_nonzero(), 0)
        for bad in (torch.zeros(1, 160), torch.ones(320, dtype=torch.int16), torch.zeros(480001)):
            with self.assertRaises(ValueError):
                frontend(bad)


def _tiny():
    # Deliberately different encoder and decoder depths/lanes; an odd number
    # of bands checks that both spatial axes round up, not down.
    cfg = CactConfig(**TINY)
    manifest = (3246, 1, 121, 3, 4, 5, 6, 3, 9, 16000, 512, 400, 160)
    rng = np.random.default_rng(42)
    tensors = {name: rng.normal(0, .25, shape).astype(np.float32)
               for name, _, shape in _whistle_layout(cfg, manifest)
               if name.startswith(('encoder', 'stem', 'mel'))}
    tensors['mel'] = np.abs(tensors['mel'])
    for key in ('hada_p1', 'hada_p2'):
        tensors[key] = rng.permutation(cfg.hada_n).astype(np.float32)
    return SimpleNamespace(config=cfg, manifest=manifest, f32=tensors.__getitem__)


class TestWhistleEncoder(unittest.TestCase):
    @torch.inference_mode()
    def test_stem_layout_against_channels_last_reference(self):
        archive = _tiny()
        encoder = WhistleEncoder.from_archive(archive).eval()
        features = np.random.default_rng(0).normal(size=(19, 9)).astype(np.float32)
        actual = encoder.stem(torch.from_numpy(features), quant=True)
        x = features[..., None]
        for i in range(3):
            w = archive.f32('stem.w' if not i else f'stem.dw_{i}')
            padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
            x = sum(padded[t:t+x.shape[0]:2, f:f+x.shape[1]:2] * w[3*t+f]
                    for t in range(3) for f in range(3))
            if i:
                x = x @ archive.f32(f'stem.pw_{i}').T
            x = _silu(x)
        flat = x.transpose(0, 2, 1).reshape(len(x), -1)
        expected = fake_quant_act(flat) @ archive.f32('stem.out').T
        np.testing.assert_allclose(actual[0].numpy(), expected, atol=1e-6, rtol=1e-5)

    @torch.inference_mode()
    def test_audio_geometry_default_quantisation_and_boundaries(self):
        archive = _tiny()
        encoder = WhistleEncoder.from_archive(archive).eval()
        self.assertEqual(len(encoder.layers), 3)
        self.assertEqual(encoder.config.mhc_lanes, 4)
        self.assertEqual(encoder.config.qkv_conv_taps, 0)
        np.testing.assert_array_equal(encoder.layers[1].dw.weight[:, 0].numpy(),
                                      archive.f32('encoder01.dw').T)
        np.testing.assert_array_equal(encoder.layers[2].mhc.phi_res.weight.numpy(),
                                      archive.f32('encoder.mhc_phi_res')[32:48])
        pcm = torch.randn(12960, generator=torch.Generator().manual_seed(5)) * .05
        for n, frames in ((159, 1), (1439, 1), (1440, 2), (12959, 10), (12960, 11)):
            y = encoder(pcm[:n])
            self.assertEqual(y.shape, (frames, 32))
            self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(y, encoder(pcm, quant=True, kv_quant=True))
        self.assertFalse(torch.allclose(y, encoder(pcm, quant=False)))
        self.assertFalse(torch.allclose(y, encoder(pcm, kv_quant=False)))
        archive.f32('hada_p2')[0] = .5
        with self.assertRaisesRegex(ValueError, 'permutation'):
            WhistleEncoder.from_archive(archive)


ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/cactus'
SDK = CACHE / 'venv/bin/python'
WEIGHTS = CACHE / 'whistle.cact'


@unittest.skipUnless(all(p.is_file() for p in (SDK, WEIGHTS, CACHE / 'libcactus.so')),
                     'requires the local pinned Whistle SDK, engine and archive')
class TestWhistleSDK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.encoder = WhistleEncoder.from_archive(WhistleArchive(WEIGHTS)).eval()

    @torch.inference_mode()
    def _compare(self, path):
        # Only the independent oracle process may load the SDK.
        result = subprocess.check_output(
            [str(SDK), '-m', 'mico_cactus', 'run', 'whistle', 'embed',
             '--json', json.dumps({'audio': str(path)})], cwd=ROOT,
            env=dict(os.environ, HF_HUB_OFFLINE='1', CACTUS_TELEMETRY='0'), text=True)
        expected = torch.tensor(json.loads(result)['result']).reshape(-1, 512)
        with wave.open(str(path), 'rb') as src:
            raw = np.frombuffer(src.readframes(src.getnframes()), dtype='<i2')
        actual = self.encoder(torch.tensor(raw, dtype=torch.float32) / 32768.)
        self.assertEqual(actual.shape, expected.shape)
        self.assertGreater(F.cosine_similarity(actual.flatten(), expected.flatten(), dim=0), .999)
        self.assertGreater(F.cosine_similarity(actual, expected, dim=-1).min(), .995)
        self.assertLess((actual - expected).abs().mean(), .03)

    def test_silence_and_frame_boundary(self):
        noise = np.random.default_rng(721).normal(0, .05, 1440)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'mono.wav'
            for samples in (np.zeros(16000), noise[:1439], noise):
                with self.subTest(samples=len(samples)):
                    with wave.open(str(path), 'wb') as wav:
                        wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                        wav.writeframes(np.rint(samples * 32768).astype('<i2').tobytes())
                    self._compare(path)

    def test_synthetic_speech(self):
        if not shutil.which('ffmpeg') or 'flite' not in subprocess.check_output(
                ['ffmpeg', '-hide_banner', '-filters'], text=True):
            self.skipTest('requires FFmpeg with flite')
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'speech.wav'
            subprocess.run(['ffmpeg', '-nostdin', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'flite=text=Turn on the kitchen lights.:voice=slt',
                            '-ar', '16000', '-ac', '1', str(path)], check=True)
            self._compare(path)
