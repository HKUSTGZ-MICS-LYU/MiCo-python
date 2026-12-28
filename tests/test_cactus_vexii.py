"""Offline Cactus deployment checks. Cached weights and RV32 GCC are optional."""

import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np
from PIL import Image, ImageDraw

from deploy.cactus_vexii import _input, decode, inspect_elf, prepare
from mico_cactus.artifacts import verify


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'project'
CC = shutil.which('riscv64-unknown-elf-gcc')
BUILD = (PROJECT / 'MiCo-Lib/targets/host.mk').is_file() and shutil.which('gcc') and shutil.which('make')


def _args(family, out, **kwargs):
    flags = dict(tokens=None, text=None, audio=None, image=None, max_new=1, language=None, archive=None)
    return SimpleNamespace(family=family, out=out, **{**flags, **kwargs})


class TestInputs(unittest.TestCase):
    def test_prompt_and_wrong_modality(self):
        tok = SimpleNamespace(bos=2, pieces=[''] * 7 + ['<|im_end|>'], encode=lambda text: [5, 6])
        cfg, buf = _input(_args('needle3', None, text='hello'), tok)
        self.assertEqual(cfg['CX_PROMPT'], 2)
        self.assertEqual(cfg['CX_END_TURN'], 7)
        self.assertEqual(np.frombuffer(buf, '<i4').tolist(), [5, 6])
        for opt in [dict(tokens='0'), dict(tokens='8192'), dict(tokens='-1'), dict(tokens='2,,7'),
                    dict(text='a', tokens='2'), dict(tokens='2', language='en'), dict(audio='wrong')]:
            with self.subTest(opt=opt), self.assertRaises(ValueError):
                _input(_args('needle3', None, **opt), tok)

    def test_raw_signed_samples_and_language(self):
        tok = SimpleNamespace(pieces=[''] * 8192 + ['<|en|>', '<|pl|>'])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'in.wav'
            data = np.array([-32768, -1, 0, 32767], '<i2').tobytes()
            with wave.open(str(path), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                wav.writeframes(data)
            cfg, buf = _input(_args('whistle', None, audio=path, language='pl'), tok)
            self.assertEqual(buf, data)
            self.assertEqual(cfg, {'CX_TAG': 8193, 'CX_SAMPLES': 4})
            with self.assertRaisesRegex(ValueError, 'language'):
                _input(_args('whistle', None, audio=path, language='zh'), tok)


@unittest.skipUnless(BUILD, 'need MiCo-SW, MiCo-Lib, GNU make and GCC')
class TestBuild(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.case = self.root / 'case'

    def _prepare(self, family, **kwargs):
        try:
            path = verify(family)
        except FileNotFoundError:
            self.skipTest(f'no cached {family} archive')
        return prepare(_args(family, self.case, archive=path, **kwargs))

    def _build(self, target='host', probe=False, extra=()):
        build = self.root / ('objects-' + target)
        cmd = ['make', '-j2', '-C', str(PROJECT), 'MAIN=cactus', f'BUILD={build}',
               f'CACTUS_CASE={self.case}', f'TARGET={target}', f'CACTUS_PROBE={int(probe)}']
        if target == 'vexii':
            cmd.extend(['MARCH=rv32imafc_zifencei', 'LARGE_RAM=1', 'OPT=simd'])
        result = subprocess.run([*cmd, *extra, 'compile'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        return build / 'cactus.elf'

    def _run(self, elf, compare=False):
        p = subprocess.run([elf], capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        log = self.root / 'serial.log'
        log.write_text(p.stdout)
        return decode(self.case, log, compare=compare)

    def test_needle_relink_probe_and_mismatched_directory(self):
        mp = self._prepare('needle3', tokens='2,10,20,30,40', max_new=5)
        with self.assertRaises(FileExistsError):
            self._prepare('needle3', tokens='2')
        got = self._run(self._build(), compare=True)
        self.assertEqual(got['tokens'], [455, 8110, 624, 1770, 511])
        self.assertTrue(got['torch_match'])
        log = self.root / 'serial.log'
        log.write_text(log.read_text().replace('CX_TOKENS 455 ', 'CX_TOKENS 454 '))
        mismatch = decode(self.case, log, compare=True)
        self.assertFalse(mismatch['torch_match'])
        self.assertEqual(mismatch['first_difference'], 0)
        elf = self._build(probe=True)
        p = subprocess.check_output([elf], text=True)
        self.assertIn('CX_PROBE_PASS needle3', p)
        self.assertIn(f"QK={mp['probe_dot']} ", p)
        path = self.case / 'case.bin'
        payload = bytearray(path.read_bytes())
        payload[0] ^= 1
        path.write_bytes(payload)
        bad = subprocess.run([self._build(probe=True)], capture_output=True, text=True)
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn('CX_FAIL needle3', bad.stdout)

    def test_audio_and_silence(self):
        from mico_cactus.audio import run_whistle
        from MiCoCact import WhistleArchive
        pcm = self.root / 'input.wav'
        for silent in (False, True):
            self.case = self.root / f'case-{silent}'
            data = np.zeros(1920, dtype='<i2')
            if not silent:
                data[80:280] = 3210
            with wave.open(str(pcm), 'wb') as wav:
                wav.setparams((1, 2, 16000, 0, 'NONE', ''))
                wav.writeframes(data.tobytes())
            meta = self._prepare('whistle', audio=pcm, language='en', max_new=2)
            ref = run_whistle(WhistleArchive(meta['archive']), pcm, language='en', max_new=2)
            got = self._run(self._build())
            self.assertEqual(got['tokens'], ref['tokens'])
            self.assertEqual(got['text'], ref['text'])

    def test_mirage_description_and_proposals(self):
        from mico_cactus.vision import run_mirage
        from MiCoCact import MirageArchive
        image = self.root / 'blue.png'
        pixels = Image.new('RGB', (400, 400), 'white')
        ImageDraw.Draw(pixels).ellipse((40, 30, 360, 370), fill='blue')
        pixels.save(image)
        meta = self._prepare('mirage', image=image, max_new=160)
        ref = run_mirage(MirageArchive(meta['archive']), image, max_new=160)
        got = self._run(self._build())
        self.assertFalse(got['truncated'])
        self.assertIn('<det:0>', got['description'])
        self.assertEqual(got['description'], ref['description'])
        self.assertEqual(got['objects'][0]['bbox'], ref['objects'][0]['bbox'])
        self.assertAlmostEqual(got['objects'][0]['score'], ref['objects'][0]['score'], places=5)

    @unittest.skipUnless(CC and shutil.which('riscv64-unknown-elf-nm'), 'RV32 newlib compiler required')
    def test_rv32_payload_and_ram_limit(self):
        if 'rv32imafc/ilp32f' not in subprocess.check_output([CC, '--print-multi-lib'], text=True):
            self.skipTest('no rv32imafc/ilp32f multilib')
        self._prepare('needle3', tokens='2')
        elf = self._build(target='vexii')
        report = inspect_elf(self.case, elf)
        self.assertTrue(report['fits'])
        self.assertFalse(report['probe'])
        self.assertGreater(report['dotp8_sites'], 0)
        self.assertFalse(inspect_elf(self.case, elf, report['ram_bytes']-1)['fits'])
        meta = self.case / 'case.json'
        data = json.loads(meta.read_text())
        data['case_sha256'] = '0' * 64
        meta.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, 'digest mismatch'):
            inspect_elf(self.case, elf)
