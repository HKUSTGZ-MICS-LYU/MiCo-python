"""Offline Cactus deployment checks. Cached weights and RV32 GCC are optional."""

import json
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
import wave

import numpy as np
from PIL import Image, ImageDraw

from deploy.cactus_vexii import _input, decode, inspect_elf, prepare
from deploy.vexii.rtl.soc_bench import measure
from deploy.vexii.rtl.vpu_bench import expected, record
from mico_cactus.artifacts import verify


ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / 'project'
CC = shutil.which('riscv64-unknown-elf-gcc')
BUILD = (PROJECT / 'MiCo-Lib/targets/host.mk').is_file() and shutil.which('gcc') and shutil.which('make')


def _args(family, out, **kwargs):
    flags = dict(tokens=None, text=None, audio=None, image=None, max_new=1, language=None, archive=None)
    return SimpleNamespace(family=family, out=out, **{**flags, **kwargs})


class TestInputs(unittest.TestCase):
    def test_vpu_overlap_checks(self):
        self.assertEqual(expected(128, 0), (26, 8822, 5416, 0))
        self.assertEqual(expected(128, 1), (26, 6132, 5415, 0))
        self.assertEqual(expected(512, 2), (26, 1304, 1196, 0))
        log = ('VPU_CASE rows=32 dim=48 stride=96 mat=0 cycles 9 11 9 10 10\n'
               'VPU_CASE rows=65 dim=64 stride=120 mat=0 cycles 1 1 2 1 1\n'
               'VPU_CASE rows=32 dim=128 stride=128 mat=1 cycles 5 4 6 5 5\n'
               'VPU_SCHEDULE_PASS\n'
               'VPU_TRACE mode=both early=1304 gets=10432 peak=2 slices=4784 independent=1744 chained=2887\n'
               'SOC_COMMITS mode=cfu cycles=1136398 retired=888281 CONFIG=26 LOAD=1304 VDOT=1196 DOTP8x8=0\n'
               'CACTUS_SOC_RTL_PASS\n')
        self.assertEqual(record(log, 'both', 512, 128, 2)['median_cycles']['2x32x128'], 5)
        for invalid in (log.replace('1196', '1195'), log.replace('peak=2', 'peak=1'),
                        log.replace('gets=10432', 'gets=0'), log.replace('9 11', '9'),
                        log.replace('VPU_SCHEDULE_PASS', 'VPU_BAD'), log + log):
            with self.subTest(log=invalid), self.assertRaises(ValueError):
                record(invalid, 'both', 512, 128, 2)

    def test_rtl_counts_not_just_pass_marker(self):
        text = ('QK_CHECK K=48 rows=32 batch=1 ref0=-84608 cycles 10 11 12 11 11\n'
                'QK_CHECK K=48 rows=32 batch=32 ref0=-84608 cycles 5 5 4 6 5\n'
                'QK_PASS unaligned=62560\n'
                'SOC_COMMITS mode=cfu cycles=9000 retired=8000 CONFIG=199 LOAD=2304 VDOT=1152 DOTP8x8=0\n'
                'CACTUS_SOC_RTL_PASS\n')
        self.assertEqual(measure('qk', 'cfu', text)['median_cycles'], {'batch1': 11, 'batch32': 5})
        for bad in (text.replace('VDOT=1152', 'VDOT=0'), text.replace('DOTP8x8=0', 'DOTP8x8=1'),
                    text.replace('mode=cfu', 'mode=simd'), text.replace('5 5 4 6 5', '5 5 6 5'),
                    text.replace('CACTUS_SOC_RTL_PASS', ''), text + text):
            with self.subTest(log=bad), self.assertRaises(ValueError):
                measure('qk', 'cfu', bad)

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

    def _build(self, target='host', probe=False, extra=(), soc=None):
        build = self.root / ('objects-' + target + (soc or '') + '-'.join(extra))
        cmd = ['make', '-j2', '-C', str(PROJECT), 'MAIN=cactus', f'BUILD={build}',
               f'CACTUS_CASE={self.case}', f'TARGET={target}', f'CACTUS_PROBE={int(probe)}']
        if target == 'vexii':
            cmd.extend(['MARCH=rv32imafc_zifencei', 'LARGE_RAM=1', 'OPT=simd'])
        elif target == 'vexii_soc':
            cmd.extend(['MARCH=rv32imafc_zifencei', 'SPRAM=1', 'RAM_SIZE=256K',
                        'SPARSE_RAM_SIZE=64M', 'VLEN=128', f'OPT={soc}'])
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

    @unittest.skipUnless(CC and shutil.which('riscv64-unknown-elf-nm'), 'RV32 newlib compiler required')
    def test_soc_banks_and_custom0_backends(self):
        if 'rv32imafc/ilp32f' not in subprocess.check_output([CC, '--print-multi-lib'], text=True):
            self.skipTest('no rv32imafc/ilp32f multilib')
        self._prepare('needle3', tokens='2,10,20,30,40', max_new=5)
        for mode, wrong in [('simd', 'cfu'), ('cfu', 'simd')]:
            elf = self._build('vexii_soc', soc=mode)
            report = inspect_elf(self.case, elf, soc=mode)
            self.assertTrue(report['fits'])
            self.assertFalse(report['probe'])
            self.assertEqual(report['stack_bytes'], 512 << 10)
            self.assertEqual(report['ram_bytes'], report['external_bytes'] + report['onchip_bytes'])
            self.assertEqual(report['dotp8_sites'] > 0, mode == 'simd')
            self.assertEqual(report.get('vdot_sites', 0) > 0, mode == 'cfu')
            # One byte short in data still fails with spare RAM in the other bank.
            short = inspect_elf(self.case, elf, report['external_bytes'] - 1, soc=mode)
            self.assertGreater(short['free_bytes'], 0)
            self.assertFalse(short['fits'])
            with self.assertRaisesRegex(ValueError, 'PT_LOAD'):
                inspect_elf(self.case, elf)
            with self.assertRaisesRegex(ValueError, 'override'):
                inspect_elf(self.case, elf, soc=wrong)

        blob = bytearray(elf.read_bytes())
        # A two-bank binary and the new linker's empty VRAM placeholder are
        # both valid. An extra bank (even BSS only) must still be rejected.
        phoff, = struct.unpack_from('<I', blob, 28)
        count, = struct.unpack_from('<H', blob, 44)
        extra = phoff + 32 * (count - 1)
        ph = struct.unpack_from('<8I', blob, extra)
        if ph[0] == 1 and ph[2:7] == (0, 0, 0, 0, 0):
            struct.pack_into('<H', blob, 44, count - 1)
            elf.write_bytes(blob)
            self.assertTrue(inspect_elf(self.case, elf, soc='cfu')['fits'])
            struct.pack_into('<H', blob, 44, count)
            struct.pack_into('<I', blob, extra + 20, 4)
            elf.write_bytes(blob)
            with self.assertRaisesRegex(ValueError, 'PT_LOAD'):
                inspect_elf(self.case, elf, soc='cfu')
            struct.pack_into('<I', blob, extra + 20, 0)

        # Corrupt the config *instruction* but leave LOAD/VDOT and data alone.
        # A naive scan for custom-0 or for byte patterns in weights would pass.
        pos = blob.index(struct.pack('<I', 0x0084200b))
        struct.pack_into('<I', blob, pos, 0x0044200b)
        elf.write_bytes(blob)
        with self.assertRaisesRegex(ValueError, 'VPU Q8 override'):
            inspect_elf(self.case, elf, soc='cfu')

    @unittest.skipUnless(CC and shutil.which('riscv64-unknown-elf-nm'), 'RV32 newlib compiler required')
    def test_vpu_scheduled_elf(self):
        if 'rv32imafc/ilp32f' not in subprocess.check_output([CC, '--print-multi-lib'], text=True):
            self.skipTest('no rv32imafc/ilp32f multilib')
        self._prepare('needle3', tokens='2,10,20,30,40', max_new=5)
        for s, bits in ((1, 128), (2, 512)):
            elf = self._build('vexii_soc', soc='cfu', extra=(
                'CACTUS_QK_BATCH=1', f'VPU_SCHEDULE={s}', f'VLEN={bits}'))
            report = inspect_elf(self.case, elf, soc='cfu')
            self.assertTrue(report['fits'] and report['qk_batch'])
            self.assertEqual((report['cfu_schedule'], report['cfu_vlen'], report['cfu_vregs']),
                             (s, bits, 2 if s == 1 else 4))
            # Corrupt the first scheduled v0 LOAD: keep opcode and address
            # intact, but target an undeclared register rather than v0.
            blob = bytearray(elf.read_bytes())
            pos = blob.index(struct.pack('<I', 0x0084200b)) + 4
            while pos < len(blob):
                word, = struct.unpack_from('<I', blob, pos)
                if word & 0xfff07fff == 0x400b:
                    break
                pos += 4 if word & 3 == 3 else 2
            self.assertLess(pos, len(blob))
            struct.pack_into('<I', blob, pos, word | 3 << 20)
            elf.write_bytes(blob)
            with self.assertRaisesRegex(ValueError, 'VPU Q8 override'):
                inspect_elf(self.case, elf, soc='cfu')

    def test_cq_planes_fixture(self):
        from deploy.vexii.rtl.cq_planes import generate
        try:
            verify('needle3')
        except FileNotFoundError:
            self.skipTest('no cached Needle archive')
        generate(self.case)
        header = (self.case / 'cq_fixture.h').read_text()
        self.assertIn('layer00.q_proj, row 0, group 0', header)
        self.assertIn('mhc_phi_pre, row 0, group 1', header)
        with self.assertRaises(FileExistsError):
            generate(self.case)
