"""Offline cross-module tests. No SDK, network, model files or compiler required."""

import hashlib
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from examples.needle_make_fixture import TINY, _build_tensors
from MiCoCact import CactArchive, CactConfig, CactIndex, fp32_tensor, write_cact
from mico_cactus import artifacts
from mico_cactus.__main__ import _execute, _parser
from mico_cactus.evaluate import smart_home
from mico_cactus.needle_host import interact


class TestNeedleTerminal(unittest.TestCase):
    def test_lines_and_exit(self):
        for stop in ('', '/quit\nignored\n', '/exit\nignored\n'):
            with self.subTest(stop=stop), patch('sys.stdin', io.StringIO('\nhello\n灯\n' + stop)), \
                    patch('sys.stdout', new_callable=io.StringIO) as output:
                interact(lambda text: text + '!')
                self.assertEqual(output.getvalue(), 'hello!\n灯!\n')


class TestArtifacts(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.body = b'public fixture'
        pin = artifacts.Artifact('fixture', 'a' * 40, 'fixture.cact', len(self.body),
                                 hashlib.sha256(self.body).hexdigest())
        self.pins = patch.dict(artifacts.PINS, fixture=pin)
        self.pins.start()
        self.addCleanup(self.pins.stop)

    @patch.dict(os.environ, HF_HUB_OFFLINE='0')
    @patch('urllib.request.urlopen')
    def test_fetch_and_reuse_only_verified_file(self, urlopen):
        urlopen.return_value = io.BytesIO(self.body)
        path = artifacts.fetch('fixture', self.root)
        self.assertEqual(path.read_bytes(), self.body)
        self.assertEqual(artifacts.fetch('fixture', self.root), path)
        self.assertEqual(artifacts.verify('fixture', self.root), path)
        path.write_bytes(b'x' * len(self.body))
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            artifacts.fetch('fixture', self.root)
        self.assertEqual(path.read_bytes(), b'x' * len(self.body))
        urlopen.assert_called_once()
        self.assertIn('a' * 40, urlopen.call_args.args[0])

    @patch.dict(os.environ, HF_HUB_OFFLINE='0')
    @patch('urllib.request.urlopen')
    def test_partial_or_wrong_download_never_published(self, urlopen):
        for body in (b'', b'x' * len(self.body), self.body + b'x'):
            urlopen.return_value = io.BytesIO(body)
            with self.assertRaises(ValueError):
                artifacts.fetch('fixture', self.root)
            self.assertEqual(list(self.root.iterdir()), [])
        urlopen.return_value = io.BytesIO(b'not a wheel')
        with self.assertRaisesRegex(ValueError, 'wheel'):
            artifacts.fetch('engine', self.root)
        self.assertEqual(list(self.root.iterdir()), [])

    @patch.dict(os.environ, HF_HUB_OFFLINE='1')
    @patch('urllib.request.urlopen')
    def test_no_download_when_offline(self, urlopen):
        with self.assertRaisesRegex(RuntimeError, 'OFFLINE'):
            artifacts.fetch('fixture', self.root)
        with self.assertRaises(FileNotFoundError):
            artifacts.verify('fixture', self.root)
        urlopen.assert_not_called()

    @patch.dict(os.environ, HF_HUB_OFFLINE='0')
    @patch('urllib.request.urlopen')
    def test_optional_master_pins_do_not_change_fetch_all(self, urlopen):
        self.assertEqual(set(artifacts.BASE_ARTIFACTS), {'needle3', 'whistle', 'mirage', 'engine'})
        pin = artifacts.Artifact('fixture', 'a' * 40, 'checkpoints/master.safetensors', len(self.body),
                                 hashlib.sha256(self.body).hexdigest())
        urlopen.return_value = io.BytesIO(self.body)
        with patch.dict(artifacts.PINS, optional=pin):
            path = artifacts.fetch('optional', self.root)
            self.assertEqual(path, self.root / pin.filename)
            self.assertEqual(path.read_bytes(), self.body)


class TestCactIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        cls.config = CactConfig(**TINY)
        cls.tensors = _build_tensors(cls.config)
        cls.tokenizer = (struct.pack('<IIIIIBBH', 4, 0, 1, 2, 3, 0, 1, 0)
                         + b''.join(struct.pack('<fBH', 0.0, 2, 1) + bytes([i]) for i in range(4)))
        cls.source = cls.root / 'misleading-whistle-name.cact'
        write_cact(cls.source, cls.config, cls.tensors, cls.tokenizer)

    def test_inspect_does_not_use_filename_or_fixed_positions(self):
        index = CactIndex(self.source, validate_tokenizer=True)
        self.assertEqual(index.family, 'needle3')
        self.assertEqual(index.head_codes, (2,))
        self.assertEqual(index.tail, len(self.tensors) - 7)
        result = _execute(_parser().parse_args(['inspect', str(self.source)]))
        self.assertEqual(json.loads(json.dumps(result)), index.summary())
        self.assertEqual(result['bytes'], self.source.stat().st_size)

    def test_bad_geometry_width_dtype_size_offset_and_truncation(self):
        raw = self.source.read_bytes()
        offset = CactIndex(raw).header['directory_offset']
        for start, fmt, value in [(4, 'I', 2**32 - 1), (8, 'I', 4096), (104, 'I', 5),
                                  (124, 'I', 17), (offset, 'B', 9), (offset + 1, 'B', 5),
                                  (offset + 20, 'Q', 0), (offset + 28, 'Q', 42),
                                  (offset + 36, 'I', 0), (offset + 40, 'I', 5),
                                  (offset + 44 + 28, 'Q', 3)]:
            buf = bytearray(raw)
            struct.pack_into('<' + fmt, buf, start, value)
            with self.subTest(start=start), self.assertRaises(ValueError):
                CactIndex(buf)
        for n in (8, 200, 350, len(raw) - 1):
            with self.assertRaises(ValueError):
                CactIndex(raw[:n])

    def test_extensions_cannot_be_loaded_as_needle(self):
        for values in ([3246, 1] + [1] * 11, [4721, 8192, 512] + [1] * 33, [9999] * 13):
            path = self.root / 'not-needle.cact'
            write_cact(path, self.config, self.tensors[:-7] + [fp32_tensor('extension', values)],
                       self.tokenizer)
            with self.assertRaises(ValueError):
                CactArchive(path)
            if values[0] == 9999:
                self.assertEqual(CactIndex(path).family, 'unknown')

    def test_strict_tokenizer_before_official_execution(self):
        path = self.root / 'bad-tokenizer.cact'
        for invalid in (b'placeholder', self.tokenizer[:-1], self.tokenizer + b'x'):
            write_cact(path, self.config, self.tensors, invalid)
            with self.assertRaisesRegex(ValueError, 'tokenizer'):
                CactIndex(path, validate_tokenizer=True)

    def test_slice_wont_overwrite_source(self):
        original = self.source.read_bytes()
        with self.assertRaises(FileExistsError):
            _execute(_parser().parse_args(['slice', '--archive', str(self.source), '--depth', '2',
                                           '--out', str(self.source)]))
        self.assertEqual(original, self.source.read_bytes())

    def test_read_custom_codebook_instead_of_recomputing_it(self):
        buf = bytearray(self.source.read_bytes())
        buf[196:308] = bytes(112)
        path = self.root / 'custom.cact'
        path.write_bytes(buf)
        self.assertTrue(np.all(CactArchive(path).f32('embedding') == 0))


class TestTaskScoring(unittest.TestCase):
    def test_truncation_is_not_a_correct_refusal_and_holdout_is_disjoint(self):
        cases = [dict(query=str(i), calls=[], critical=True) for i in range(4)]
        suite = SimpleNamespace(TEST_CASES=cases, SYSTEM='', TOOLS=[])
        requests = []

        def invoke(*args, payload, **kwargs):
            requests.append(payload['text'])
            failed = payload['text'] == '0'
            return {'result': {'success': not failed, 'function_calls': [],
                               'error_code': 'truncated' if failed else None}, 'elapsed_ms': 1}

        with patch.dict(sys.modules, {'cactus.environments': SimpleNamespace(smart_home=suite)}), \
                patch('mico_cactus.evaluate.run_official', side_effect=invoke):
            result = smart_home('weights', 'lib', 'calibration')
            self.assertEqual(requests, ['0', '1', '2'])
            self.assertEqual(result['matched'], 2)
            self.assertEqual(result['critical_failed_ids'], [0])
            self.assertEqual(result['truncated_ids'], [0])
            requests.clear()
            self.assertEqual(smart_home('weights', 'lib', 'holdout')['matched'], 1)
            self.assertEqual(requests, ['3'])
