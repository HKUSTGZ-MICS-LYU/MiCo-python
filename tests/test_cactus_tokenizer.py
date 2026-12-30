"""Offline Cactus RAW BPE tests; no model, SentencePiece or SDK required."""

import struct
import unittest

from mico_cactus.tokenizer import RawTokenizer


def _raw(*pieces, dummy=False, fallback=False):
    # Deliberately permute the special IDs relative to the released models.
    vocab = [('<unk>', 1, 0), ('<s>', 2, 0), ('</s>', 2, 0), ('<pad>', 2, 0), *pieces]
    blob = bytearray(struct.pack('<5IBBH', len(vocab), 3, 2, 1, 0, dummy, fallback, 0))
    for piece, kind, score in vocab:
        data = piece.encode('utf-8')
        blob.extend(struct.pack('<fBH', score, kind, len(data)) + data)
    return bytes(blob)


class TestRawTokenizer(unittest.TestCase):
    def test_header_ids_and_whitespace_without_implicit_tokens(self):
        tok = RawTokenizer(_raw(('▁', 0, 0), ('a', 0, 0)))
        self.assertEqual((tok.pad, tok.eos, tok.bos, tok.unk), (3, 2, 1, 0))
        self.assertEqual(tok.encode(''), [])
        self.assertEqual(tok.encode('  a '), [4, 4, 5, 4])
        self.assertEqual(tok.encode('a?'), [5, tok.unk])
        self.assertEqual(tok.decode([tok.bos, 4, 4, 5, 4, tok.eos, tok.unk, tok.pad]), '  a ')

    def test_dummy_prefix_applied_once_only_to_nonempty_input(self):
        tok = RawTokenizer(_raw(('▁', 0, 0), ('a', 0, 0), ('▁a', 0, -1),
                                ('<think>', 3, 0), dummy=True))
        self.assertEqual(tok.encode(''), [])
        self.assertEqual(tok.encode(' a<think>a '), [4, 6, 7, 5, 4])
        self.assertEqual(tok.decode([4, 6, 7, 5, 4]), ' a<think>a ')

    def test_best_score_invalidates_overlaps_and_updates_both_neighbours(self):
        tok = RawTokenizer(_raw(*[(ch, 0, 0) for ch in 'abcde'],
                                ('ab', 0, -2), ('bc', 0, -1), ('cd', 0, -2),
                                ('de', 0, -4), ('bcd', 0, -3), ('abcd', 0, -5)))
        self.assertEqual(tok.encode('abc'), [4, 10])
        self.assertEqual(tok.encode('abcde'), [14, 8])
        self.assertEqual(tok.encode('abcde' * 1000), [14, 8] * 1000)

    def test_leftmost_pair_wins_ties(self):
        tok = RawTokenizer(_raw(('a', 0, 0), ('aa', 0, -1)))
        self.assertEqual(tok.encode('aaa'), [5, 4])

    def test_longest_literal_marker_and_whistle_language_tag(self):
        tok = RawTokenizer(_raw(('▁', 0, 0), ('a', 0, 0), ('<|im_start|>', 3, 0),
                                ('<|im_start|>a', 3, 0), ('<|en|>', 3, 0)))
        text = 'a<|im_start|>a<|en|> a'
        self.assertEqual(tok.pieces[8], '<|en|>')
        self.assertEqual(tok.encode(text), [5, 7, 8, 4, 5])
        self.assertEqual(tok.decode(iter([5, 7, 8, 4, 5])), text)

    def test_utf8_fallback_uses_byte_values_not_id_offsets(self):
        tok = RawTokenizer(_raw(('é', 0, 0), ('▁', 0, 0),
                                *[(f'<0x{b:02X}>', 4, 0) for b in reversed(range(256))],
                                fallback=True))
        text = 'é 猫🐝\t\n'
        ids = [4, 5] + [6 + 255 - b for b in '猫🐝\t\n'.encode('utf-8')]
        self.assertEqual(tok.encode(text), ids)
        self.assertEqual(tok.decode(ids), text)
        self.assertEqual(tok.decode(ids[2:3]), '\ufffd')

    def test_missing_byte_and_out_of_range_ids_are_not_silently_dropped(self):
        tok = RawTokenizer(_raw(fallback=True))
        with self.assertRaisesRegex(ValueError, '0x61'):
            tok.encode('a')
        for token in (-1, len(tok.pieces)):
            with self.subTest(token=token), self.assertRaises(ValueError):
                tok.decode([token])

    def test_invalid_raw_blob(self):
        valid = _raw(('a', 0, 0))
        bad_pad = valid[:4] + struct.pack('<I', 5) + valid[8:]
        for blob in (b'', valid[:25], valid[:-1], valid + b'x', bad_pad, valid[:-1] + b'\xff',
                     _raw(('', 3, 0)), _raw(('a', 0, float('nan'))), _raw(('a', 5, 0)),
                     _raw(('<0xZZ>', 4, 0)), _raw(('<pad>', 0, 0)), _raw(dummy=2)):
            with self.subTest(blob=blob), self.assertRaises(ValueError):
                RawTokenizer(blob)
