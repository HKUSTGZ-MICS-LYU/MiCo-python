"""SentencePiece-style BPE from the RAW attachment of a Cactus archive."""

from collections.abc import Iterable, Iterator
from heapq import heappop, heappush
import math
import re
import struct


_HEADER = struct.Struct('<5IBB2x')  # count, pad, eos, bos, unk, dummy prefix, byte fallback
_RECORD = struct.Struct('<fBH')    # score, kind, UTF-8 length
_UNKNOWN, _CONTROL, _USER_DEFINED, _BYTE = 1, 2, 3, 4
_SPACE = '▁'


class RawTokenizer:
    """Read an exported BPE vocabulary, not a SentencePiece protobuf.

    ``pieces[id]`` is the original spelling, including chat and language tags.
    BOS/EOS and any task-specific framing are the caller's responsibility.
    """

    def __init__(self, blob: bytes):
        if not _HEADER.size <= len(blob) <= 16 * 1024 * 1024:
            raise ValueError('invalid RAW tokenizer length')
        count, self.pad, self.eos, self.bos, self.unk, dummy, fallback = _HEADER.unpack_from(blob)
        if max(self.pad, self.eos, self.bos, self.unk) >= count or dummy > 1 or fallback > 1:
            raise ValueError('invalid RAW tokenizer header')
        self._dummy = bool(dummy)
        self._fallback = bool(fallback)
        self._ids = {}
        self._scores = []
        self._byte_ids = {}
        self._decoded = []
        markers = []
        pos = _HEADER.size
        for i in range(count):
            if pos + _RECORD.size > len(blob):
                raise ValueError(f'truncated RAW tokenizer at piece {i}')
            score, kind, size = _RECORD.unpack_from(blob, pos)
            pos += _RECORD.size
            if not math.isfinite(score) or kind > _BYTE or not size or pos + size > len(blob):
                raise ValueError(f'invalid RAW tokenizer piece {i}')
            raw = blob[pos:pos + size]
            pos += size
            piece = raw.decode('utf-8')
            if piece in self._ids:
                raise ValueError(f'duplicate RAW tokenizer piece {i}')
            self._ids[piece] = i
            self._scores.append(score)
            if kind == _BYTE:
                if not re.fullmatch(r'<0x[0-9A-Fa-f]{2}>', piece):
                    raise ValueError(f'invalid RAW byte token {i}')
                byte = int(piece[3:5], 16)
                if byte in self._byte_ids:
                    raise ValueError(f'duplicate RAW byte token {i}')
                self._byte_ids[byte] = i
                raw = bytes([byte])
            elif kind in (_CONTROL, _UNKNOWN):
                raw = b''
            elif kind == _USER_DEFINED:
                markers.append(piece)
            self._decoded.append(raw)
        if pos != len(blob):
            raise ValueError('unexpected trailing RAW tokenizer bytes')
        self.pieces = tuple(self._ids)
        markers.sort(key=len, reverse=True)
        self._markers = re.compile('|'.join(map(re.escape, markers))) if markers else None

    def _bpe(self, text: str) -> Iterator[int]:
        # Symbols are slices of text linked by their start offsets. Only the
        # two neighbours of a merge can gain a new candidate, even on long input.
        n = len(text)
        prev = list(range(-1, n - 1))
        nxt = list(range(1, n + 1))
        heap = []

        def offer(i):
            if i < 0 or nxt[i] == n:
                return
            j = nxt[i]
            end = nxt[j]
            token = self._ids.get(text[i:end])
            if token is not None:
                # Prefer the highest score, then the leftmost pair on ties.
                heappush(heap, (-self._scores[token], i, j, end))

        for i in range(n - 1):
            offer(i)
        while heap:
            _, i, j, end = heappop(heap)
            if nxt[i] != j or nxt[j] != end:  # one of the symbols changed
                continue
            nxt[i] = end
            nxt[j] = -1
            if end < n:
                prev[end] = i
            offer(prev[i])
            offer(i)

        i = 0
        while i < n:
            piece = text[i:nxt[i]]
            token = self._ids.get(piece)
            if token is not None:
                yield token
            elif self._fallback:
                for byte in piece.encode('utf-8'):
                    if byte not in self._byte_ids:
                        raise ValueError(f'RAW tokenizer has no byte token for 0x{byte:02X}')
                    yield self._byte_ids[byte]
            else:
                yield self.unk
            i = nxt[i]

    def encode(self, text: str) -> list[int]:
        """Encode one untruncated string without adding BOS, EOS or padding."""
        if not text:
            return []
        text = text.replace(' ', _SPACE)
        if self._dummy:
            text = _SPACE + text
        ids = []
        start = 0
        if self._markers:
            for match in self._markers.finditer(text):
                ids.extend(self._bpe(text[start:match.start()]))
                ids.append(self._ids[match.group()])
                start = match.end()
        ids.extend(self._bpe(text[start:]))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Keep user-defined tags, skipping control and unknown pieces as in Cactus."""
        buf = bytearray()
        for token in ids:
            if not 0 <= token < len(self.pieces):
                raise ValueError(f'token ID outside RAW vocabulary: {token}')
            buf.extend(self._decoded[token])
        text = buf.decode('utf-8', errors='replace').replace(_SPACE, ' ')
        return text.removeprefix(' ') if self._dummy else text
