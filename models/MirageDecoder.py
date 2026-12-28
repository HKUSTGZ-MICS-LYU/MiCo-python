"""Native Mirage decoder for one image's compact, already positioned memory."""

from collections.abc import Iterable

import torch

from MiCoCact import MirageArchive
from mico_cactus.tokenizer import RawTokenizer
from models.Needle import NeedleConfig
from models.WhistleDecoder import _CrossDecoder


class MirageDecoder(_CrossDecoder):
    """Decode valid grid cells and slots, applying A8 once before cross K/V.

    The tied embedding includes detection and region references *after* the
    RAW vocabulary. Forward always scores all of them, even when generation
    is limited to the proposals in a particular image.
    """

    _family = "Mirage"

    def __init__(self, config: NeedleConfig, text: int, tokenizer: RawTokenizer, *,
                 detections: int, regions: int):
        if any(type(n) is not int or n <= 0 for n in (detections, regions)):
            raise ValueError("expected positive Mirage detection and region capacities")
        super().__init__(config, text, tokenizer, references=detections + regions)
        self.detection_base = len(tokenizer.pieces)
        self.region_base = self.detection_base + detections

    @classmethod
    def from_archive(cls, archive: MirageArchive) -> "MirageDecoder":
        """Load just the decoder. The grounding module owns the 2D PE gate."""
        m = archive.manifest
        if len(m) != 36 or m[0] != 4721:
            raise ValueError("expected a Mirage archive")
        languages, detections, regions = map(int, m[19:22])
        if m[1] + languages + detections + regions != archive.config.vocab_size:
            raise ValueError("inconsistent Mirage vocabulary in manifest")
        return cls._from_archive(archive, int(m[1]), detections=detections, regions=regions)

    def generate(self, memory: torch.Tensor, *, language: str = "en", max_new_tokens: int = 64,
                 num_detections: int | None = None, num_regions: int | None = None) -> list[int]:
        """Return [language tag, *generated, EOS if reached], without BOS.

        As in upstream fine-tuning, the prompt is just BOS and the language
        tag. ``<think>`` and the description are generated within the budget.
        Optionally supply the number of selected slots of each kind (including
        zero); omitted counts leave the corresponding range unrestricted.
        """
        if language is None:
            raise ValueError("Mirage requires a language tag")

        def allowed(name, count, start, stop):
            if count is None:
                return slice(start, stop)
            if type(count) is not int or not 0 <= count <= stop - start:
                raise ValueError(f"{name} must be an integer in [0, {stop - start}]")
            return slice(start, start + count)

        refs = (allowed("num_detections", num_detections, self.detection_base, self.region_base),
                allowed("num_regions", num_regions, self.region_base, self.config.vocab_size))
        return self._generate(memory, language, max_new_tokens, reference_ranges=refs)

    def decode(self, ids: Iterable[int]) -> str:
        """Decode up to EOS without framing tags; render zero-based visual references."""
        parts, text = [], []
        for token in ids:
            if type(token) is not int or not 0 <= token < self.config.vocab_size:
                raise ValueError(f"token ID outside Mirage vocabulary: {token}")
            if token == self.eos:
                break
            if token < self.text:
                text.append(token)
            elif token >= self.detection_base:
                # Decode contiguous runs, not individual pieces: a UTF-8
                # character can span several byte fallback tokens.
                parts.append(self.tokenizer.decode(text))
                text.clear()
                if token < self.region_base:
                    parts.append(f"<det:{token - self.detection_base}>")
                else:
                    parts.append(f"<reg:{token - self.region_base}>")
        parts.append(self.tokenizer.decode(text))
        return "".join(parts)
