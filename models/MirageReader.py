"""Mirage's local, convolutional CTC reader, independent of the Cactus SDK.

Geometry and decoding: https://cactuscompute.com/blog/ocr-decoding
"""

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from MiCoCact import MirageArchive
from .MirageGrounding import resize
from .Needle import ZCRMSNorm


_HEIGHT, _WINDOW, _STEP, _STRIDE = 48, 320, 224, 4
_TRIM = (_WINDOW - _STEP) // (2 * _STRIDE)


def _strip(rgb, bbox):
    """Crop in source pixels, then resize *once* onto the common frame grid."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3
            or rgb.shape[2] != 3 or not min(rgb.shape[:2])):
        raise ValueError('expected a nonempty uint8 RGB image in HWC order')
    h, w = rgb.shape[:2]
    box = np.asarray(bbox, dtype=np.float64)
    if box.shape != (4,) or not ((0 <= box) & (box <= 1000)).all():
        raise ValueError('expected [x1, y1, x2, y2] in 0..1000 source coordinates')
    if (box[2:] <= box[:2]).any():
        return rgb[:0, :0]
    # Cover every intersecting source pixel. Rounding both corners to nearest
    # changes the aspect ratio enough to drop letters from small crops.
    x1, y1 = np.floor(box[:2] * (w, h) / 1000).astype(int)
    x2, y2 = np.ceil(box[2:] * (w, h) / 1000).astype(int)
    used = max(1, round(_HEIGHT * (x2 - x1) / (y2 - y1)))
    # Bound our resize workspace for extremely thin boxes (e.g. one pixel
    # high on a large image). This is a local resource limit, not CTC geometry.
    if used > 65536:
        raise ValueError('Mirage reader strip exceeds 65536 pixels in width')
    return resize(rgb[y1:y2, x1:x2], _HEIGHT, used)


class _ReaderBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = ZCRMSNorm(dim)
        self.mix = nn.Conv1d(dim, dim, 5, padding=2, groups=dim, bias=False)
        self.up = nn.Linear(dim, 2 * dim, bias=False)
        self.down = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        h = self.mix(self.norm(x).transpose(-1, -2)).transpose(-1, -2)
        value, gate = self.up(h).chunk(2, dim=-1)
        return x + self.down(value * F.silu(gate))


class MirageReader(nn.Module):
    """Read a detected line from the original image, not the detector canvas."""

    def __init__(self):
        super().__init__()
        channels = (32, 64, 128, 384)
        self.w0 = nn.Conv2d(3, channels[0], 3, stride=2, padding=1, bias=False)
        self.dw = nn.ModuleList(nn.Conv2d(c, c, 3, stride=(2, s), padding=1, groups=c,
                                         bias=False) for c, s in zip(channels, (2, 1, 1)))
        self.pw = nn.ModuleList(nn.Linear(src, dst, bias=False)
                                for src, dst in zip(channels, channels[1:]))
        self.stage_norm = nn.ModuleList(ZCRMSNorm(c) for c in channels)
        self.blocks = nn.ModuleList(_ReaderBlock(channels[-1]) for _ in range(4))
        self.final_norm = ZCRMSNorm(channels[-1])
        self.out = nn.Linear(channels[-1], 307)
        self.register_buffer('alphabet', torch.zeros(306, dtype=torch.long))

    @classmethod
    def from_archive(cls, archive: MirageArchive) -> 'MirageReader':
        model = cls()

        def read(key):
            return torch.tensor(archive.f32('reader/' + key), dtype=torch.float32)

        alphabet = read('alphabet')
        invalid = (alphabet <= 0) | (alphabet > 0x10ffff) | (alphabet != alphabet.round())
        surrogate = (alphabet >= 0xd800) & (alphabet <= 0xdfff)
        if (invalid | surrogate).any() or alphabet.unique().numel() != model.alphabet.numel():
            raise ValueError('invalid Mirage reader alphabet')
        # Only floating-point convolution taps need unpacking (HWIO / KC).
        # CQ projections have already been dequantised in [out, in] order.
        state = {'w0.weight': read('w0').reshape(3, 3, 3, 32).permute(3, 2, 0, 1),
                 'final_norm.scale': read('final_norm/scale'),
                 'out.weight': read('out/kernel'), 'out.bias': read('out/bias'),
                 'alphabet': alphabet.long()}
        for i in range(len(model.stage_norm)):
            state[f'stage_norm.{i}.scale'] = read(f'stage_norm_{i}/scale')
        for i, dw in enumerate(model.dw):
            state[f'dw.{i}.weight'] = read(f'dw_{i}').T.reshape_as(dw.weight)
            state[f'pw.{i}.weight'] = read(f'pw_{i}/kernel')
        for i in range(len(model.blocks)):
            dst = f'blocks.{i}.'
            state[dst + 'norm.scale'] = read(f'norm_{i}/scale')
            state[dst + 'mix.weight'] = read(f'mix_{i}').T[:, None, :]
            state[dst + 'up.weight'] = read(f'up_{i}/kernel')
            state[dst + 'down.weight'] = read(f'down_{i}/kernel')
        model.load_state_dict(state, strict=True)
        return model

    def forward(self, pixels: torch.Tensor) -> torch.Tensor:
        """One 48px high uint8 RGB window (HWC) -> [frames, 307] raw CTC logits."""
        if (pixels.ndim != 3 or pixels.shape[0] != _HEIGHT or not pixels.shape[1]
                or pixels.shape[2] != 3 or pixels.dtype != torch.uint8):
            raise ValueError('expected a 48px high uint8 RGB window in HWC order')
        x = pixels.to(self.w0.weight.dtype) / 127.5 - 1.0
        x = self.w0(x.movedim(-1, 0)).movedim(0, -1)
        x = F.silu(self.stage_norm[0](x))
        for i, (dw, pw) in enumerate(zip(self.dw, self.pw)):
            x = dw(x.movedim(-1, 0)).movedim(0, -1)
            x = F.silu(self.stage_norm[i + 1](pw(x)))
        x = x.mean(0)
        for block in self.blocks:
            x = block(x)
        return self.out(self.final_norm(x))

    def _frames(self, rgb, bbox):
        strip = _strip(rgb, bbox)
        used = strip.shape[1]
        for start in range(0, used, _STEP):
            chunk = strip[:, start:start + _WINDOW]
            width = chunk.shape[1]
            pixels = np.full((_HEIGHT, _WINDOW, 3), 127, dtype=np.uint8)
            pixels[:, :width] = chunk
            logits = self(torch.from_numpy(pixels).to(self.w0.weight.device))
            # Internal edges supply context only. At the real right edge, keep
            # the final partial frame but never any fully grey padding frames.
            last = start + _WINDOW >= used
            lo = _TRIM if start else 0
            hi = (width + _STRIDE - 1) // _STRIDE if last else len(logits) - _TRIM
            yield logits[lo:hi]
            if last:
                break

    @torch.no_grad()
    def frame_logits(self, rgb: np.ndarray, bbox) -> torch.Tensor:
        """Joined [ceil(strip_width / 4), 307] scores. Column zero is blank."""
        chunks = list(self._frames(rgb, bbox))
        return torch.cat(chunks) if chunks else self.out.weight.new_empty((0, self.out.out_features))

    @torch.no_grad()
    def read(self, rgb: np.ndarray, bbox) -> str:
        """Greedy CTC collapse, keeping repetitions separated by a blank even at a seam."""
        paths = [chunk.argmax(-1) for chunk in self._frames(rgb, bbox)]
        if not paths:
            return ''
        labels = torch.cat(paths).unique_consecutive()
        return ''.join(map(chr, self.alphabet[labels[labels != 0] - 1].tolist()))
