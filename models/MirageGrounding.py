"""Mirage RGB preprocessing, dense proposals and compact decoder memory.

The released archive has a 512px canvas, 32px encoder patches and an 8px
prediction stride. Boxes stay in canvas coordinates until they are reported.
"""

import math

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
import torch.nn.functional as F

from MiCoCact import MirageArchive
from .Mirage import stage_mask
from .Needle import ZCRMSNorm


_CANVAS, _PATCH = 512, 32
_GRID = _CANVAS // _PATCH
_COUNTS = (64, 32)  # object tokens, then region tokens at the end of the vocabulary
_SCALE = 1000.0


def _area_axis(image, axis, length):
    """Integrate each destination pixel's footprint, in source order."""
    src = image.swapaxes(axis, 0)
    step = 1.0 / (length / len(src))
    left = np.arange(length) * step
    cell = np.minimum(step, len(src) - left)
    first = np.floor(left).astype(np.intp)
    out = np.zeros((length, *src.shape[1:]), np.float32)
    for offset in range(math.ceil(step) + 1):
        i = first + offset
        overlap = np.minimum(left + step, i + 1) - np.maximum(left, i)
        weight = np.where(overlap > 1e-3, overlap / cell, 0).astype(np.float32)
        out += src[i.clip(max=len(src) - 1)] * weight[:, None, None]
    return out.swapaxes(axis, 0)


def _linear_axis(source, target, area, horizontal):
    """Indices and 11-bit weights for OpenCV-compatible byte interpolation."""
    inverse = target / source
    step = 1.0 / inverse
    dest = np.arange(target)
    if area:  # One axis shrinks while patch snapping expands the other.
        i = np.floor(dest * step).astype(np.intp)
        frac = np.maximum(0, dest + 1 - (i + 1) * inverse).astype(np.float32) % 1
    else:
        pos = ((dest + .5) * step - .5).astype(np.float32)
        i = np.floor(pos).astype(np.intp)
        frac = pos - np.floor(pos)
    if horizontal:
        frac[(i < 0) | (i >= source - 1)] = 0
    weights = np.rint(np.stack((1 - frac, frac)) * 2048).astype(np.int32)
    return i.clip(0, source - 1), (i + 1).clip(0, source - 1), weights


def resize(rgb, h, w, area=None):
    """Resize RGB bytes using Mirage's area or fixed-point linear sampling."""
    sh, sw = rgb.shape[:2]
    if (sh, sw) == (h, w):
        return rgb
    if area is None:
        area = sh > h or sw > w
    if (area or (sh == 2 * h and sw == 2 * w)) and sh >= h and sw >= w:
        if sh % h == sw % w == 0:
            sy, sx = sh // h, sw // w
            sums = rgb.reshape(h, sy, w, sx, 3).sum((1, 3))
            if sx == sy == 2:  # half-up rather than round-to-even
                return ((sums + 2) >> 2).astype(np.uint8)
            scaled = sums.astype(np.float32) * np.float32(1 / (sx * sy))
        else:
            scaled = _area_axis(_area_axis(rgb, 1, w), 0, h)
        return np.rint(scaled).clip(0, 255).astype(np.uint8)

    x0, x1, wx = _linear_axis(sw, w, area, horizontal=True)
    y0, y1, wy = _linear_axis(sh, h, area, horizontal=False)
    # Keep the two truncations separate; a float bilinear resize drifts by 1.
    rows = (rgb[:, x0] * wx[0, :, None] + rgb[:, x1] * wx[1, :, None]) >> 4
    a = (rows[y0] * wy[0, :, None, None]) >> 16
    b = (rows[y1] * wy[1, :, None, None]) >> 16
    return ((a + b + 2) >> 2).astype(np.uint8)


def read_rgb(path) -> np.ndarray:
    """Apply EXIF orientation before measuring or cropping an image."""
    with Image.open(path) as image:
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))


def letterbox(rgb) -> tuple[torch.Tensor, tuple[int, int]]:
    """Snap to patches and pad on the bottom/right with grey."""
    scale = _CANVAS / max(rgb.shape[:2])

    def snap(size):
        value = size * scale
        up = min(_CANVAS, math.ceil(value / _PATCH) * _PATCH)
        return up if up / value <= 1.08 else max(1, math.floor(value / _PATCH)) * _PATCH

    h, w = map(snap, rgb.shape[:2])
    pixels = np.full((_CANVAS, _CANVAS, 3), 128, np.uint8)
    pixels[:h, :w] = resize(rgb, h, w)
    return torch.from_numpy(pixels), (h, w)


def load_image(path) -> tuple[torch.Tensor, tuple[int, int]]:
    return letterbox(read_rgb(path))


class DenseBlock(nn.Module):
    """Masked residual in the HWC detection and segmentation branches."""

    def __init__(self):
        super().__init__()
        self.norm = ZCRMSNorm(128)
        self.dw = nn.Conv2d(128, 128, 3, padding=1, groups=128, bias=False)
        self.pw = nn.Linear(128, 128, bias=False)

    @staticmethod
    def archive_state(archive, norm, dw, pw):
        return {
            'norm.scale': torch.tensor(archive.f32(f'dense/{norm}/scale')),
            'dw.weight': torch.tensor(archive.f32(f'dense/{dw}')).T.reshape(128, 1, 3, 3),
            'pw.weight': torch.tensor(archive.f32(f'dense/{pw}/kernel')).T,
        }

    def load_archive(self, archive, norm, dw, pw):
        self.load_state_dict(self.archive_state(archive, norm, dw, pw))
        return self

    def forward(self, x, mask=None):
        h = F.silu(self.norm(x)).movedim(-1, -3)
        x = x + self.pw(self.dw(h).movedim(-3, -1))
        return x if mask is None else x * mask


def _proposals(heat, size, offset, extent):
    """Rank local maxima per class, then number accepted boxes in reading order."""
    g = heat.shape[0]
    p = heat.movedim(-1, 0).sigmoid()
    peaks = p == F.max_pool2d(p, 3, stride=1, padding=1)
    scores = p.masked_fill(~peaks, 0).flatten(1)
    bounds = p.new_tensor(extent[::-1] * 2) * (_SCALE / _CANVAS)
    found = []
    for group, limit in enumerate(_COUNTS):
        # topk does not guarantee that ties favour the first row-major cell.
        rank = scores[group].argsort(descending=True, stable=True)[:limit]
        idx = rank[scores[group, rank] >= .3]
        centre = torch.stack((idx % g, idx // g), -1) + offset.reshape(-1, 2, 2)[idx, group]
        half = size.reshape(-1, 2, 2)[idx, group].abs() * .5
        boxes = torch.cat((centre - half, centre + half), -1) * (_SCALE / g)
        boxes = boxes.clamp_min(0).minimum(bounds)
        x, y = ((boxes[:, :2] + boxes[:, 2:]) * .5).unbind(-1)
        order = ((y / (_SCALE / 16)).floor() * 10000 + x).argsort(stable=True)
        found.append((boxes[order], scores[group, idx[order]]))
    return found


def _report(boxes, scores, extent):
    h, w = extent
    scale = boxes.new_tensor([_CANVAS / w, _CANVAS / h] * 2, dtype=torch.float64)
    source = (boxes * scale).clamp_max(_SCALE)
    return [{'bbox': box, 'score': score} for box, score in zip(source.tolist(), scores.tolist())]


def _centre(boxes, grid):
    xy = ((boxes[:, :2] + boxes[:, 2:]) * (grid / 2)).long().clamp(0, grid - 1)
    return xy[:, 1] * grid + xy[:, 0]


def _box_pool(enc, valid, boxes):
    centres = (torch.arange(_GRID, device=enc.device) + .5) / _GRID
    x1, y1, x2, y2 = boxes.unsqueeze(-1).unbind(1)
    rows = (y1 <= centres) & (centres <= y2)
    cols = (x1 <= centres) & (centres <= x2)
    inside = (rows[:, :, None] & cols[:, None, :]).flatten(1) & valid
    # Always include the centre cell, even for sub-patch and zero-area boxes.
    inside.scatter_(1, _centre(boxes, _GRID)[:, None], True)
    weights = inside.to(enc.dtype)
    return (weights / weights.sum(-1, keepdim=True)) @ enc


def _position_encoding():
    freq = torch.exp(torch.arange(128) * (-math.log(10000) / 127))
    angles = torch.arange(_GRID)[:, None] * freq
    axis = torch.cat((angles.sin(), angles.cos()), -1)
    return torch.cat((axis.repeat_interleave(_GRID, 0), axis.repeat(_GRID, 1)), -1)


class MirageGrounding(nn.Module):
    """Map one image's encoder features to unquantised memory and source boxes."""

    def __init__(self):
        super().__init__()
        self.coarse = nn.Linear(512, 128, bias=False)
        self.mid = nn.Linear(256, 128, bias=False)
        self.fine = nn.Linear(128, 128, bias=False)
        self.neck = DenseBlock()
        self.blocks = nn.ModuleList(DenseBlock() for _ in range(3))
        self.final_norm = ZCRMSNorm(128)
        self.out = nn.Linear(128, 10)
        self.slot_proj = nn.Linear(128 + 64, 512, bias=False)
        self.slot_pool = nn.Linear(512, 512, bias=False)
        self.slot_norm = ZCRMSNorm(512)
        self.slot_embedding = nn.Embedding(sum(_COUNTS), 512)
        self.pe_gate = nn.Parameter(torch.zeros(1))
        self.register_buffer('pe', _position_encoding(), persistent=False)
        self.register_buffer('bands', math.pi * 2.0 ** torch.arange(8), persistent=False)

    @classmethod
    def from_archive(cls, archive: MirageArchive) -> 'MirageGrounding':
        def read(name):
            return torch.tensor(archive.f32(name), dtype=torch.float32)

        model = cls()
        state = {
            'final_norm.scale': read('dense/final_norm/scale'),
            'out.bias': read('dense/bias'),
            'slot_proj.weight': read('slot_proj/kernel').T,
            'slot_pool.weight': read('slot_pool/kernel'),  # CQ is already [out, in]
            'slot_norm.scale': read('slot_norm/scale'),
            'slot_embedding.weight': torch.tensor(archive.f32('embedding')[-sum(_COUNTS):]),
            'pe_gate': read('pe_gate'),
        }
        for name in ('coarse', 'mid', 'fine', 'out'):
            state[name + '.weight'] = read(f'dense/{name}/kernel').T
        blocks = [('neck', 'neck_norm', 'neck_dw', 'neck_pw')]
        blocks.extend((f'blocks.{i}', f'block_norm_{i}', f'dw_{i}', f'pw_{i}') for i in range(3))
        for dst, norm, dw, pw in blocks:
            block = DenseBlock.archive_state(archive, norm, dw, pw)
            state.update({f'{dst}.{key}': value for key, value in block.items()})
        model.load_state_dict(state, strict=True)
        return model

    def dense(self, enc, stages, extent):
        """Fuse HWC stem maps into stride-8 heat logits, WH, XY offsets and features."""
        def fuse(x, stride, proj):
            stage = stages[stride]
            mask = stage_mask(extent, len(stage), stride, enc.device)[..., None]
            up = x.repeat_interleave(2, 0).repeat_interleave(2, 1)
            return (up + proj(stage)) * mask, mask

        coarse = self.coarse(enc).reshape(_GRID, _GRID, -1)
        x, mask = fuse(coarse, 16, self.mid)
        x, mask = fuse(self.neck(x, mask), 8, self.fine)
        for block in self.blocks:
            x = block(x, mask)
        feat = F.silu(self.final_norm(x))
        heat, size, offset = self.out(feat).split((2, 4, 4), -1)
        return heat.masked_fill(~mask, -1e4), size * mask, offset * mask, feat

    def _slots(self, feat, enc, valid, groups):
        # Slot geometry uses rounded *canvas* coordinates, not the returned boxes.
        boxes = torch.cat([b for b, _ in groups]).round() / _SCALE
        picked = feat.flatten(0, 1)[_centre(boxes, len(feat))]
        angles = boxes[..., None] * self.bands
        geometry = torch.cat((angles.sin(), angles.cos()), -1).flatten(1)
        x = self.slot_proj(torch.cat((picked, geometry), -1))
        x = x + self.slot_pool(_box_pool(enc, valid, boxes))
        tables = self.slot_embedding.weight.split(_COUNTS)
        tags = torch.cat([table[:len(b)] for table, (b, _) in zip(tables, groups)])
        return self.slot_norm(x) + tags * math.sqrt(enc.shape[-1])

    def memory(self, enc, valid, extent, dense):
        """Keep only valid cells and live object/region slots, in decoder order."""
        heat, size, offset, feat = dense
        groups = _proposals(heat, size, offset, extent)
        cells = (enc + self.pe_gate.sigmoid() * self.pe)[valid]
        slots = self._slots(feat, enc, valid, groups)
        found = {name: _report(*group, extent) for name, group in zip(('objects', 'regions'), groups)}
        return torch.cat((cells, slots)), found

    def forward(self, enc, valid, stages, extent):
        return self.memory(enc, valid, extent, self.dense(enc, stages, extent))
