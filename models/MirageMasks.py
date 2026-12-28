"""Mirage instance masks from shared prototypes and local coefficients.

See https://cactuscompute.com/blog/instance-segmentation for the two branches,
box support and the five-cell receptive field of the coefficient head.
"""

import torch
from torch import nn
import torch.nn.functional as F

from MiCoCact import MirageArchive
from .MirageGrounding import DenseBlock
from .Needle import ZCRMSNorm


class _MaskBranch(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList(DenseBlock() for _ in range(2))
        self.final_norm = ZCRMSNorm(128)
        self.out = nn.Linear(128, 32, bias=False)

    def forward(self, x, valid=None):
        for block in self.blocks:
            x = block(x, valid)
        return self.out(F.silu(self.final_norm(x)))


class MirageMasks(nn.Module):
    """One image's stride-8 dense and stride-4 stem features -> instance masks.

    Both inputs are HWC, after SiLU. Boxes are original-image [x1,y1,x2,y2]
    on 0..1000 axes, while extent is (height, width) in valid canvas pixels.
    """

    def __init__(self):
        super().__init__()
        self.edge = nn.Linear(64, 128, bias=False)
        self.proto = _MaskBranch()
        self.coef = _MaskBranch()

    @classmethod
    def from_archive(cls, archive: MirageArchive) -> 'MirageMasks':
        def read(name):
            return torch.tensor(archive.f32('dense/' + name))

        model = cls()
        state = {'edge.weight': read('edge/kernel').T}
        for key, out in (('proto', 'protos'), ('coef', 'coef')):
            state[f'{key}.final_norm.scale'] = read(f'{key}_final_norm/scale')
            state[f'{key}.out.weight'] = read(f'{out}/kernel').T
            for i in range(2):
                block = DenseBlock.archive_state(archive, f'{key}_norm_{i}', f'{key}_dw_{i}',
                                                 f'{key}_pw_{i}')
                state.update({f'{key}.blocks.{i}.{k}': v for k, v in block.items()})
        model.load_state_dict(state, strict=True)
        return model

    def _coefficients(self, feat, cx, cy):
        # Two 3x3 depthwise convolutions see exactly a 5x5 neighbourhood.
        # Mask after *each* block so out-of-image cells cannot feed back in.
        h, w = feat.shape[:2]
        delta = torch.arange(-2, 3, device=feat.device)
        y = cy[:, None, None] + delta[:, None]
        x = cx[:, None, None] + delta
        valid = ((y >= 0) & (y < h) & (x >= 0) & (x < w))[..., None]
        patch = feat[y.clamp(0, h - 1), x.clamp(0, w - 1)]
        return self.coef(patch * valid, valid)[:, 2, 2]

    def _logits(self, feat, edge, boxes, extent):
        height, width = extent
        if (feat.ndim != 3 or feat.shape[2] != 128
                or edge.shape != (2 * feat.shape[0], 2 * feat.shape[1], 64)):
            raise ValueError('expected HWC Mirage features at strides 8 and 4')
        if not (0 < height <= feat.shape[0] * 8 and 0 < width <= feat.shape[1] * 8):
            raise ValueError('extent must be within the Mirage feature grid')
        h, w = (height + 3) // 4, (width + 3) // 4
        if not len(boxes):
            return feat.new_empty((0, h, w))
        boxes = torch.as_tensor(boxes, dtype=torch.float32, device=feat.device)
        if (boxes.ndim != 2 or boxes.shape[1] != 4
                or not ((boxes[:, :2] >= 0) & (boxes[:, :2] <= boxes[:, 2:])
                        & (boxes[:, 2:] <= 1000)).all()):
            raise ValueError('expected [N,4] ordered Mirage boxes in 0..1000')

        # Cropping before the zero-padded convolutions is equivalent to
        # reapplying the top-left valid-image mask at every layer.
        feat = feat[:(h + 1) // 2, :(w + 1) // 2]
        up = feat.repeat_interleave(2, 0).repeat_interleave(2, 1)
        proto = self.proto(up[:h, :w] + self.edge(edge[:h, :w]))

        # Like the region slots, select cells using rounded 0..1000 *canvas*
        # coordinates. Rounding on the source axes changes boundary cells.
        grid = boxes.new_tensor([edge.shape[1], edge.shape[0]] * 2)
        canvas = (boxes * boxes.new_tensor([width, height] * 2) / (4 * grid)).round()
        corners = canvas * grid / 1000
        cx, cy = ((corners[:, :2] + corners[:, 2:]) * .5).long().unbind(1)
        cx, cy = cx.clamp(0, w - 1), cy.clamp(0, h - 1)
        coef = self._coefficients(feat, cx // 2, cy // 2)
        logits = (coef @ proto.flatten(0, 1).T).reshape(-1, h, w)

        x1, y1, x2, y2 = corners.unsqueeze(-1).unbind(1)
        x = torch.arange(w, device=feat.device) + .5
        y = torch.arange(h, device=feat.device) + .5
        rows, cols = (y1 <= y) & (y <= y2), (x1 <= x) & (x <= x2)
        support = rows[:, :, None] & cols[:, None, :]
        # Even a box narrower than one grid cell gets a candidate location.
        support[torch.arange(len(boxes), device=feat.device), cy, cx] = True
        return logits.masked_fill(~support, -torch.inf)

    def probabilities(self, feat, edge, boxes, extent):
        """Stride-4 probabilities. Resize these, not binary masks, for bitmaps."""
        return self._logits(feat, edge, boxes, extent).sigmoid()

    def bitmaps(self, feat, edge, boxes, extent, image_size):
        """Yield one bool bitmap per box, in original (height, width) pixels."""
        height, width = image_size
        if height <= 0 or width <= 0:
            raise ValueError('expected a positive image size')
        probs = self.probabilities(feat, edge, boxes, extent)
        if not len(probs):
            return
        boxes = torch.as_tensor(boxes, dtype=torch.float32, device=feat.device)
        corners = boxes * boxes.new_tensor([width, height] * 2) / 1000
        x = torch.arange(width, device=feat.device)
        y = torch.arange(height, device=feat.device)
        # Interpolate probabilities *before* thresholding. Clip again in source
        # coordinates; interpolation can spread positive cells beyond the box.
        for prob, (x1, y1, x2, y2) in zip(probs, corners):
            mask = F.interpolate(prob[None, None], image_size,
                                 mode='bilinear', align_corners=False)[0, 0] >= .5
            mask &= (x1 <= x) & (x <= x2)
            mask &= ((y1 <= y) & (y <= y2))[:, None]
            yield mask

    def forward(self, feat, edge, boxes, extent):
        """Boolean [N, ceil(height/4), ceil(width/4)] masks at threshold 0.5."""
        return self._logits(feat, edge, boxes, extent) >= 0
