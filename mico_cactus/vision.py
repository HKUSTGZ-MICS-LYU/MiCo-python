"""Native Mirage inference. No Cactus SDK, JAX, model downloads or device calls."""

import torch
from torch import nn

from models.Mirage import MirageEncoder
from models.MirageGrounding import MirageGrounding, letterbox, read_rgb


class MirageVision(nn.Module):
    """Build the decoder's image memory. OCR and masks never condition text."""

    def __init__(self, archive):
        super().__init__()
        self.encoder = MirageEncoder.from_archive(archive)
        self.grounding = MirageGrounding.from_archive(archive)

    def forward(self, pixels, extent, *, masks=None, image_size=None):
        if masks is not None and image_size is None:
            raise ValueError('original image size is required for bitmaps')
        enc, valid, stages = self.encoder.features(pixels, extent)
        dense = self.grounding.dense(enc, stages, extent)
        memory, found = self.grounding.memory(enc, valid, extent, dense)
        if masks is not None:
            objects = found['objects']
            boxes = [obj['bbox'] for obj in objects]
            bitmaps = masks.bitmaps(dense[-1], stages[4], boxes, extent, image_size)
            for obj, mask in zip(objects, bitmaps, strict=True):
                obj['mask'] = _rle(mask)
        return memory, found


def _rle(mask):
    """Uncompressed column-major run lengths, starting with background."""
    bits = mask.T.flatten()
    boundaries = torch.nonzero(bits[1:] != bits[:-1]).flatten() + 1
    counts = torch.diff(boundaries, prepend=boundaries.new_zeros(1),
                        append=boundaries.new_tensor([bits.numel()])).tolist()
    if bits[0]:
        counts.insert(0, 0)
    return {'size': list(mask.shape), 'counts': counts}


def _description(text):
    """Keep the compact scene record, not the optional trace before it."""
    if '</think>' in text:
        text = text.partition('</think>')[2]
    return text.partition('<think>')[0].strip()


@torch.inference_mode()
def run_mirage(archive, image, *, task='describe', language=None, max_new=None, masks=False):
    """One local image. Return raw proposals, not SDK post-filtered entities.

    The decoder's zero-based <det:i> and <reg:i> references index the original
    object and text proposal lists. Never drop an empty OCR result or reorder
    those lists after conditioning the decoder.
    """
    if task not in ('embed', 'detect', 'ocr', 'describe'):
        raise ValueError(f'unsupported Mirage task: {task}')
    if task != 'describe' and (language is not None or max_new is not None):
        raise ValueError('language and generation options apply only to describe')
    if masks and task not in ('detect', 'describe'):
        raise ValueError('masks require detect or describe')
    rgb = read_rgb(image)
    pixels, extent = letterbox(rgb)
    result = {'image_size': list(rgb.shape[:2]), 'extent': list(extent)}
    if task == 'embed':
        cells = MirageEncoder.from_archive(archive).eval()(pixels, extent)
        return dict(result, features=cells.tolist())

    segmenter = None
    if masks:
        from models.MirageMasks import MirageMasks
        segmenter = MirageMasks.from_archive(archive).eval()
    memory, found = MirageVision(archive).eval()(pixels, extent, masks=segmenter, image_size=rgb.shape[:2])
    # The reader crops the original, not the letterboxed image. Keep the
    # float coordinates for masks/slots and round only for public boxes and OCR.
    for group in found.values():
        for proposal in group:
            proposal['bbox'] = [round(v) for v in proposal['bbox']]
    if task in ('ocr', 'describe') and found['regions']:
        from models.MirageReader import MirageReader
        reader = MirageReader.from_archive(archive).eval()
        for region in found['regions']:
            region['string'] = reader.read(rgb, region['bbox'])
    if task == 'ocr':
        return dict(result, regions=found['regions'])
    result.update(found)
    if task == 'describe':
        from models.MirageDecoder import MirageDecoder
        decoder = MirageDecoder.from_archive(archive).eval()
        language = 'en' if language is None else language
        ids = decoder.generate(memory, language=language, max_new_tokens=256 if max_new is None else max_new,
                               num_detections=len(found['objects']), num_regions=len(found['regions']))
        result.update(language=language, description=_description(decoder.decode(ids)),
                      generated_tokens=len(ids) - 1, truncated=ids[-1] != decoder.eos)
    return result
