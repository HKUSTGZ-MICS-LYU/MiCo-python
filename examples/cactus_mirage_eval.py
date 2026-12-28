"""After search, check a trusted local Mirage artifact with the official engine.

Run with the SDK environment as ``python -m examples.cactus_mirage_eval``.
This small colour task is independent of the unlabeled image generator. Never
use its labels to select search candidates or treat it as a vision benchmark.
"""

import argparse
import json
from pathlib import Path
import tempfile

from PIL import Image, ImageDraw

from MiCoCact import CactIndex
from mico_cactus.artifacts import DEFAULT_CACHE, check_host, file_sha256, verify
from mico_cactus.official import run_official


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', type=Path, default=DEFAULT_CACHE)
    parser.add_argument('--archive', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    if bool(args.archive) != bool(args.sha256):
        parser.error('supply --archive and --sha256 together')
    check_host()
    path = args.archive or verify('mirage', args.cache)
    digest = file_sha256(path)
    if args.archive and digest != args.sha256:
        parser.error('archive SHA-256 mismatch')
    if CactIndex(path, validate_tokenizer=True).family != 'mirage':
        parser.error('expected Mirage archive')
    library = verify('engine', args.cache)
    colors = ['red', 'green', 'blue', 'yellow']
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        img = Path(tmp) / 'shape.png'
        for shape, w, h in (('ellipse', 352, 290), ('rectangle', 286, 394), ('triangle', 476, 296)):
            for color in colors:
                image = Image.new('RGB', (w, h), 'white')
                draw = ImageDraw.Draw(image)
                if shape == 'triangle':
                    draw.polygon([(w // 2, 24), (w - 50, h - 32), (50, h - 32)], fill=color)
                else:
                    getattr(draw, shape)((48, 28, w - 48, h - 28), fill=color)
                image.save(img)
                payload = {'image': str(img), 'schema': {'color': {'enum': colors}}}
                out = run_official('mirage', 'extract', weights=path, library=library, payload=payload)
                prediction = out['result']['form']['color']['value']
                rows.append({'shape': shape, 'color': color, 'prediction': prediction})
    matched = sum(r['color'] == r['prediction'] for r in rows)
    print(json.dumps({'sha256': digest, 'samples': len(rows), 'matched': matched, 'rows': rows}))


if __name__ == '__main__':
    main()
