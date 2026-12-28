"""Pinned Cactus artifacts, official tasks and native Needle / Whistle / Mirage inference and search."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

from .artifacts import BASE_ARTIFACTS, DEFAULT_CACHE, ENGINE_VERSION, PINS, check_host, fetch, file_sha256, verify
from .official import TASKS, run_official


def _parser():
    cli = argparse.ArgumentParser(prog='python -m mico_cactus', description=__doc__)
    cli.add_argument('--cache', type=Path, default=DEFAULT_CACHE, help='artifact directory (data/cactus)')
    commands = cli.add_subparsers(dest='action', required=True)
    for name in ('fetch', 'verify'):
        p = commands.add_parser(name, help='download missing files and verify' if name == 'fetch'
                                else 'verify pinned files without network access')
        p.add_argument('name', choices=(*PINS, 'all'))
    p = commands.add_parser('inspect', help='read an archive directory without running a model')
    p.add_argument('archive', type=Path)
    p = commands.add_parser('run', help='one offline SDK request; tool proposals only')
    p.add_argument('family', choices=TASKS)
    p.add_argument('task', choices=sorted({t for tasks in TASKS.values() for t in tasks}))
    data = p.add_mutually_exclusive_group()
    data.add_argument('--json', help='inline JSON payload')
    data.add_argument('--input', type=Path, help='read JSON file (default: stdin)')
    p = commands.add_parser('smart-home', help='score the SDK smart-home tool tasks')
    p.add_argument('--split', choices=('all', 'calibration', 'holdout'), default='all')
    p.set_defaults(family='needle3')
    for name in ('run', 'smart-home'):
        p = commands.choices[name]
        p.add_argument('--archive', type=Path, help='trusted local .cact instead of the pinned base')
        p.add_argument('--sha256', help='required checksum for --archive')
    p = commands.add_parser('needle', help='native PyTorch A8/KV8 greedy token diagnostic')
    p.add_argument('--archive', type=Path)
    p.add_argument('--tokens', default='2,10,20,30,40')
    p.add_argument('--max-new', type=int, default=5)
    p = commands.add_parser('whistle', help='native PyTorch audio features or greedy transcription')
    p.add_argument('task', choices=('embed', 'transcribe'))
    p.add_argument('audio', type=Path, help='16 kHz mono PCM16 WAV, at most 30 s')
    p.add_argument('--archive', type=Path)
    p.add_argument('--language', help='optional forced language code for transcription')
    p.add_argument('--max-new', type=int, default=64)
    p = commands.add_parser('mirage', help='native PyTorch image features, boxes, OCR or compact description')
    p.add_argument('task', choices=('embed', 'detect', 'ocr', 'describe'))
    p.add_argument('image', type=Path, help='local image readable by Pillow')
    p.add_argument('--archive', type=Path)
    p.add_argument('--language', help='description language tag (default: en)')
    p.add_argument('--max-new', type=int, help='description token budget (default: 256)')
    p.add_argument('--masks', action='store_true', help='include full-size column-major RLE with detect or describe')
    p = commands.add_parser('slice', help='export a smaller Needle depth rung')
    p.add_argument('--archive', type=Path)
    p.add_argument('--depth', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = commands.add_parser('search', help='CQ2/CQ4 MPQ with task labels or a frozen teacher')
    p.add_argument('--family', choices=TASKS, default='needle3')
    p.add_argument('--depth', type=int, help='Needle only; default: full decoder')
    p.add_argument('--objective', choices=('accuracy', 'kl', 'cosine'), default='accuracy',
                   help='SDK smart-home accuracy, native token KL or audio/image feature cosine')
    p.add_argument('--master', action='store_true', help='quantize from the verified safetensors checkpoint')
    p.add_argument('--teacher', choices=('release', 'master'), default='release',
                   help='full-depth teacher; master requires --master')
    p.add_argument('--calibration', type=Path, help='unlabeled JSONL: text / tokens, audio, or image')
    p.add_argument('--holdout', type=Path, help='disjoint unlabeled JSONL, evaluated only after selection')
    p.add_argument('--temperature', type=float, default=1., help='positive KL softmax temperature')
    p.add_argument('--max-new', type=int, help='teacher cap: Needle 0 scores inputs; Whistle 64, Mirage 128')
    p.add_argument('--language', help='language prompt for Mirage KL only (default: en)')
    p.add_argument('--budget-bytes', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sdk-python', default=sys.executable, help='Python with cactus-compute==4.4.0')
    p.add_argument('--inits', type=int, default=3)
    p.add_argument('--iterations', type=int, default=5)
    p.add_argument('--seed', type=int, default=0)
    return cli


def _official(args):
    from MiCoCact import CactIndex

    check_host()
    if bool(args.archive) != bool(args.sha256):
        raise ValueError('supply --archive and --sha256 together')
    weights = args.archive or verify(args.family, args.cache)
    digest = PINS[args.family].sha256 if not args.archive else file_sha256(weights)
    if args.archive and digest != args.sha256:
        raise ValueError(f'{weights}: SHA-256 mismatch')
    index = CactIndex(weights, validate_tokenizer=True)
    if index.family != args.family:
        raise ValueError(f'expected {args.family}, found {index.family}')
    library = verify('engine', args.cache)
    if args.action == 'smart-home':
        from .evaluate import smart_home
        result = smart_home(weights, library, args.split)
    else:
        if args.input:
            payload = json.loads(args.input.read_text(encoding='utf-8'))
        else:
            payload = json.loads(args.json) if args.json is not None else json.load(sys.stdin)
        result = run_official(args.family, args.task, weights=weights, library=library, payload=payload)
        result['task'] = args.task
    return dict(result, backend='official', family=index.family, engine=ENGINE_VERSION, sha256=digest)


def _native(path, tokens, count):
    import torch
    from models.Needle import SimpleAttentionNetwork

    ids = [int(v) for v in tokens.split(',')]
    if not ids or count < 1:
        raise ValueError('expected non-empty token ids and positive --max-new')
    model = SimpleAttentionNetwork.from_archive(path, device='cpu').eval()
    if len(ids) + count - 1 > model.config.max_seq_len:
        raise ValueError('prompt and generation exceed the model context')
    with torch.inference_mode():
        for _ in range(count):
            scores = model(torch.tensor([ids]), quant=True, kv_quant=True)
            ids.append(int(scores[0, -1].argmax()))
    return {'family': 'needle3', 'backend': 'mico-torch', 'mode': 'A8/KV8 full prefix',
            'sha256': file_sha256(path), 'generated': ids[-count:]}


def _execute(args):
    if args.action in ('fetch', 'verify'):
        op = fetch if args.action == 'fetch' else verify
        names = BASE_ARTIFACTS if args.name == 'all' else [args.name]
        return {k: {'path': str(op(k, args.cache)), 'revision': PINS[k].revision,
                    'bytes': PINS[k].size, 'sha256': PINS[k].sha256} for k in names}
    if args.action in ('run', 'smart-home'):
        return _official(args)
    if args.action == 'inspect':
        from MiCoCact import CactIndex
        return CactIndex(args.archive).summary()
    if args.action == 'whistle':
        from MiCoCact import WhistleArchive
        from .audio import run_whistle
        src = args.archive or verify('whistle', args.cache)
        result = run_whistle(WhistleArchive(src), args.audio, task=args.task, language=args.language,
                             max_new=args.max_new)
        return dict(family='whistle', backend='mico-torch/A8/KV8', task=args.task,
                    sha256=file_sha256(src), result=result)
    if args.action == 'mirage':
        from MiCoCact import MirageArchive
        from .vision import run_mirage
        src = args.archive or verify('mirage', args.cache)
        result = run_mirage(MirageArchive(src), args.image, task=args.task, language=args.language,
                            max_new=args.max_new, masks=args.masks)
        return dict(family='mirage', backend='mico-torch', task=args.task,
                    sha256=file_sha256(src), result=result)
    if args.action == 'search':
        from .evaluate import search_cq
        if args.objective == 'accuracy':
            if args.family != 'needle3':
                raise ValueError(f'{args.family.title()} search requires --objective kl or cosine')
            check_host()
            verify('engine', args.cache)
        checkpoint = verify(args.family + '-master', args.cache) if args.master else None
        return search_cq(verify(args.family, args.cache), args.out, family=args.family, depth=args.depth,
                         budget=args.budget_bytes, sdk_python=args.sdk_python, cache=args.cache,
                         n_inits=args.inits, n_iter=args.iterations, seed=args.seed,
                         checkpoint=checkpoint, objective=args.objective, teacher=args.teacher,
                         calibration=args.calibration, holdout=args.holdout,
                         temperature=args.temperature, max_new=args.max_new, language=args.language)
    src = args.archive or verify('needle3', args.cache)
    if args.action == 'needle':
        return _native(src, args.tokens, args.max_new)
    from MiCoCact import slice_archive, CactArchive
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        staged = Path(tmp) / 'slice.cact'
        info = slice_archive(src, args.depth, staged)
        problems = CactArchive(staged).check()
        if problems:
            raise ValueError(problems[0])
        os.link(staged, args.out)
    return dict(info, path=str(args.out), sha256=file_sha256(args.out))


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.action != 'fetch':
        os.environ.update(HF_HUB_OFFLINE='1', CACTUS_TELEMETRY='0')
    try:
        print(json.dumps(_execute(args), ensure_ascii=False, allow_nan=False))
    except (ValueError, OSError, RuntimeError, ImportError, OverflowError, FloatingPointError) as exc:
        print(f'cactus: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
