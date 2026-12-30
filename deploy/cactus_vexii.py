"""Prepare one standalone MiCo ELF input or decode its serial token output.

Run from the MiCo-python root: python -m deploy.cactus_vexii --help.
Preparation does not use the SDK or a teacher's generated answer.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from MiCoCact import CactArchive, WhistleArchive, MirageArchive, FP16, CQ
from mico_cactus.artifacts import verify
from mico_cactus.tokenizer import RawTokenizer


FAMILIES = {'needle3': CactArchive, 'whistle': WhistleArchive, 'mirage': MirageArchive}


def _validate(a):
    c = a.config
    if a.check() or c.kv_bits != 8 or c.cb_len != 28 or c.qkv_conv_taps != 3 or (
            c.num_kv_heads, c.qk_head_dim, c.v_head_dim, c.mhc_lanes) != (2, 48, 64, 4):
        raise ValueError('unsupported Cactus decoder layout')
    if any(r['dtype'] == CQ and (r['bits'] not in (2, 4) or r['group'] != 128)
           for r in a.records):
        raise ValueError('expected CQ2/CQ4 with 128-lane groups')
    if a.family == 'needle3':
        if (a.head_codes != (2,) or (c.d_model, c.hada_n, c.num_heads) != (768, 1024, 12)
                or not 1 <= c.num_layers <= 20 or c.vocab_size != 8192):
            raise ValueError('expected a Needle 3 release or depth slice with confidence head')
    else:
        if (c.d_model, c.hada_n, c.num_heads, c.num_layers) != (512, 512, 8, 8) or (
                c.kv_window or c.sliding_window or c.vocab_size != (8199 if a.family == 'whistle' else 8299)):
            raise ValueError('unsupported cross decoder')
        if a.family == 'whistle' and a.manifest != (3246, 1, 8192, 8, 4, 9, 128, 3, 80, 16000, 512, 400, 160):
            raise ValueError('unsupported Whistle encoder')
    if (c.out_vocab != c.vocab_size or 0 in c.engram_sites or c.engram_orders != (2, 3)
            or c.engram_sub_dim != 128 or c.num_engram_tables * 128 != c.d_model):
        raise ValueError('unsupported embedding or Engram geometry')
    tok = RawTokenizer(a.blob('tokenizer'))
    if (tok.pad, tok.eos, tok.bos) != (0, 1, 2) or len(tok.pieces) != c.vocab_size - (96 if a.family == 'mirage' else 0):
        raise ValueError('unsupported tokenizer framing')
    return tok


def _probe(a, bos):
    """True decoder block 0 input at BOS. RTL checks the first Q/K head only."""
    from needle_ref import fake_quant_act, rms_unit, zcrmsnorm

    d = a.config.d_model
    emb = a.f32('embedding')[bos] * np.float32(np.sqrt(d))
    norm = fake_quant_act(rms_unit(np.tile(emb, 4)))
    pre = a.f32('mhc_phi_pre')[:4] @ norm * a.f32('mhc_a_pre').flat[0]
    pre += a.f32('mhc_b_pre').reshape(-1)[:4] + np.array([4, -4, -4, -4], np.float32)
    x = zcrmsnorm(emb * (1 / (1 + np.exp(-pre))).sum(), a.f32('layer00.norm_in'))
    heads = []
    for kind in ('q', 'k'):
        y = a.f32(f'layer00.{kind}_proj')[:48] @ fake_quant_act(x)
        y *= a.f32(f'layer00.{kind}_taps').reshape(-1)[:48]
        y = zcrmsnorm(y, a.f32(f'layer00.{kind}_norm'))
        scale = np.abs(y).max() / np.float32(127)
        heads.append(np.rint(y / (scale or 1)).astype(np.int8))
    dot = int(heads[0].astype(np.int32) @ heads[1].astype(np.int32))
    return x.astype('<f4').tobytes() + b''.join(h.tobytes() for h in heads), dot


def _input(args, tok):
    family = args.family
    cfg = {'CX_TAG': -1}
    if family == 'needle3':
        if args.language or args.audio or args.image or (args.text is None) == (args.tokens is None):
            raise ValueError('Needle needs either --text (raw BPE) or --tokens (exact IDs)')
        # Match mico_cactus.distill: the chat template already supplies its
        # framing. An extra BOS can change even a Boolean tool argument.
        if args.text is not None:
            ids = tok.encode(args.text)
            if '<|im_end|>' in tok.pieces:
                cfg['CX_END_TURN'] = tok.pieces.index('<|im_end|>')
        else:
            ids = [int(i) for i in args.tokens.split(',')]
        if not ids or any(i <= 0 or i >= len(tok.pieces) for i in ids):
            raise ValueError('expected non-padding IDs in the vocabulary')
        cfg['CX_PROMPT'] = len(ids)
        return cfg, np.asarray(ids, dtype='<i4').tobytes()
    if args.tokens is not None or args.text is not None:
        raise ValueError('text prompts are only valid for Needle')
    language = args.language or ('en' if family == 'mirage' else None)
    if language:
        tag = f'<|{language}|>'
        if tag not in tok.pieces[8192:]:
            raise ValueError(f'unsupported language {language}')
        cfg['CX_TAG'] = tok.pieces.index(tag)
    if family == 'whistle':
        if args.image or not args.audio:
            raise ValueError('Whistle needs --audio')
        from mico_cactus.audio import load_pcm
        pcm = (load_pcm(args.audio).numpy() * 32768).astype('<i2')
        cfg['CX_SAMPLES'] = len(pcm)
        return cfg, pcm.tobytes()
    if args.audio or not args.image:
        raise ValueError('Mirage needs --image')
    from models.MirageGrounding import load_image
    pixels, (cfg['CX_HEIGHT'], cfg['CX_WIDTH']) = load_image(args.image)
    return cfg, pixels.numpy().tobytes()


def _asm_path(path):
    path = str(path.resolve())
    if not re.fullmatch(r'[\w./+ @=-]+', path):
        raise ValueError('unsupported character in .incbin path')
    return f'"{path}"'


def prepare(args):
    family, out = args.family, args.out.resolve()
    path = (args.archive or verify(family)).resolve()
    archive = FAMILIES[family](path)
    tok = _validate(archive)
    flags, data = _input(args, tok)
    max_new = args.max_new if args.max_new is not None else {'needle3': 8, 'whistle': 64, 'mirage': 256}[family]
    ctx = max(16, flags.get('CX_PROMPT', 2) + max_new)
    if max_new < 1 or ctx > min(512, archive.config.max_seq_len):
        raise ValueError('need 1 or more new tokens and a total context of at most min(512, max_seq_len)')
    # The C decoder validates the directory independently. Also bind the exact
    # geometry/order used to generate the tail names to this build, byte for byte.
    layout = archive.raw[:archive.records[0]['offset']]
    probe, dot = _probe(archive, tok.bos)
    flags.update({f'CX_{family.upper()}': 1, 'CX_FAMILY': f'"{family}"',
                  'NEEDLE_CACT': _asm_path(path), 'CX_CASE_DATA': _asm_path(out / 'case.bin'),
                  'CX_MODEL_BYTES': archive.size, 'CX_LAYOUT_BYTES': len(layout),
                  'CX_DATA_BYTES': len(data), 'CX_PROBE_BYTES': len(probe), 'CX_PROBE_DOT': dot,
                  'CX_MAX_NEW': max_new, 'NEEDLE_CTX': ctx, 'CX_BOS': tok.bos, 'CX_EOS': tok.eos})
    extra = ''
    if family != 'needle3':
        names = archive.names[archive.names.index('final_norm')+1:-1]
        flags['NEEDLE_MODAL_TENSORS'] = len(names)
        # FP16 expands once; the shared decoder allocates the rest (KV, RoPE,
        # mHC, logits) from the same arena and checks its budget in both passes.
        fp = sum(2 * r['nbytes'] for r in archive.records if r['dtype'] == FP16)
        flags['NEEDLE_ARENA_KB'] = (fp + 1023) // 1024 + 2048
        extra = 'static const char *const cx_names[] = {\n' + ''.join(
            f'    "{n}",\n' for n in names) + '};\n'
    header = ''.join(f'#define {k} {v}\n' for k, v in flags.items()) + extra
    case = layout + probe + data
    meta = dict(family=family, archive=str(path), sha256=hashlib.sha256(archive.raw).hexdigest(),
                case_sha256=hashlib.sha256(case).hexdigest(), context=ctx, max_new=max_new,
                bytes=archive.size, probe_dot=dot, input_bytes=len(data), end_turn=flags.get('CX_END_TURN'))
    if family == 'mirage':
        meta['extent'] = [flags['CX_HEIGHT'], flags['CX_WIDTH']]
    if family != 'needle3':
        meta['language'] = tok.pieces[flags['CX_TAG']][2:-2] if flags['CX_TAG'] >= 0 else None
    out.mkdir(parents=True, exist_ok=False)
    (out / 'case.bin').write_bytes(case)
    (out / 'case.h').write_text(header)
    (out / 'case.json').write_text(json.dumps(meta, indent=2) + '\n')
    return meta


def inspect_elf(directory, elf, ram_bytes=64 << 20, *, soc=None):
    """Check in-place segments, reserved stack, payloads and selected Q8 kernel.

    For the SoC profile ram_bytes bounds *external* RAM. The gap between
    banks is not memory, and unused code RAM cannot cover a data overflow.
    """
    meta = json.loads((directory / 'case.json').read_text())
    blob = elf.read_bytes()
    if len(blob) < 52 or blob[:7] != b'\x7fELF\x01\x01\x01':
        raise ValueError('expected ELF32 little endian')
    kind, isa, _, entry, phoff, _, flags, _, stride, n = struct.unpack_from('<HH5I3H', blob, 16)
    if (kind, isa, entry, flags & 6) != (2, 243, 0x80000000, 2) or stride != 32 or phoff + n*stride > len(blob):
        raise ValueError('expected Vexii RV32 single-float executable')
    ph = [struct.unpack_from('<8I', blob, phoff + i*stride) for i in range(n)]
    loads = [p for p in ph if p[0] == 1]
    if soc not in (None, 'cfu', 'simd') or not 0 < ram_bytes <= 64 << 20:
        raise ValueError('invalid SoC backend or RAM bound')
    # The Coral-capable soc_sp.ld reserves a final VRAM program header even
    # for non-RVV builds. Accept only its inert, zero-address placeholder.
    if soc and len(loads) == 3 and loads[-1][2:7] == (0, 0, 0, 0, 0):
        loads.pop()
    banks = [(entry, ram_bytes)] if not soc else [(entry, 256 << 10), (0x82000000, ram_bytes)]
    if len(loads) != len(banks):
        raise ValueError('unexpected PT_LOAD count; check --soc and SPRAM=1')
    for seg, (base, _) in zip(loads, banks):
        if (seg[2:4] != (base, base) or not 0 < seg[4] <= seg[5] or seg[1] + seg[4] > len(blob)):
            raise ValueError('invalid in-place PT_LOAD segment')
    if soc and (loads[0][6] != 5 or loads[1][6] != 6):
        raise ValueError('expected separate RX and RW SoC segments')
    nm = subprocess.check_output(['riscv64-unknown-elf-nm', '-S', str(elf.resolve())], text=True)
    symbols = {}
    for line in nm.splitlines():
        row = line.split()
        if len(row) in (3, 4):
            symbols[row[-1]] = (int(row[0], 16), int(row[1], 16) if len(row) == 4 else 0, row[-2])

    def address(name):
        if name not in symbols:
            raise ValueError(f'missing ELF symbol {name}')
        return symbols[name][0]

    def contents(seg, start, end):
        _, off, base, _, filesz, _, _, _ = seg
        if not base <= start < end <= base + filesz:
            raise ValueError('symbol outside loaded bytes')
        return memoryview(blob)[off+start-base:off+end-base]

    for prefix, key in [('needle_cact', 'sha256'), ('cx_case', 'case_sha256')]:
        start, end = address(prefix + '_start'), address(prefix + '_end')
        if start % 64 or hashlib.sha256(contents(loads[-1], start, end)).hexdigest() != meta[key]:
            raise ValueError(f'payload alignment or digest mismatch: {prefix}')
    if (address('_sp') != loads[-1][2] + loads[-1][5] or not address('__stack_size') or
            not loads[-1][2] + loads[-1][4] <= address('_end') <= address('_sp') - address('__stack_size')):
        raise ValueError('stack missing or overlapping static data')
    batched = 'MiCo_Q8_MatVecStrided' in symbols
    name = 'MiCo_Q8_MatVecStrided' if batched else 'MiCo_Q8_MatMul'
    start = address(name)
    code = contents(loads[0], start, start + symbols[name][1])
    # Count instruction sites, not matches in the weights or the upper half
    # of another instruction. The RTL driver counts dynamic commits separately.
    words = []
    i = 0
    while i < len(code):
        word = int.from_bytes(code[i:i+4], 'little')
        if word & 3 == 3:
            words.append(word)
        i += 4 if word & 3 == 3 else 2
    sites = sum((w & 0xfe00707f) == 0x0200400b for w in words)
    if symbols[name][2] != 'T':
        raise ValueError('missing strong MiCo Q8 override')
    extra = {}
    if soc == 'cfu':
        # The scheduled implementation allows GCC to allocate the scalar
        # operands. Validate bank numbers, not just the custom-0 opcode.
        if '__mico_cfu_vlen' not in symbols:
            raise ValueError('expected SoC VPU Q8 override; missing __mico_cfu_vlen')
        vlen = address('__mico_cfu_vlen')
        schedule = symbols.get('__mico_cfu_schedule', (0,))[0]
        regs = symbols.get('__mico_cfu_vregs', (2,))[0]
        required = {0xbc032073, 0x0000100f, 0x0084200b}
        if batched or schedule:
            loads_q8 = [w for w in words if w & 0xfe00707f == 0x400b]
            dots = [w for w in words if w & 0xfe00707f == 0x100b]
            keys = {1, 2} if schedule == 2 else {1}
            valid = (schedule in (0, 1, 2) and regs == (4 if schedule == 2 else 2) and
                     '__mico_cfu_vregs' in symbols and '__mico_cfu_schedule' in symbols and
                     all((w >> 7 & 31) == 0 and (w >> 15 & 31) for w in loads_q8) and
                     all((w >> 15 & 31) == 0 and (w >> 7 & 31) for w in dots) and
                     {w >> 20 & 31 for w in loads_q8} == keys | {0} and
                     {w >> 20 & 31 for w in dots} == keys)
            extra.update(cfu_schedule=schedule, cfu_vregs=regs, qk_batch=batched)
        else:
            # Historical two-register kernels used fixed a5/a6 and t0.
            required.update((0x0007c00b, 0x0018400b, 0x0010128b))
            valid = regs == 2
            dots = [w for w in words if w == 0x0010128b]
        if (sites or not required.issubset(words) or not valid or
                vlen not in ((128, 256, 512) if batched else (128,))):
            raise ValueError('expected SoC VPU Q8 override; check OPT=cfu, VLEN, schedule and BUILD')
        extra.update(cfu_vlen=vlen, vdot_sites=len(dots))
    elif not sites or '__mico_cfu_vlen' in symbols:
        raise ValueError('missing strong MiCo Q8 SIMD override; check OPT=simd and BUILD')
    if soc:
        extra.update(soc=soc, onchip_bytes=loads[0][5], onchip_limit=banks[0][1],
                     external_bytes=loads[1][5], external_limit=ram_bytes,
                     external_free_bytes=ram_bytes - loads[1][5])
    memsz = sum(seg[5] for seg in loads)
    limit = sum(size for _, size in banks)
    fits = all(seg[5] <= size for seg, (_, size) in zip(loads, banks))
    probe = 'needle_arena' not in symbols
    return dict(family=meta['family'], probe=probe, elf_sha256=hashlib.sha256(blob).hexdigest(),
                archive_bytes=meta['bytes'], load_bytes=sum(seg[4] for seg in loads), ram_bytes=memsz,
                stack_bytes=address('__stack_size'), ram_limit=limit, free_bytes=limit-memsz,
                fits=fits, dotp8_sites=sites, **extra)


def _reference(directory, a, meta):
    """Independent free generation using the exact payload, not the C prefix."""
    import torch

    case = (directory / 'case.bin').read_bytes()
    if hashlib.sha256(case).hexdigest() != meta['case_sha256']:
        raise ValueError('case input changed since preparation')
    data = case[-meta['input_bytes']:]
    n = meta['max_new']
    with torch.inference_mode():
        if a.family == 'needle3':
            from models.Needle import SimpleAttentionNetwork
            model = SimpleAttentionNetwork.from_archive(a).eval()
            prompt = np.frombuffer(data, '<i4').tolist()
            result = []
            for _ in range(n):
                logits = model(torch.tensor([prompt + result]), quant=True, kv_quant=True)
                result.append(int(logits[0, -1].argmax()))
                if result[-1] in (1, meta['end_turn']):
                    break
            return result
        if a.family == 'whistle':
            from models.Whistle import WhistleEncoder
            from models.WhistleDecoder import WhistleDecoder
            pcm = torch.from_numpy(np.frombuffer(data, '<i2').astype(np.float32)) / 32768
            if not torch.count_nonzero(pcm):
                return []
            mem = WhistleEncoder.from_archive(a).eval()(pcm)
            return WhistleDecoder.from_archive(a).eval().generate(mem, language=meta['language'], max_new_tokens=n)
        from mico_cactus.vision import MirageVision
        from models.MirageDecoder import MirageDecoder
        rgb = torch.from_numpy(np.frombuffer(data, np.uint8).copy()).reshape(512, 512, 3)
        mem, proposals = MirageVision(a).eval()(rgb, tuple(meta['extent']))
        return MirageDecoder.from_archive(a).eval().generate(
            mem, language=meta['language'], max_new_tokens=n,
            num_detections=len(proposals['objects']), num_regions=len(proposals['regions']))


def decode(directory, log, compare=False):
    meta = json.loads((directory / 'case.json').read_text())
    family = meta['family']
    a = FAMILIES[family](meta['archive'])
    if hashlib.sha256(a.raw).hexdigest() != meta['sha256']:
        raise ValueError('archive changed since preparation')
    tok = _validate(a)
    text = log.read_text()
    lines = re.findall(r'^CX_TOKENS((?: [0-9]+)*)\r?$', text, re.M)
    if (len(lines) != 1 or f'CX_PASS {family}\n' not in text or 'CX_FAIL' in text
            or f"CX_READY {family} context={meta['context']} " not in text):
        raise ValueError('expected a single completed inference log, not a probe')
    ids = list(map(int, lines[0].split()))
    stops = {tok.eos, meta.get('end_turn')}
    limit = meta['max_new'] + (family != 'needle3')
    if (len(ids) > limit or stops.intersection(ids[:-1]) or
            (ids and len(ids) < limit and ids[-1] not in stops)):
        raise ValueError('invalid generation length or EOS')
    result = {'family': family, 'tokens': ids, 'truncated': bool(ids and ids[-1] not in stops)}
    if family == 'needle3':
        if not ids:
            raise ValueError('missing Needle output')
        result['text'] = tok.decode(ids)
    elif not ids and family == 'whistle' and 'CX_SILENCE\n' in text:
        result.update(language='', text='')
    else:
        if len(ids) < 2 or not 8192 <= ids[0] < len(tok.pieces):
            raise ValueError('invalid language tag in serial output')
        result['language'] = tok.pieces[ids[0]][2:-2]
        if family == 'whistle':
            result['text'] = tok.decode(ids[1:]).strip()
        else:
            from models.MirageDecoder import MirageDecoder
            from mico_cactus.vision import _description
            slots = re.findall(r'^CX_SLOTS (\d+) (\d+)$', text, re.M)
            if len(slots) != 1:
                raise ValueError('missing Mirage slot counts')
            ndet, nreg = map(int, slots[0])
            boxes = re.findall(r'^CX_BOX((?: [0-9]+){5})$', text, re.M)
            if ndet > 64 or nreg > 32 or len(boxes) != ndet + nreg:
                raise ValueError('inconsistent Mirage slot counts')
            if any(t >= 8192 and not (8203 <= t < 8203 + ndet or 8267 <= t < 8267 + nreg) for t in ids[1:]):
                raise ValueError('invalid Mirage slot reference')
            found = []
            for box in boxes:
                *bbox, score = map(int, box.split())
                if max(bbox) > 1000 or score > 1000000:
                    raise ValueError('invalid Mirage box')
                found.append(dict(bbox=bbox, score=score/1000000))
            result.update(objects=found[:ndet], regions=found[ndet:])
            result['description'] = _description(MirageDecoder.from_archive(a).decode(ids))
    if compare:
        ref = _reference(directory, a, meta)
        result['torch_match'] = ids == ref
        if ids != ref:
            result['torch_tokens'] = ref
            result['first_difference'] = next((i for i, (x, y) in enumerate(zip(ids, ref)) if x != y),
                                              min(len(ids), len(ref)))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action', required=True)
    gen = sub.add_parser('prepare')
    gen.add_argument('family', choices=FAMILIES)
    gen.add_argument('--out', type=Path, required=True, help='new directory for the generated case')
    gen.add_argument('--archive', type=Path, help='trusted local .cact instead of the verified release')
    gen.add_argument('--max-new', type=int, help='default: Needle 8 / Whistle 64 / Mirage 256')
    gen.add_argument('--language')
    inputs = gen.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--text', help='Needle raw text or chat template (no automatic BOS)')
    inputs.add_argument('--tokens', help='Needle exact comma-separated prompt IDs')
    inputs.add_argument('--audio', help='Whistle 16 kHz mono PCM16 WAV')
    inputs.add_argument('--image', help='Mirage image to letterbox on the host')
    read = sub.add_parser('decode')
    read.add_argument('directory', type=Path)
    read.add_argument('log', type=Path)
    read.add_argument('--compare', action='store_true', help='rerun the input in PyTorch and compare all IDs')
    check = sub.add_parser('inspect')
    check.add_argument('directory', type=Path)
    check.add_argument('elf', type=Path)
    check.add_argument('--soc', choices=('cfu', 'simd'), help='MiCoSoc with 256 KiB code RAM and SPRAM=1')
    check.add_argument('--ram-bytes', type=int, default=64 << 20, help='RAM budget (external RAM for --soc)')
    args = cli.parse_args()
    try:
        if args.action == 'prepare':
            result = prepare(args)
        elif args.action == 'inspect':
            result = inspect_elf(args.directory, args.elf, args.ram_bytes, soc=args.soc)
        else:
            result = decode(args.directory, args.log, compare=args.compare)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        cli.error(str(exc))
    print(json.dumps(result, ensure_ascii=False))
    if result.get('fits') is False or result.get('torch_match') is False:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
