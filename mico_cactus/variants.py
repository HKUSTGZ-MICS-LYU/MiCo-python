"""Prepare immutable per-record CQ choices once, not once per RF trial."""

from dataclasses import replace
import json
import re

import numpy as np

from MiCoCact import CQ, CactArchive, MirageArchive, WhistleArchive, cq_tensor, write_cact
from MiCoCQ import codebooks_blob
from .tokenizer import RawTokenizer


def _projection(handle, name, cfg, manifest, family):
    """Map a physical CQ record to its unstacked FP32 training matrix."""
    def get(key):
        if key not in handle.keys():
            raise ValueError(f'missing {family} master parameter: {key}')
        if handle.get_slice(key).get_dtype() != 'F32':
            raise ValueError(f'expected FP32 {family} parameter: {key}')
        return handle.get_tensor(key)

    if name == 'embedding':
        return get('embedding/embedding')
    if name.endswith('/kernel'):  # Mirage vision, slot pooling and OCR: no layer stacking
        return get(name).T
    if name.startswith('stem.'):
        return get(name.replace('.', '/') + '/kernel').T
    if match := re.fullmatch(r'engram(\d+)\.(tables|key_proj|value_proj)', name):
        prefix = f'engrams_{int(match[1])}/'
        if match[2] == 'tables':
            tables = get(prefix + 'embedding')
            if tables.shape != (cfg.num_engram_tables, cfg.engram_slots, cfg.engram_sub_dim):
                raise ValueError(f'invalid {name} table dimensions')
            return tables.reshape(-1, cfg.engram_sub_dim)
        return get(prefix + match[2] + '/kernel').T
    if match := re.fullmatch(r'(encoder\.)?(mhc_phi_(pre|post|res))', name):
        section = 'encoder' if match[1] else 'stack'
        layers, lanes = map(int, manifest[3:5]) if match[1] else (cfg.num_layers, cfg.mhc_lanes)
        phi = get(f'{section}/{match[2]}')
        if phi.shape != (layers, lanes * cfg.d_model, lanes ** (2 if match[3] == 'res' else 1)):
            raise ValueError(f'invalid {name} lane dimensions')
        return phi.permute(0, 2, 1).reshape(-1, lanes * cfg.d_model)
    if match := re.fullmatch(r'(encoder|layer)(\d+)\.(cross\.)?(\w+)', name):
        section = 'encoder' if match[1] == 'encoder' else 'stack'
        branch = 'cross_attn/' if match[3] else 'self_attn/'
        if match[4] in ('pw1', 'pw2'):
            branch = ''
        matrices = get(f'{section}/layers/block/{branch}{match[4]}/kernel')
        if matrices.ndim != 3 or len(matrices) != (int(manifest[3]) if section == 'encoder' else cfg.num_layers):
            raise ValueError(f'invalid {name} layer dimensions')
        return matrices[int(match[2])].T
    raise ValueError(f'unknown {family} CQ tensor {name}')


class _MultimodalMaster:
    """Overlay the archive's CQ matrices only; keep deployed floats and tokenizer."""

    def __init__(self, source, checkpoint):
        from safetensors import safe_open

        super().__init__(source)
        self.matrices = {}
        c = self.config
        family = self.family.title()
        tokenizer = RawTokenizer(self.blob('tokenizer'))
        # Mirage's visual reference IDs are embedding rows, not BPE pieces.
        references = sum(self.manifest[20:22]) if self.family == 'mirage' else 0
        if len(tokenizer.pieces) + references != c.vocab_size:
            raise ValueError(f'{family} master requires a complete text and language vocabulary')
        expected = dict(dim=c.d_model, kv_heads=c.num_kv_heads, qk_dim=c.qk_head_dim,
                        v_dim=c.v_head_dim, dec_layers=c.num_layers, taps=c.qkv_conv_taps,
                        lanes=c.mhc_lanes, sites=list(c.engram_sites), orders=list(c.engram_orders),
                        slots=c.engram_slots, hashes=c.engram_heads, rope=c.rope_theta,
                        max_tokens=c.max_seq_len, pad=tokenizer.pad, eos=tokenizer.eos, bos=tokenizer.bos)
        expected.update(self._encoder_config())
        with safe_open(str(checkpoint), framework='pt', device='cpu') as handle:
            metadata = handle.metadata() or {}
            config = json.loads(metadata.get('config', '{}'))
            if (self.family == 'mirage' and metadata.get('format') != self.family
                    or not isinstance(config, dict) or any(config.get(k) != v for k, v in expected.items())):
                raise ValueError(f'{family} master config does not match the archive')
            for name, record in zip(self.names, self.records):
                if record['dtype'] == CQ:
                    matrix = _projection(handle, name, c, self.manifest, family).numpy()
                    if matrix.shape != record['shape'] or not np.isfinite(matrix).all():
                        raise ValueError(f'invalid {family} master tensor {name}')
                    # As in the Needle exporter, group contiguous output rows.
                    # A strided transposed view can change BLAS rounding at CQ boundaries.
                    self.matrices[name] = np.ascontiguousarray(matrix)

    def f32(self, name):
        if name in self.matrices:
            return self.matrices[name]
        return super().f32(name)


class WhistleMaster(_MultimodalMaster, WhistleArchive):
    def _encoder_config(self):
        return dict(zip(('text', 'enc_layers', 'enc_lanes', 'conv_kernel', 'stem', 'stem_stages',
                         'mels', 'rate', 'fft', 'win', 'hop'), self.manifest[2:], strict=True))


class MirageMaster(_MultimodalMaster, MirageArchive):
    def _encoder_config(self):
        m = self.manifest
        return dict(text=m[1], canvas=m[2], stem=list(m[4:9]), body_layers=m[10], hconv_kernel=m[11],
                    mix_kernel=m[12], attn_layers=m[13], attn_heads=m[14], attn_kv_heads=m[15],
                    attn_qk_dim=m[16], attn_v_dim=m[17], enc_rope=m[18], detections=m[20],
                    regions=m[21], stride=m[22], dense_dim=m[23], reader_dim=m[24], reads=m[25],
                    read_width=m[27], reader_blocks=m[29], registers=m[30], pooled_slots=True,
                    grn=True, neck=True, level_memory=True, conv_norm=True)


class VariantBank:
    """Store CQ2 and CQ4 independently, never quantize a previously scored student."""

    def __init__(self, archive, policy, workdir, *, master=None, full=None):
        from MiCoNeedleGen import cq_tensor_inverse

        if not np.array_equal(archive.codebooks, codebooks_blob()):
            raise ValueError('MPQ requires the standard Cactus codebooks')
        self.archive = archive
        self.choices = {}
        self.fixed = {n: archive.as_tensor(n) for n in archive.names
                      if archive.record(n)['dtype'] != CQ or n in policy.frozen}
        if master is not None and archive.family == 'needle3':
            # The exporter's ladder mapping slices and renumbers *all* stacked
            # parameters, including mHC, Engrams and probe rows.
            from .master import export_master
            for b in (2, 4):
                path = workdir / f'master-{b}.cact'
                bits = policy.bits([b] * len(policy.knobs))
                export_master(master, full, path, depth=archive.config.num_layers, bits=bits)
                variant = CactArchive(path)
                if variant.names != archive.names or variant.blob('tokenizer') != archive.blob('tokenizer'):
                    raise ValueError('master export differs from the requested ladder layout')
                for name in variant.names:
                    if name not in self.fixed:
                        self.choices[name, b] = variant.as_tensor(name)
                    elif b == 2 and not ('confidence_head.probes' in policy.frozen
                                         and name.startswith('confidence_head.')):
                        self.fixed[name] = variant.as_tensor(name)
            return
        for name in archive.names:
            if name in self.fixed:
                continue
            if master is not None:
                matrix = master.f32(name)
                with np.errstate(over='raise', invalid='raise'):
                    for b in (2, 4):
                        self.choices[name, b] = cq_tensor(name, matrix, b)
            else:
                original = archive.as_tensor(name)
                self.choices[name, original.bits] = original
                other = 6 - original.bits
                self.choices[name, other] = cq_tensor_inverse(name, archive.f32(name), other)

    def export(self, path, bits):
        a = self.archive
        tensors = [self.fixed[n] if n in self.fixed else self.choices[n, bits[n]] for n in a.names]
        # Multimodal archives store a zero here; the loader expands it for inference.
        cfg = replace(a.config, out_vocab=a.header['out_vocab'])
        write_cact(path, cfg, tensors, codebooks=a.codebooks)
        candidate = type(a)(path)
        actual = {n: r['bits'] for n, r in zip(candidate.names, candidate.records) if r['dtype'] == CQ}
        if actual != bits or candidate.check():
            raise RuntimeError('export did not apply every physical CQ width')
        return candidate
