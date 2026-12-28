"""Cactus 4 archive index and Needle 3 / Whistle / Mirage readers and writer.

The directory inside a ``.cact`` file is positional and nameless: 44 bytes per
record carrying dtype, shape, offset, size, group and bits, and nothing that
says which weight it is.  That makes perceptually plausible reads silently
wrong, so this module derives the name of every record from the fixed emission
order and asserts the resulting dtype/shape pattern against the archive. The
Mirage vision tail was matched against the pinned FP32 training checkpoint.

Layout (little-endian throughout)::

    header     196 B = 48 x u32 + 1 x f32
    codebooks  cb_len x 4 B
    directory  num_tensors x 44 B
    blobs      64 B aligned

Only the Needle 3 schema supports ladder slicing.
"""

from __future__ import annotations

import dataclasses
import math
import os
import struct

import numpy as np

from MiCoCQ import (
    CQ_GROUP_SIZE,
    CQ_BITS,
    codebooks_blob,
    cq_pack_matrix,
    cq_unpack_matrix,
    row_layout,
    unpack_lsb,
)

__all__ = [
    "CACT_TAG",
    "CACT_TAG_NEEDLE2",
    "FP16",
    "FP32",
    "CQ",
    "RAW",
    "DTYPE_NAMES",
    "CactConfig",
    "CactTensor",
    "CactArchive",
    "WhistleArchive",
    "MirageArchive",
    "CactIndex",
    "read_header",
    "read_directory",
    "tensor_names",
    "write_cact",
    "HEAD_CODES",
    "check_layout",
    "ladder_order",
    "ladder_layer_indices",
    "slice_archive",
]

CACT_TAG = 0x05E12A84
CACT_TAG_NEEDLE2 = 0x05E12A83
ALIGN = 64

FP16, FP32, CQ, RAW = 1, 2, 3, 4
DTYPE_NAMES = {FP16: "fp16", FP32: "fp32", CQ: "cq", RAW: "raw"}
DTYPE_FROM_NAME = {v: k for k, v in DTYPE_NAMES.items()}

_HDR_FMT = "<48If"
_HDR_BYTES = struct.calcsize(_HDR_FMT)  # 196
_REC_FMT = "<BBHIIIIQQII"
_REC_BYTES = struct.calcsize(_REC_FMT)  # 44

#: field order of the fixed header, matching export.py::_pack_cact
HDR_FIELDS = (
    "tag", "num_tensors", "cb_len", "kv_window", "kv_bits",
    "vocab_size", "out_vocab", "d_model", "num_heads", "num_kv_heads",
    "num_layers", "qk_head_dim", "v_head_dim", "max_seq_len", "hada_n",
    "mhc_lanes", "sliding_window", "global_mask_lo", "global_mask_hi",
    "qkv_conv_taps", "engram_slots", "engram_sub_dim", "num_engram_tables",
    "engram_conv_taps", "engram_conv_dilation", "engram_seed_heads",
    "num_engram_orders", "order0", "order1", "order2", "order3",
    "num_engram_sites", "site0", "site1", "site2", "site3", "site4", "site5",
    "site6", "site7", "site8", "site9", "site10", "site11", "site12",
    "site13", "site14", "site15", "rope_theta",
)

#: probe-head codes carried by ``heads.manifest``
HEAD_CODES = {1: "embedding_head", 2: "confidence_head", 3: "router_head"}


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@dataclasses.dataclass
class CactConfig:
    """Geometry as the archive header carries it."""

    vocab_size: int
    out_vocab: int
    d_model: int
    num_heads: int
    num_kv_heads: int
    num_layers: int
    qk_head_dim: int
    v_head_dim: int
    max_seq_len: int
    hada_n: int
    mhc_lanes: int
    sliding_window: int
    global_layers: tuple
    qkv_conv_taps: int
    engram_slots: int
    engram_sub_dim: int
    num_engram_tables: int
    engram_conv_taps: int
    engram_conv_dilation: int
    engram_seed_heads: int
    engram_orders: tuple
    engram_sites: tuple
    rope_theta: float
    kv_bits: int
    kv_window: int
    num_tensors: int
    cb_len: int

    @classmethod
    def from_header(cls, hdr: dict) -> "CactConfig":
        gmask = hdr["global_mask_lo"] | (hdr["global_mask_hi"] << 32)
        return cls(
            vocab_size=hdr["vocab_size"],
            out_vocab=hdr["out_vocab"] or hdr["vocab_size"],
            d_model=hdr["d_model"],
            num_heads=hdr["num_heads"],
            num_kv_heads=hdr["num_kv_heads"],
            num_layers=hdr["num_layers"],
            qk_head_dim=hdr["qk_head_dim"],
            v_head_dim=hdr["v_head_dim"],
            max_seq_len=hdr["max_seq_len"],
            hada_n=hdr["hada_n"],
            mhc_lanes=hdr["mhc_lanes"],
            sliding_window=hdr["sliding_window"],
            global_layers=tuple(i for i in range(64) if gmask >> i & 1),
            qkv_conv_taps=hdr["qkv_conv_taps"],
            engram_slots=hdr["engram_slots"],
            engram_sub_dim=hdr["engram_sub_dim"],
            num_engram_tables=hdr["num_engram_tables"],
            engram_conv_taps=hdr["engram_conv_taps"],
            engram_conv_dilation=hdr["engram_conv_dilation"],
            engram_seed_heads=hdr["engram_seed_heads"],
            engram_orders=tuple(hdr[f"order{i}"] for i in range(hdr["num_engram_orders"])),
            engram_sites=tuple(hdr[f"site{i}"] for i in range(hdr["num_engram_sites"])),
            rope_theta=float(hdr["rope_theta"]),
            kv_bits=hdr["kv_bits"],
            kv_window=hdr["kv_window"],
            num_tensors=hdr["num_tensors"],
            cb_len=hdr["cb_len"],
        )

    @property
    def engram_heads(self) -> int:
        return self.num_engram_tables // max(1, len(self.engram_orders))

    @property
    def kv_dim(self) -> int:
        return self.num_kv_heads * (self.qk_head_dim + self.v_head_dim)

    def header_tuple(self, num_tensors: int, cb_len: int) -> tuple:
        gmask = 0
        for g in self.global_layers or ():
            gmask |= 1 << int(g)
        orders4 = (list(self.engram_orders) + [0, 0, 0, 0])[:4]
        sites16 = (list(self.engram_sites) + [0] * 16)[:16]
        return (
            CACT_TAG, num_tensors, cb_len, int(self.kv_window), int(self.kv_bits),
            self.vocab_size, self.out_vocab,
            self.d_model, self.num_heads, self.num_kv_heads,
            self.num_layers, self.qk_head_dim, self.v_head_dim, self.max_seq_len,
            self.hada_n, self.mhc_lanes, int(self.sliding_window or 0),
            gmask & 0xFFFFFFFF, (gmask >> 32) & 0xFFFFFFFF,
            int(self.qkv_conv_taps or 0),
            self.engram_slots, self.engram_sub_dim, self.num_engram_tables,
            self.engram_conv_taps, self.engram_conv_dilation, self.engram_seed_heads,
            len(self.engram_orders), *orders4,
            len(self.engram_sites), *sites16,
            float(self.rope_theta),
        )


# --------------------------------------------------------------------------
# Header / directory
# --------------------------------------------------------------------------


def read_header(src) -> dict:
    """Parse the fixed header and codebook region from a path or bytes."""
    raw = src if isinstance(src, (bytes, bytearray)) else _read_prefix(src, _HDR_BYTES_MAX)
    if len(raw) < _HDR_BYTES:
        raise ValueError(f"truncated .cact header: {len(raw)} bytes")
    values = struct.unpack_from(_HDR_FMT, raw, 0)
    if values[0] == CACT_TAG_NEEDLE2:
        raise ValueError("Needle 2 archive (tag 0x05E12A83); expected a Cactus 4 archive")
    if values[0] != CACT_TAG:
        raise ValueError(f"unexpected .cact tag 0x{values[0]:08X}")
    hdr = dict(zip(HDR_FIELDS, values))
    cb_len = hdr["cb_len"]
    if cb_len != 28 or len(raw) < _HDR_BYTES + cb_len * 4:
        raise ValueError("invalid or truncated Cactus codebooks (expected 28 floats)")
    if not 0 < hdr['num_tensors'] <= 65536:
        raise ValueError('invalid .cact directory count')
    if not 0 < hdr['num_layers'] <= 64 or hdr['num_engram_orders'] > 4 or hdr['num_engram_sites'] > 16:
        raise ValueError('invalid .cact decoder geometry')
    if not all(hdr[key] for key in ('vocab_size', 'd_model', 'num_heads', 'num_kv_heads',
                                     'qk_head_dim', 'v_head_dim', 'max_seq_len', 'mhc_lanes', 'hada_n')):
        raise ValueError('zero-sized .cact decoder dimension')
    if hdr['out_vocab'] > hdr['vocab_size'] or hdr['num_heads'] % hdr['num_kv_heads']:
        raise ValueError('invalid .cact vocabulary or attention geometry')
    hdr["codebooks"] = struct.unpack_from(f"<{cb_len}f", raw, _HDR_BYTES)
    if not all(map(math.isfinite, (*hdr['codebooks'], hdr['rope_theta']))) or hdr['rope_theta'] <= 0:
        raise ValueError('invalid .cact codebooks or RoPE theta')
    hdr["directory_offset"] = _HDR_BYTES + cb_len * 4
    return hdr


_HDR_BYTES_MAX = _HDR_BYTES + 28 * 4


def _read_prefix(path, n: int) -> bytes:
    with open(path, "rb") as fh:
        return fh.read(n)


def read_directory(src, hdr: dict | None = None) -> list:
    """Parse the positional tensor directory."""
    if hdr is None:
        hdr = read_header(src)
    n = hdr["num_tensors"]
    if isinstance(src, (bytes, bytearray)):
        raw = bytes(src[hdr["directory_offset"]:hdr["directory_offset"] + n * _REC_BYTES])
    else:
        with open(src, "rb") as fh:
            fh.seek(hdr["directory_offset"])
            raw = fh.read(n * _REC_BYTES)
    if len(raw) != n * _REC_BYTES:
        raise ValueError(f"truncated directory: {len(raw)} of {n * _REC_BYTES} bytes")
    out = []
    for i in range(n):
        dtype, ndim, _pad, s0, s1, s2, s3, offset, nbytes, group, bits = \
            struct.unpack_from(_REC_FMT, raw, i * _REC_BYTES)
        out.append({
            "index": i,
            "dtype": dtype,
            "ndim": ndim,
            "shape": tuple((s0, s1, s2, s3)[:ndim]),
            "offset": offset,
            "nbytes": nbytes,
            "group": group,
            "bits": bits,
        })
    return out


def check_layout(hdr: dict, records: list, file_size=None) -> list:
    """Verify the invariants the C runtime relies on; return a list of problems."""
    problems = []
    if len(records) != hdr['num_tensors']:
        problems.append('directory count mismatch')
    pos = hdr["directory_offset"] + hdr["num_tensors"] * _REC_BYTES
    for r in records:
        expected = (pos + ALIGN - 1) & ~(ALIGN - 1)
        if r["offset"] % ALIGN:
            problems.append(f"tensor {r['index']}: offset {r['offset']} not {ALIGN}-aligned")
        if r["offset"] != expected:
            problems.append(f"tensor {r['index']}: offset {r['offset']} != {expected}")
        pos = r["offset"] + r["nbytes"]
        if not r['nbytes'] or r['ndim'] > 4 or any(d <= 0 for d in r['shape']):
            problems.append(f"tensor {r['index']}: invalid shape or empty payload")
        if r['dtype'] not in DTYPE_NAMES:
            problems.append(f"tensor {r['index']}: unsupported dtype {r['dtype']}")
        elif r['dtype'] != CQ:
            if r['group'] or r['bits']:
                problems.append(f"tensor {r['index']}: unexpected quantization fields")
            if r['dtype'] == RAW:
                if r['ndim'] or r['index'] != len(records) - 1:
                    problems.append(f"tensor {r['index']}: misplaced RAW tokenizer")
            elif r['nbytes'] != math.prod(r['shape']) * (2 if r['dtype'] == FP16 else 4):
                problems.append(f"tensor {r['index']}: floating-point byte count mismatch")
        if r["dtype"] == CQ:
            if r["ndim"] != 2:
                problems.append(f"tensor {r['index']}: CQ ndim {r['ndim']} != 2")
                continue
            out, in_dim = r["shape"]
            if not in_dim or r['group'] != CQ_GROUP_SIZE or r['bits'] not in CQ_BITS:
                problems.append(f"tensor {r['index']}: unsupported CQ group, width or length")
                continue
            in_pad, row_bytes, norms = row_layout(in_dim, r["bits"], r["group"])
            expect = out * row_bytes + out * norms * 2
            if r["nbytes"] != expect:
                problems.append(
                    f"tensor {r['index']}: CQ nbytes {r['nbytes']} != {expect} "
                    f"(shape={r['shape']} group={r['group']} bits={r['bits']})")
            if in_pad % 8:
                problems.append(f"tensor {r['index']}: in_pad {in_pad} not 8-aligned")
    if file_size is not None and pos != file_size:
        problems.append(f'archive size {file_size} does not match final record end {pos}')
    return problems


# --------------------------------------------------------------------------
# Positional naming
# --------------------------------------------------------------------------


def _hada_layout(p, d, n):
    a = 1 << ((n - 1).bit_length() // 2)
    b = n // a
    for key in ('d1', 'd2', 'b2', 'd3', 'd4'):
        yield p + key, FP16, (n,)
    for i in (1, 2, 3):
        yield f'{p}w{i}a', FP16, (a, a)
        yield f'{p}w{i}b', FP16, (b, b)
    yield p + 'cond_v', FP16, (d, 8)
    yield p + 'cond_u', FP16, (8, n)


def _mhc_layout(p, layers, lanes, d):
    for key in ('pre', 'post', 'res'):
        yield p + 'mhc_a_' + key, FP16, (layers,)
    for key in ('pre', 'post', 'res'):
        yield p + 'mhc_b_' + key, FP16, (layers, lanes, lanes) if key == 'res' else (layers, lanes)
    for key in ('pre', 'post', 'res'):
        rows = layers * lanes * (lanes if key == 'res' else 1)
        yield p + 'mhc_phi_' + key, CQ, (rows, lanes * d)


def _decoder_layout(cfg: CactConfig):
    """Single source for the nameless shared decoder, including non-square heads."""
    d, h, v = cfg.d_model, cfg.qk_head_dim, cfg.v_head_dim
    layers, lanes, n = cfg.num_layers, cfg.mhc_lanes, cfg.hada_n
    qkv = [('q', cfg.num_heads * h), ('k', cfg.num_kv_heads * h), ('v', cfg.num_kv_heads * v)]
    yield 'embedding', CQ, (cfg.vocab_size, d)
    for layer in range(layers):
        p = f'layer{layer:02d}.'
        yield p + 'norm_in', FP16, (d,)
        for key, width in qkv:
            yield p + key + '_proj', CQ, (width, d)
        if cfg.qkv_conv_taps:
            for key, width in qkv:
                yield p + key + '_taps', FP16, (cfg.qkv_conv_taps, width)
        yield p + 'q_norm', FP16, (h,)
        yield p + 'k_norm', FP16, (h,)
        yield p + 'gate_proj', CQ, (cfg.num_heads * v, d)
        yield p + 'out_proj', CQ, (d, cfg.num_heads * v)
        yield p + 'post_norm', FP16, (d,)
        yield p + 'attn_gate', FP16, (1,)
        yield p + 'pre_hada', FP16, (d,)
        yield from _hada_layout(p, d, n)
    yield from _mhc_layout('', layers, lanes, d)
    yield 'hada_p1', FP32, (n,)
    yield 'hada_p2', FP32, (n,)
    for site in range(len(cfg.engram_sites)):
        p = f'engram{site}.'
        yield p + 'tables', CQ, (cfg.num_engram_tables * cfg.engram_slots, cfg.engram_sub_dim)
        yield p + 'key_proj', CQ, (d, d)
        yield p + 'value_proj', CQ, (d, d)
        yield p + 'taps', FP16, (cfg.engram_conv_taps, d)
    yield 'final_norm', FP16, (d,)


def _projections(cfg, p, kv):
    d, h, v = cfg.d_model, cfg.qk_head_dim, cfg.v_head_dim
    yield p + 'q_proj', CQ, (cfg.num_heads * h, d)
    yield p + 'k_proj', CQ, (kv * h, d)
    yield p + 'v_proj', CQ, (kv * v, d)
    yield p + 'gate_proj', CQ, (cfg.num_heads * v, d)
    yield p + 'out_proj', CQ, (d, cfg.num_heads * v)


def _cross_layout(cfg):
    """Whistle and Mirage cross K/V use all heads, unlike decoder self-attention."""
    d, h = cfg.d_model, cfg.qk_head_dim
    for i in range(cfg.num_layers):
        p = f'layer{i:02d}.'
        yield p + 'cross_norm', FP16, (d,)
        yield from _projections(cfg, p + 'cross.', cfg.num_heads)
        yield p + 'cross_q_norm', FP16, (h,)
        yield p + 'cross_k_norm', FP16, (h,)
        yield p + 'post_cross_norm', FP16, (d,)
        yield p + 'cross_gate', FP16, (1,)
    yield 'pe_gate', FP16, (1,)


def _whistle_layout(cfg, manifest):
    """Audio v1 extension in upstream audio_tensors order."""
    _, _, text, layers, lanes, kernel, stem, stages, mels, _, fft, win, hop = map(int, manifest)
    if (text >= cfg.vocab_size or not kernel % 2 or stages > 16 or not hop <= win <= fft
            or cfg.hada_n != 1 << (cfg.d_model - 1).bit_length()):
        raise ValueError('invalid Whistle manifest or decoder dimensions')
    d, h = cfg.d_model, cfg.qk_head_dim
    yield 'audio.manifest', FP32, (13,)
    yield from _cross_layout(cfg)
    for i in range(layers):
        p = f'encoder{i:02d}.'
        for key in ('pre_hada_norm_0', 'ZCRMSNorm_0', 'post_attn_norm',
                    'conv_norm', 'conv_out_norm', 'pre_hada_norm'):
            yield p + key, FP16, (d,)
        yield from _projections(cfg, p, cfg.num_kv_heads)
        yield p + 'q_norm', FP16, (h,)
        yield p + 'k_norm', FP16, (h,)
        yield p + 'attn_gate', FP16, (1,)
        yield p + 'pw1', CQ, (2 * d, d)
        yield p + 'pw2', CQ, (d, d)
        yield p + 'dw', FP16, (kernel, d)
        for key in ('hadamard_mlp_0.', 'hadamard_mlp.'):
            yield from _hada_layout(p + key, d, cfg.hada_n)
    yield from _mhc_layout('encoder.', layers, lanes, d)
    yield 'encoder.final_norm', FP16, (d,)
    yield 'stem.w', FP16, (9, stem)
    for i in range(1, stages):
        yield f'stem.dw_{i}', FP16, (9, stem)
        yield f'stem.pw_{i}', CQ, (stem, stem)
    yield 'stem.out', CQ, (d, stem * ((mels + (1 << stages) - 1) >> stages))
    yield 'mel', FP32, (fft // 2 + 1, mels)


# Only this vision revision has an independently verified physical name map.
# Includes the dense mask branches and CTC reader absent from the JAX forward.
_MIRAGE_MANIFEST = (4721, 8192, 512, 5, 32, 64, 128, 256, 512, 0, 16, 65, 3,
                    12, 4, 1, 32, 64, 10000, 11, 64, 32, 8, 128, 384, 8, 48,
                    320, 306, 4, 4, 1, 1, 1, 1, 1)


def _mirage_layout(cfg, manifest):
    """Keep the checkpoint key for visual tensors. Only CQ kernels transpose."""
    if (tuple(manifest) != _MIRAGE_MANIFEST or cfg.vocab_size != 8192 + 11 + 64 + 32
            or cfg.out_vocab != cfg.vocab_size or cfg.d_model != 512 or cfg.num_layers != 8
            or cfg.qkv_conv_taps != 3 or cfg.hada_n != 512 or cfg.max_seq_len != 1536):
        raise ValueError('unsupported Mirage manifest or decoder geometry')
    yield 'vision.manifest', FP32, (36,)
    yield from _cross_layout(cfg)
    d = cfg.d_model
    yield 'stem/w0', FP16, (27, 32)
    yield 'stem/norm_0/scale', FP16, (32,)
    for i, channels in enumerate((32, 64, 128, 256), 1):
        yield f'stem/dw_{i}', FP16, (9, channels)
        yield f'stem/pw_{i}/kernel', FP16, (channels, 2 * channels)
        yield f'stem/norm_{i}/scale', FP16, (2 * channels,)

    def hconv(p):
        yield p + 'hconv_norm/scale', FP16, (d,)
        yield p + 'hconv/gate_conv', FP16, (d, 65)
        yield p + 'hconv/gate_bias', FP16, (d,)
        yield p + 'hconv/value_conv', FP16, (d, 65)
        yield p + 'hconv/out_conv', FP16, (d, 65)

    for i in range(16):
        p = f'body_{i}/'
        yield p + 'mix_norm/scale', FP16, (d,)
        for key in ('value', 'gate'):
            yield p + 'mix/dw_' + key, FP16, (9, d)
            yield p + 'mix/b_' + key, FP16, (d,)
        yield p + 'mix/dw_down', FP16, (9, d)
        yield from hconv(p)
        yield p + 'grn/gamma', FP16, (d,)
        yield p + 'grn/beta', FP16, (d,)
    for i in range(12):
        p = f'top_{i}/'
        yield p + 'attn_norm/scale', FP16, (d,)
        for key, width in (('q', 128), ('k', 32), ('v', 64), ('gate', 256)):
            yield p + f'self_attn/{key}_proj/kernel', CQ, (width, d)
        yield p + 'self_attn/out_proj/kernel', CQ, (d, 256)
        yield p + 'self_attn/q_norm/scale', FP16, (32,)
        yield p + 'self_attn/k_norm/scale', FP16, (32,)
        yield p + 'post_attn_norm/scale', FP16, (d,)
        yield p + 'attn_gate', FP16, (1,)
        yield from hconv(p)
    yield 'enc_norm/scale', FP16, (d,)
    yield 'registers', FP16, (4, d)
    for i in range(12):
        yield f'level_norm_{i}/scale', FP16, (d,)
    yield 'level_gates', FP16, (12, d)

    def block(norm, dw, pw):
        yield f'dense/{norm}/scale', FP16, (128,)
        yield f'dense/{dw}', FP16, (9, 128)
        yield f'dense/{pw}/kernel', FP16, (128, 128)

    for key, width in (('coarse', d), ('fine', 128), ('mid', 256)):
        yield f'dense/{key}/kernel', FP16, (width, 128)
    yield from block('neck_norm', 'neck_dw', 'neck_pw')
    for i in range(3):
        yield from block(f'block_norm_{i}', f'dw_{i}', f'pw_{i}')
    yield 'dense/final_norm/scale', FP16, (128,)
    yield 'dense/out/kernel', FP32, (128, 10)
    yield 'dense/bias', FP32, (10,)
    yield 'dense/edge/kernel', FP16, (64, 128)
    for key, output in (('proto', 'protos'), ('coef', 'coef')):
        for i in range(2):
            yield from block(f'{key}_norm_{i}', f'{key}_dw_{i}', f'{key}_pw_{i}')
        yield f'dense/{key}_final_norm/scale', FP16, (128,)
        yield f'dense/{output}/kernel', FP32, (128, 32)
    yield 'slot_proj/kernel', FP16, (192, d)
    yield 'slot_norm/scale', FP16, (d,)
    yield 'slot_pool/kernel', CQ, (d, d)

    yield 'reader/w0', FP16, (27, 32)
    yield 'reader/stage_norm_0/scale', FP16, (32,)
    for i, (src, dst) in enumerate(((32, 64), (64, 128), (128, 384))):
        yield f'reader/dw_{i}', FP16, (9, src)
        yield f'reader/pw_{i}/kernel', CQ, (dst, src)
        yield f'reader/stage_norm_{i+1}/scale', FP16, (dst,)
    for i in range(4):
        yield f'reader/norm_{i}/scale', FP16, (384,)
        yield f'reader/mix_{i}', FP16, (5, 384)
        yield f'reader/up_{i}/kernel', CQ, (768, 384)
        yield f'reader/down_{i}/kernel', CQ, (384, 384)
    yield 'reader/final_norm/scale', FP16, (384,)
    yield 'reader/out/kernel', CQ, (307, 384)
    yield 'reader/out/bias', FP32, (307,)
    yield 'reader/alphabet', FP32, (306,)


def tensor_names(config: CactConfig, head_codes=(2,), has_tokenizer: bool = True) -> list:
    """Names of the decoder, optional text probes and RAW attachment, in file order."""
    names = [name for name, _, _ in _decoder_layout(config)]
    if head_codes:
        names.append("heads.manifest")
    for code in head_codes:
        key = HEAD_CODES.get(int(code))
        if key is None:
            raise ValueError(f"unknown probe-head code {code}")
        names += [f"{key}.probes", f"{key}.gain", f"{key}.query",
                  f"{key}.row_bias", f"{key}.proj", f"{key}.bias"]
    if has_tokenizer:
        names.append("tokenizer")
    return names


# --------------------------------------------------------------------------
# Tensor descriptors and writing
# --------------------------------------------------------------------------


@dataclasses.dataclass
class CactTensor:
    name: str
    dtype: int
    shape: tuple
    blob: bytes
    group: int = 0
    bits: int = 0

    @property
    def nbytes(self) -> int:
        return len(self.blob)


def fp16_tensor(name: str, arr) -> CactTensor:
    a = np.asarray(arr, dtype=np.float16)
    return CactTensor(name, FP16, a.shape, a.tobytes())


def fp32_tensor(name: str, arr) -> CactTensor:
    a = np.asarray(arr, dtype=np.float32)
    return CactTensor(name, FP32, a.shape, a.tobytes())


def cq_tensor(name: str, arr, bits: int, group: int = CQ_GROUP_SIZE) -> CactTensor:
    blob, shape = cq_pack_matrix(np.asarray(arr, dtype=np.float32), bits, group)
    return CactTensor(name, CQ, shape, blob, group, int(bits))


def raw_tensor(name: str, blob: bytes) -> CactTensor:
    return CactTensor(name, RAW, (), bytes(blob))


def write_cact(path: str, config: CactConfig, tensors, tokenizer: bytes | None = None,
               codebooks: np.ndarray | None = None) -> dict:
    """Write a Cactus archive.

    ``tensors`` must already be in positional order (see :func:`tensor_names`);
    the tokenizer blob, when given, is appended as the final RAW record.
    """
    tensors = list(tensors)
    if tokenizer is not None:
        tensors.append(raw_tensor("tokenizer", tokenizer))
    if config.num_layers > 64:
        raise ValueError("cact global_mask holds 64 layers")
    if len(config.engram_sites) > 16:
        raise ValueError("cact header holds 16 engram sites")
    if len(config.engram_orders) > 4:
        raise ValueError("cact header holds 4 engram orders")
    if any(len(t.shape) > 4 for t in tensors):
        raise ValueError("cact records hold at most four dimensions")

    cb = codebooks_blob() if codebooks is None else np.asarray(codebooks, np.float32)
    header = struct.pack(_HDR_FMT, *config.header_tuple(len(tensors), len(cb))) + cb.tobytes()

    pos = len(header) + len(tensors) * _REC_BYTES
    offsets = []
    for t in tensors:
        pos = (pos + ALIGN - 1) & ~(ALIGN - 1)
        offsets.append(pos)
        pos += t.nbytes

    directory = b"".join(
        struct.pack(_REC_FMT, t.dtype, len(t.shape), 0,
                    *(list(t.shape) + [0, 0, 0, 0])[:4], off, t.nbytes,
                    t.group, t.bits)
        for t, off in zip(tensors, offsets)
    )

    buf = bytearray(header + directory)
    for t, off in zip(tensors, offsets):
        buf.extend(b"\x00" * (off - len(buf)))
        buf.extend(t.blob)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(buf)
    return {"path": path, "bytes": len(buf), "tensors": len(tensors)}


# --------------------------------------------------------------------------
# Archive reader
# --------------------------------------------------------------------------


class CactIndex:
    """Read metadata without loading weights or executing code from the SDK.

    The common decoder ends at final_norm. Its position depends on the depth,
    tap configuration and surviving Engram sites, not on a fixed record number.
    Unknown extensions remain inspectable but cannot enter the native reader.
    """

    def __init__(self, src, *, validate_tokenizer=False):
        self.header = read_header(src)
        self.config = cfg = CactConfig.from_header(self.header)
        self.records = rr = read_directory(src, self.header)
        self.size = len(src) if isinstance(src, (bytes, bytearray)) else os.path.getsize(src)
        problems = check_layout(self.header, rr, self.size)
        if problems:
            raise ValueError(problems[0])
        if any(i >= cfg.num_layers for i in cfg.global_layers + cfg.engram_sites):
            raise ValueError('invalid decoder layer index')
        if len(set(cfg.engram_sites)) != len(cfg.engram_sites):
            raise ValueError('duplicate Engram layer index')

        self.head_codes = ()
        self.manifest = ()
        self.family = 'unknown'
        decoder = list(_decoder_layout(cfg))
        self.tail = t = len(decoder)
        if len(rr) <= t or rr[-1]['dtype'] != RAW:
            raise ValueError('incomplete decoder or missing RAW tokenizer')
        if validate_tokenizer:
            self._check_tokenizer(src)
        for i, (_, dtype, shape) in enumerate(decoder):
            self._expect(i, dtype, shape)
        rec = rr[t]
        if t == len(rr) - 1:
            self.family = 'needle3'  # fine-tuned, no probe heads
        elif rec['dtype'] == FP16 and rec['shape'] in ((1,), (2,), (3,)):
            n = rec['shape'][0]
            codes = struct.unpack(f'<{n}e', self._payload(src, rec))
            if len(set(codes)) != n or not all(c in HEAD_CODES for c in codes):
                raise ValueError('invalid probe head codes')
            if len(rr) != t + 1 + n * 6 + 1:
                raise ValueError('archive tail does not match head layout')
            self.head_codes = tuple(map(int, codes))
            self.family = 'needle3'
        elif rec['dtype'] == FP32 and rec['shape'] in ((13,), (36,)):
            self.manifest = m = struct.unpack(f"<{rec['shape'][0]}f", self._payload(src, rec))
            if not all(math.isfinite(v) for v in m):
                raise ValueError('non-finite modality manifest')
            if len(m) == 13 and m[:2] == (3246, 1):
                # manifest, cross-attention, PE gate, encoder, mHC + norm,
                # stem (2 tensors per stage), mel matrix and RAW tokenizer.
                if not all(x.is_integer() and x > 0 for x in m[2:]):
                    raise ValueError('invalid Whistle encoder geometry')
                if len(rr) != t + 1 + 10 * cfg.num_layers + 1 + 43 * m[3] + 10 + 2 * m[7] + 2:
                    raise ValueError('unexpected Whistle encoder length')
                for i, (_, dtype, shape) in enumerate(_whistle_layout(cfg, m), start=t):
                    self._expect(i, dtype, shape)
                self.family = 'whistle'
            elif len(m) == 36 and m[0] == 4721:
                vision = list(_mirage_layout(cfg, m))
                if len(rr) != t + len(vision) + 1:
                    raise ValueError('unexpected Mirage encoder length')
                for i, (_, dtype, shape) in enumerate(vision, start=t):
                    self._expect(i, dtype, shape)
                self.family = 'mirage'

    def _check_tokenizer(self, src):
        """Validate the Cactus RAW BPE stream, not a SentencePiece protobuf."""
        record = self.records[-1]
        if not 24 <= record['nbytes'] <= 16 * 1024 * 1024:
            raise ValueError('invalid RAW tokenizer length')
        raw = self._payload(src, record)
        count, *special = struct.unpack_from('<5I', raw)
        if not 0 < count <= self.config.vocab_size or max(special) >= count:
            raise ValueError('invalid RAW tokenizer vocabulary')
        pos = 24
        for i in range(count):
            if pos + 7 > len(raw):
                raise ValueError(f'truncated RAW tokenizer at piece {i}')
            score, kind, length = struct.unpack_from('<fBH', raw, pos)
            pos += 7 + length
            if kind > 4 or not math.isfinite(score) or pos > len(raw):
                raise ValueError(f'invalid RAW tokenizer piece {i}')
        if pos != len(raw):
            raise ValueError('unexpected trailing RAW tokenizer bytes')

    def _expect(self, index, dtype, shape):
        rec = self.records[index]
        if (rec['dtype'], rec['shape']) != (dtype, shape):
            raise ValueError(f"tensor {rec['index']}: expected {DTYPE_NAMES[dtype]}{shape}")

    @staticmethod
    def _payload(src, record):
        offset, count = record['offset'], record['nbytes']
        if isinstance(src, (bytes, bytearray)):
            return src[offset:offset + count]
        with open(src, 'rb') as stream:
            stream.seek(offset)
            return stream.read(count)

    def summary(self):
        cfg = self.config
        return {
            'family': self.family, 'bytes': self.size, 'records': len(self.records),
            'layers': cfg.num_layers, 'd_model': cfg.d_model, 'vocab': cfg.vocab_size,
            'out_vocab_raw': self.header['out_vocab'], 'kv_bits': cfg.kv_bits,
            'kv_window': cfg.kv_window, 'head_codes': list(self.head_codes),
            'tail_index': self.tail, 'manifest': list(self.manifest),
            'cq_counts': {str(b): sum(r['bits'] == b for r in self.records) for b in CQ_BITS},
            'tokenizer_bytes': self.records[-1]['nbytes'],
        }


class _NamedArchive:
    """Shared payload access. Keep the family-specific entry points disjoint."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as fh:
            self.raw = fh.read()
        index = CactIndex(self.raw)
        if index.family != self.family:
            raise ValueError(f'{self.family} required; cannot load {index.family} weights')
        self.header = index.header
        self.config = index.config
        self.records = index.records
        self.codebooks = np.asarray(self.header["codebooks"], dtype=np.float32)

        self.head_codes = index.head_codes
        self.manifest = index.manifest
        self._types = {n: dtype for n, dtype, _ in _decoder_layout(self.config)}
        self._types.update(self._extension_types())
        self._types['tokenizer'] = RAW
        self.names = list(self._types)
        if len(self.names) != len(self.records):
            raise ValueError(
                f"positional name map has {len(self.names)} entries but the "
                f"archive holds {len(self.records)} tensors; refusing to guess")
        self._by_name = {n: r for n, r in zip(self.names, self.records)}

    # -- structure ---------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self.raw)

    def check(self) -> list:
        """Return layout problems, including any dtype-pattern mismatch."""
        problems = check_layout(self.header, self.records)
        if len(self.names) != len(self.records):
            problems.append("name/record count mismatch")
            return problems
        for name, r in zip(self.names, self.records):
            expect = self._types[name]
            if r["dtype"] != expect:
                problems.append(f"{name}: dtype {DTYPE_NAMES[r['dtype']]} != {DTYPE_NAMES[expect]}")
        return problems

    # -- access ------------------------------------------------------------

    def record(self, name: str) -> dict:
        return self._by_name[name]

    def blob(self, name: str) -> bytes:
        r = self.record(name)
        return self.raw[r["offset"]:r["offset"] + r["nbytes"]]

    def f32(self, name: str) -> np.ndarray:
        """Return the tensor as float32 (CQ tensors are dequantised)."""
        r = self.record(name)
        blob = self.blob(name)
        if r["dtype"] == FP16:
            return np.frombuffer(blob, np.float16, r["nbytes"] // 2).astype(np.float32).reshape(r["shape"])
        if r["dtype"] == FP32:
            return np.frombuffer(blob, np.float32, r["nbytes"] // 4).reshape(r["shape"])
        if r["dtype"] == CQ:
            out, in_dim = r["shape"]
            in_pad, row_bytes, norms = row_layout(in_dim, r["bits"], r["group"])
            start = (1 << r['bits']) - 4  # 4, 8 and 16 consecutive centroids
            cb = self.codebooks[start:start + (1 << r['bits'])]
            return cq_unpack_matrix(blob[:out * row_bytes], blob[out * row_bytes:],
                                    r["shape"], r["bits"], r["group"], cb=cb)
        raise ValueError(f"{name} is RAW; use .blob()")

    def cq_indices(self, name: str):
        """Return ``(indices, norms)`` for a CQ tensor without dequantising."""
        r = self.record(name)
        if r["dtype"] != CQ:
            raise ValueError(f"{name} is not CQ")
        out, in_dim = r["shape"]
        in_pad, row_bytes, norms = row_layout(in_dim, r["bits"], r["group"])
        blob = self.blob(name)
        packed = np.frombuffer(blob, np.uint8, out * row_bytes).reshape(out, row_bytes)
        idx = unpack_lsb(packed, r["bits"], in_pad)
        nrm = np.frombuffer(blob[out * row_bytes:], np.float16,
                            out * norms).reshape(out, norms)
        return idx, nrm

    def summary(self) -> str:
        cfg = self.config
        return (f"{os.path.basename(self.path)}: {self.size / 1e6:.2f} MB, "
                f"{cfg.num_layers} layers, d_model={cfg.d_model}, vocab={cfg.vocab_size}, "
                f"heads={self.head_codes}, tensors={len(self.records)}")

    def as_tensor(self, name: str) -> CactTensor:
        """Return the tensor verbatim (no dequantisation), for reslicing."""
        r = self.record(name)
        return CactTensor(name, r["dtype"], r["shape"], self.blob(name),
                          r["group"], r["bits"])


class CactArchive(_NamedArchive):
    """Read-only view of a Needle 3 archive with positional names attached."""

    family = 'needle3'

    def _extension_types(self):
        names = tensor_names(self.config, self.head_codes, has_tokenizer=False)
        for name in names[len(self._types):]:
            yield name, CQ if name.endswith(('.probes', '.query', '.proj')) else FP16


class WhistleArchive(_NamedArchive):
    """Audio v1 weights: shared decoder, cross attention, encoder, frontend and BPE."""

    family = 'whistle'

    def _extension_types(self):
        for name, dtype, _ in _whistle_layout(self.config, self.manifest):
            yield name, dtype


class MirageArchive(_NamedArchive):
    """Vision weights, including the mask and OCR records retained on export."""

    family = 'mirage'

    def _extension_types(self):
        for name, dtype, _ in _mirage_layout(self.config, self.manifest):
            yield name, dtype


# --------------------------------------------------------------------------
# Ladder slicing
# --------------------------------------------------------------------------


def ladder_order(num_layers: int) -> tuple:
    """Endpoint-preserving bisection order, as the reference defines it.

    Start with the two endpoint blocks, then repeatedly insert the midpoint of
    the largest remaining gap, breaking ties toward the left.  For 20 layers
    this is ``0,19,9,14,4,6,11,16,2,7,12,17,1,3,5,8,10,13,15,18``.
    """
    if num_layers < 1:
        raise ValueError("models require at least one layer")
    if num_layers == 1:
        return (0,)
    selected = [0, num_layers - 1]
    order = list(selected)
    while len(order) < num_layers:
        selected.sort()
        best = None
        for left, right in zip(selected, selected[1:]):
            if right - left <= 1:
                continue
            key = (right - left, -left)
            if best is None or key > best[0]:
                best = (key, left, right)
        candidate = (best[1] + best[2]) // 2
        selected.append(candidate)
        order.append(candidate)
    return tuple(order)


def ladder_layer_indices(num_layers: int, depth: int) -> tuple:
    """The stable, nested original-layer indices a depth rung keeps, ascending."""
    if not 2 <= depth <= num_layers:
        raise ValueError(f"ladder depth must be in [2, {num_layers}], got {depth}")
    return tuple(sorted(ladder_order(num_layers)[:depth]))


def _slice_rows(t: CactTensor, rows, rec: dict) -> CactTensor:
    """Take whole logical rows out of a 2-D tensor blob.

    The container stores a CQ tensor as ``packed_indices || fp16_norms``, so the
    two regions are *not* interleaved per row: each must be sliced with its own
    stride and the results concatenated.  Copying ``row_bytes`` contiguous bytes
    per row instead interleaves index and norm bytes and silently corrupts every
    sliced row -- only the depth-20 identity slice hides it.
    """
    in_dim = int(rec["shape"][1])
    if rec["dtype"] == CQ:
        in_pad, packed_row, norms = row_layout(in_dim, rec["bits"], rec["group"])
        packed = b"".join(t.blob[r * packed_row:(r + 1) * packed_row] for r in rows)
        base = t.shape[0] * packed_row          # norms begin after all packed rows
        step = norms * 2
        norm = b"".join(t.blob[base + r * step:base + (r + 1) * step] for r in rows)
        blob = packed + norm
    else:
        step = in_dim * 2                        # FP16 in practice
        blob = b"".join(t.blob[r * step:(r + 1) * step] for r in rows)
    return CactTensor(t.name, t.dtype, (len(rows),) + tuple(t.shape[1:]),
                      blob, t.group, t.bits)


def _cq_row_bytes(rec: dict) -> int:
    out, in_dim = rec["shape"]
    in_pad, packed_row, norms = row_layout(in_dim, rec["bits"], rec["group"])
    return packed_row + norms * 2


def slice_archive(src_path: str, depth: int, dst_path: str) -> dict:
    """Write a shorter archive containing only the blocks a ladder rung keeps.

    This is the offline form of the ladder: the header's ``num_layers``,
    global-attention mask and engram sites are remapped, the mHC per-layer
    tensors and the probe-head rows are subsampled, and the surviving engram
    sites are renumbered.  A runtime that reads the header therefore needs no
    ladder logic at all.
    """
    src = CactArchive(src_path)
    problems = src.check()
    if problems:
        raise ValueError(problems[0])
    cfg = src.config
    keep = ladder_layer_indices(cfg.num_layers, depth)
    remap = {layer: i for i, layer in enumerate(keep)}
    lanes = cfg.mhc_lanes

    new_global = tuple(sorted(remap[l] for l in cfg.global_layers if l in remap))
    new_sites = tuple(remap[l] for l in cfg.engram_sites if l in remap)
    new_cfg = dataclasses.replace(cfg, num_layers=depth, out_vocab=src.header['out_vocab'],
                                 global_layers=new_global,
                                 engram_sites=new_sites)

    tensors = [src.as_tensor("embedding")]
    for new_layer, layer in enumerate(keep):
        prefix = f"layer{layer:02d}."
        for name in (key for key in src.names if key.startswith(prefix)):
            t = src.as_tensor(name)
            t.name = f"layer{new_layer:02d}." + name[len(prefix):]
            tensors.append(t)

    # mHC: per-layer rows/entries subsampled, phi sliced on its leading axis.
    for name in ("mhc_a_pre", "mhc_a_post", "mhc_a_res"):
        arr = src.f32(name)[list(keep)]
        tensors.append(fp16_tensor(name, arr))
    for name in ("mhc_b_pre", "mhc_b_post"):
        arr = src.f32(name)[list(keep)]
        tensors.append(fp16_tensor(name, arr))
    tensors.append(fp16_tensor("mhc_b_res", src.f32("mhc_b_res")[list(keep)]))
    for name, per_layer_rows in (("mhc_phi_pre", lanes), ("mhc_phi_post", lanes),
                                 ("mhc_phi_res", lanes * lanes)):
        rows = [layer * per_layer_rows + j for layer in keep for j in range(per_layer_rows)]
        tensors.append(_slice_rows(src.as_tensor(name), rows,
                                   src.record(name)))

    tensors.append(src.as_tensor("hada_p1"))
    tensors.append(src.as_tensor("hada_p2"))

    # Surviving engram sites are renumbered in site order; a site whose layer was
    # dropped disappears entirely, which is exactly the ladder rule.
    for new_site, old_site in enumerate(
            i for i, layer in enumerate(cfg.engram_sites) if layer in remap):
        for suffix in ("tables", "key_proj", "value_proj", "taps"):
            t = src.as_tensor(f"engram{old_site}.{suffix}")
            t.name = f"engram{new_site}.{suffix}"
            tensors.append(t)

    tensors.append(src.as_tensor("final_norm"))
    if src.head_codes:
        tensors.append(src.as_tensor("heads.manifest"))

    # Probe heads keep the embedding row plus the row of every *original*
    # surviving layer, i.e. rows (0, *(layer + 1 for layer in selected)) —
    # matching ladder_slice.  Using the remapped index here would silently feed
    # the head hidden states from the wrong layers.
    head_rows = [0] + [layer + 1 for layer in keep]
    for code in src.head_codes:
        key = HEAD_CODES[int(code)]
        for suffix in ("probes", "gain", "query", "row_bias", "proj", "bias"):
            name = f"{key}.{suffix}"
            rec = src.record(name)
            if suffix in ("probes", "gain"):
                per_row = rec["shape"][0] // (cfg.num_layers + 1)
                rows = [r * per_row + j for r in head_rows for j in range(per_row)]
                if rec["dtype"] == CQ:
                    tensors.append(_slice_rows(src.as_tensor(name), rows, rec))
                else:
                    arr = src.f32(name).reshape(cfg.num_layers + 1, per_row,
                                                *rec["shape"][1:])[head_rows]
                    # Collapse the per-layer multiplicity back out: without this a
                    # (l1, 1, 4) reshape leaks an extra singleton axis into e.g.
                    # confidence_head.gain and the rung will not load.
                    arr = arr.reshape(-1, *rec["shape"][1:])
                    tensors.append(fp16_tensor(name, arr))
            elif suffix == "row_bias":
                arr = src.f32(name)[:, head_rows]
                tensors.append(fp16_tensor(name, arr))
            else:
                tensors.append(src.as_tensor(name))

    tokenizer = src.blob("tokenizer")
    info = write_cact(dst_path, new_cfg, tensors, tokenizer=tokenizer,
                      codebooks=src.codebooks)
    info.update({"depth": depth, "kept_layers": keep,
                 "global_layers": new_global, "engram_sites": new_sites})
    return info
