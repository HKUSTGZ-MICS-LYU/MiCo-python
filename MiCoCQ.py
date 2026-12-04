"""Cactus Quants (CQ) — the weight quantisation used by Needle 3.

A CQ group of 128 weights along the reduction axis is

    rot  = group @ H                      H = normalised Walsh-Hadamard
    norm = ||rot||                        one fp16 per (row, group)
    unit = rot / max(norm, 1e-12)
    idx  = nearest_lloyd_max(unit, codebook[bits])

and reconstruction is ``w = (codebook[idx] * norm) @ H``.  Because ``H`` is
symmetric and orthogonal the rotation cancels against the activation side, so a
kernel can rotate the activation group with the same butterfly and then reduce
the problem to an int8 dot product against codebook centroids selected by the
packed 2- or 4-bit indices.

Everything here mirrors ``needle/model/quantize.py`` and
``needle/model/export.py`` bit for bit so that archives this module writes are
byte-compatible with archives the reference reads.  Two deliberate differences,
both recorded in ``doc/NEEDLE_PORT.md``:

* the writer supports bits 2, 3 and 4 (the published reference exporter only
  writes 4-bit),
* the ternary crumb path is not enabled, because the published unpacking maps
  crumbs onto four values and then indexes a three-entry codebook.

The numpy functions are the export/read path; the torch functions are the model
path used by :mod:`models.Needle` and :class:`MiCoQLayers.BitQLayer`.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import torch

__all__ = [
    "CQ_GROUP_SIZE",
    "CQ_BITS",
    "TERNARY_BITS",
    "TERNARY_RECORD_BITS",
    "TERNARY_CENTROIDS",
    "lloyd_max_codebook",
    "codebook",
    "hadamard",
    "nearest_index",
    "cq_split",
    "cq_dequantize",
    "cq_fake_quant",
    "cq_quantize_torch",
    "pack_lsb",
    "unpack_lsb",
    "packed_row_bytes",
    "row_layout",
    "cq_pack_matrix",
    "cq_unpack_matrix",
]

CQ_GROUP_SIZE = 128
CQ_BITS = (2, 3, 4)
TERNARY_BITS = 1.58
TERNARY_RECORD_BITS = 5
# Closed-form ternary centroids, matching needle.model.quantize._TERNARY_CB.
TERNARY_CENTROIDS = np.array([-1.2240064, 0.0, 1.2240064], dtype=np.float64)


# --------------------------------------------------------------------------
# Codebooks
# --------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def lloyd_max_codebook(bits: int, iters: int = 200, samples: int = 400_000,
                       seed: int = 0) -> np.ndarray:
    """Lloyd-Max centroids for a unit-variance Gaussian, as the reference builds them.

    Reproduces ``needle.model.quantize._lloyd_max_gaussian`` exactly, including
    the initialisation from a seeded ``RandomState.standard_normal`` sample, so
    exported codebooks match the published ones.
    """
    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    if bits == 1:
        c = math.sqrt(2.0 / math.pi)
        return np.array([-c, c], dtype=np.float64)
    levels = 1 << bits
    x = np.sort(np.random.RandomState(seed).randn(samples))
    c = x[((np.arange(levels) + 0.5) / levels * samples).astype(int)].astype(np.float64)
    for _ in range(iters):
        bnd = (c[:-1] + c[1:]) / 2.0
        idx = np.searchsorted(bnd, x)
        for k in range(levels):
            mask = idx == k
            if mask.any():
                c[k] = x[mask].mean()
    return np.sort(c)


def codebook(bits, group: int = CQ_GROUP_SIZE) -> np.ndarray:
    """The codebook as stored in a ``.cact`` file (already scaled by 1/sqrt(group)).

    The division happens in float64 before a single cast to float32, matching
    ``needle.model.quantize._cq_codebook_np`` exactly; rounding to float32 first
    would shift the stored codebook by ~1e-8 and break byte compatibility.
    """
    if bits == TERNARY_BITS or (isinstance(bits, (int, np.integer)) and bits == 1):
        centroids = TERNARY_CENTROIDS
    else:
        bits = int(bits)
        if bits not in CQ_BITS:
            raise ValueError(f"CQ bits must be one of {CQ_BITS}, got {bits}")
        centroids = lloyd_max_codebook(bits)
    return (centroids / math.sqrt(group)).astype(np.float32)


def codebooks_blob(group: int = CQ_GROUP_SIZE) -> np.ndarray:
    """The 28 floats a ``.cact`` header carries: the 2-, 3- and 4-bit codebooks."""
    return np.concatenate([codebook(b, group) for b in CQ_BITS]).astype(np.float32)


# --------------------------------------------------------------------------
# Walsh-Hadamard
# --------------------------------------------------------------------------


@functools.lru_cache(maxsize=None)
def hadamard(group: int = CQ_GROUP_SIZE) -> np.ndarray:
    """Normalised Walsh-Hadamard (Sylvester) matrix, symmetric and orthogonal."""
    if group < 1 or group & (group - 1):
        raise ValueError(f"group must be a power of two, got {group}")
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < group:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(group)).astype(np.float32)


def fwht(x: torch.Tensor, scale: bool = True) -> torch.Tensor:
    """In-place-style fast Walsh-Hadamard transform over the last dimension.

    Matches ``x @ hadamard(n)`` for a power-of-two ``n``; ``scale`` applies the
    ``1/sqrt(n)`` normalisation.  Cheaper than materialising the matrix for the
    model path.
    """
    n = x.shape[-1]
    if n & (n - 1):
        raise ValueError(f"last dimension must be a power of two, got {n}")
    h = 1
    y = x.clone()
    while h < n:
        y = y.reshape(*y.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :].clone()
        b = y[..., 1, :].clone()
        y = torch.stack((a + b, a - b), dim=-2)
        y = y.reshape(*x.shape)
        h *= 2
    if scale:
        y = y / math.sqrt(n)
    return y


# --------------------------------------------------------------------------
# Quantise / dequantise
# --------------------------------------------------------------------------


def nearest_index(x: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """Nearest codebook entry, tie-breaking left, exactly as the reference does."""
    flat = x.reshape(-1)
    pos = np.clip(np.searchsorted(cb, flat), 1, cb.shape[0] - 1)
    left, right = cb[pos - 1], cb[pos]
    idx = np.where(np.abs(flat - left) <= np.abs(flat - right), pos - 1, pos)
    return idx.reshape(x.shape).astype(np.uint8)


def row_layout(in_dim: int, bits: int, group: int = CQ_GROUP_SIZE):
    """Return ``(in_pad, packed_row_bytes, norms_per_row)`` for one CQ row."""
    in_pad = (in_dim + group - 1) // group * group
    return in_pad, packed_row_bytes(in_pad, bits, group), in_pad // group


def packed_row_bytes(in_pad: int, bits, group: int = CQ_GROUP_SIZE) -> int:
    """Bytes of packed indices for one row of ``in_pad`` padded weights."""
    if bits == TERNARY_RECORD_BITS:
        return in_pad * 2 // 8
    return in_pad * int(bits) // 8


def cq_split(w: np.ndarray, bits: int, group: int = CQ_GROUP_SIZE,
             cb: np.ndarray | None = None):
    """Return ``(indices, norms)`` for a 2-D weight matrix ``[out, in]``.

    ``indices`` has shape ``[out, in_pad]`` (uint8) and ``norms`` has shape
    ``[out, in_pad // group]`` (float16) — exactly what a ``.cact`` blob holds.
    """
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {w.shape}")
    cb = codebook(bits, group) if cb is None else np.asarray(cb, dtype=np.float32)
    h = hadamard(group)

    out, in_dim = w.shape
    pad = (-in_dim) % group
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    in_pad = wp.shape[1]
    g = wp.reshape(out, in_pad // group, group)
    rot = g @ h
    norm = np.sqrt((rot ** 2).sum(-1, keepdims=True))
    unit = rot / np.maximum(norm, 1e-12)
    idx = nearest_index(unit, cb).reshape(out, in_pad)
    return idx, norm[:, :, 0].astype(np.float16)


def cq_dequantize(indices: np.ndarray, norms: np.ndarray, in_dim: int,
                  bits: int, group: int = CQ_GROUP_SIZE,
                  cb: np.ndarray | None = None) -> np.ndarray:
    """Reconstruct a ``[out, in_dim]`` float32 matrix from indices and norms."""
    cb = codebook(bits, group) if cb is None else np.asarray(cb, dtype=np.float32)
    h = hadamard(group)
    out = indices.shape[0]
    in_pad = indices.shape[1]
    unit = cb[np.asarray(indices, dtype=np.int64)].reshape(
        out, in_pad // group, group)
    rot = unit * np.asarray(norms, dtype=np.float32).reshape(out, in_pad // group, 1)
    w = (rot @ h).reshape(out, in_pad)
    return w[:, :in_dim].astype(np.float32)


def cq_fake_quant(w: torch.Tensor, bits: int,
                  group: int = CQ_GROUP_SIZE) -> torch.Tensor:
    """Straight-through friendly CQ round trip on a ``[out, in]`` torch tensor.

    The result is detached-quantised so callers can use it directly for PTQ or
    wrap it in a straight-through estimator for QAT.
    """
    if w.dim() != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {tuple(w.shape)}")
    idx, norms = cq_split(w.detach().float().cpu().numpy(), bits, group)
    deq = cq_dequantize(idx, norms, w.shape[1], bits, group)
    return torch.from_numpy(deq).to(dtype=w.dtype, device=w.device)


def cq_quantize_torch(w: torch.Tensor, bits: int,
                      group: int = CQ_GROUP_SIZE) -> torch.Tensor:
    """Alias kept for symmetry with the C kernel names."""
    return cq_fake_quant(w, bits, group)


# --------------------------------------------------------------------------
# LSB-first bit packing
# --------------------------------------------------------------------------


def pack_lsb(idx: np.ndarray, bits: int) -> np.ndarray:
    """Pack ``[out, in_pad]`` uint8 indices, ``bits`` each.

    LSB-first inside each block of eight indices: index ``i`` of the block sits
    at bit offset ``i * bits`` of a little-endian word that is then emitted as
    ``bits`` bytes, lowest byte first.  At 2 bits this is four indices per byte;
    at 4 bits, low nibble first.
    """
    bits = int(bits)
    if bits not in CQ_BITS:
        raise ValueError(f"packing supports bits in {CQ_BITS}, got {bits}")
    idx = np.asarray(idx, dtype=np.uint64)
    out, in_pad = idx.shape
    if in_pad % 8:
        raise ValueError(f"in_pad {in_pad} must be a multiple of 8")
    g = idx.reshape(out, in_pad // 8, 8)
    word = np.zeros(g.shape[:-1], dtype=np.uint64)
    for i in range(8):
        word |= g[..., i] << (i * bits)
    packed = np.empty(word.shape + (bits,), dtype=np.uint8)
    for b in range(bits):
        packed[..., b] = (word >> (8 * b)) & 0xFF
    return packed.reshape(out, in_pad * bits // 8)


def unpack_lsb(packed: np.ndarray, bits: int, in_pad: int) -> np.ndarray:
    """Inverse of :func:`pack_lsb`."""
    bits = int(bits)
    if bits not in CQ_BITS:
        raise ValueError(f"unpacking supports bits in {CQ_BITS}, got {bits}")
    packed = np.asarray(packed, dtype=np.uint8)
    out = packed.shape[0]
    if in_pad % 8:
        raise ValueError(f"in_pad {in_pad} must be a multiple of 8")
    chunks = packed.reshape(out, in_pad // 8, bits).astype(np.uint64)
    word = np.zeros(chunks.shape[:-1], dtype=np.uint64)
    for b in range(bits):
        word |= chunks[..., b] << (8 * b)
    mask = (1 << bits) - 1
    idx = np.empty((out, in_pad // 8, 8), dtype=np.uint8)
    for i in range(8):
        idx[..., i] = (word >> (i * bits)) & mask
    return idx.reshape(out, in_pad)


def cq_pack_matrix(w: np.ndarray, bits: int,
                   group: int = CQ_GROUP_SIZE) -> tuple[bytes, tuple]:
    """Pack a ``[out, in]`` matrix into a ``.cact`` CQ blob.

    Returns ``(blob, logical_shape)`` where ``blob = packed_indices || fp16_norms``.
    """
    idx, norms = cq_split(w, bits, group)
    packed = pack_lsb(idx, bits)
    return packed.tobytes() + norms.tobytes(), tuple(int(x) for x in w.shape)


def cq_unpack_matrix(packed: bytes, norms: bytes, shape, bits: int,
                     group: int = CQ_GROUP_SIZE) -> np.ndarray:
    """Read a ``.cact`` CQ blob back into a ``[out, in]`` float32 matrix."""
    out, in_dim = int(shape[0]), int(shape[1])
    in_pad, row_bytes, norms_per_row = row_layout(in_dim, bits, group)
    idx = unpack_lsb(
        np.frombuffer(packed, dtype=np.uint8, count=out * row_bytes).reshape(out, row_bytes),
        bits, in_pad)
    nr = np.frombuffer(norms, dtype=np.float16,
                       count=out * norms_per_row).reshape(out, norms_per_row)
    return cq_dequantize(idx, nr, in_dim, bits, group)
