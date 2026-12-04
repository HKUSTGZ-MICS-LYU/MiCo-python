"""Model -> ``.cact`` bridge for the MiCo Needle 3 port.

This is the inverse of :meth:`models.Needle.SimpleAttentionNetwork.from_archive`:
it takes a PyTorch Needle 3 model (plain, or one whose projections
:func:`MiCoUtils.replace_quantize_layers` swapped for ``BitLinear``) and writes a
``.cact`` container the bare-metal C runtime and the reference engine both read.
It is the step that lets a MiCo-searched per-layer bitwidth scheme be written
back into the shipped format.

The archive/model relationship is *not* re-derived here.  It comes from
:func:`models.Needle.archive_tensor_map`, the same ordered description the
loader consumes, so the two directions cannot drift apart.

Two properties are deliberate and load-bearing:

* **The CQ encoder is the exact left inverse of** ``MiCoCQ.cq_dequantize``.  A
  Cactus-Quants group stores ``(indices, norm)`` and reconstructs
  ``(codebook[idx] * norm) @ H``.  Re-running plain ``cq_split`` on that
  reconstruction recovers every index but recomputes
  ``norm' = norm * ||codebook[idx]||``, because the reconstructed rotation is
  the centroid vector rather than the original unit vector.  Exporting the raw
  recomputed norm therefore drift *every* group norm and makes a container round
  trip lossy.  Projecting the recovered rotation back onto the selected
  centroids recovers the stored norm exactly, so ``export -> from_archive ->
  export`` is a bit-exact fixed point at every width.
* **Every position must be accounted for.**  A ``.cact`` directory is positional
  and nameless, so a dropped tensor is invisible.  Export therefore asserts that
  the emitted name sequence equals :func:`MiCoCact.tensor_names` and that every
  model parameter is referenced by the map.

Usage::

    python MiCoNeedleGen.py --archive data/needle/needle3.cact --out /tmp/rt.cact --bits from-archive
    python MiCoNeedleGen.py --archive data/needle/needle3.cact --out /tmp/l2.cact --depth 2
    python MiCoNeedleGen.py --archive data/needle/needle3.cact --out /tmp/mixed.cact --bits 4 --engram-bits 2
    python MiCoNeedleGen.py --archive data/needle/needle3.cact --report
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from MiCoCQ import (
    CQ_BITS,
    CQ_GROUP_SIZE,
    codebook,
    codebooks_blob,
    cq_dequantize,
    cq_split,
    hadamard,
    pack_lsb,
    row_layout,
)
from MiCoCact import (
    CQ,
    DTYPE_NAMES,
    CactArchive,
    CactConfig,
    CactTensor,
    fp16_tensor,
    fp32_tensor,
    ladder_layer_indices,
    tensor_names,
    write_cact,
)
from models.Needle import (
    ENGRAM_CONV_TAPS,
    ArchiveTensorMap,
    SimpleAttentionNetwork,
    archive_tensor_kind,
    archive_tensor_map,
    engram_geometry,
)

__all__ = [
    "cq_encode",
    "cq_tensor_inverse",
    "export_cact",
    "cq_size_report",
    "cact_config_from_model",
    "archive_bit_map",
    "main",
]

#: size-accounting buckets, in report order
ARCHIVE_KINDS = ("attention", "hadamard", "mhc", "engram", "embedding", "head", "other")

#: model buffers that carry runtime-derived state rather than archive values
_RUNTIME_BUFFERS = frozenset({"rope_cos", "rope_sin", "site_flags", "global_flags"})


# --------------------------------------------------------------------------
# Model tensor access
# --------------------------------------------------------------------------


class _ModelTensors:
    """Name -> tensor view over a model's parameters and buffers."""

    def __init__(self, model):
        self._d: Dict[str, object] = dict(model.named_buffers())
        self._d.update(dict(model.named_parameters()))

    def __contains__(self, name: str) -> bool:
        return name in self._d

    def __getitem__(self, name: str):
        if name not in self._d:
            raise KeyError(
                f"archive map references model tensor {name!r}, which the model "
                f"does not have; the model and the archive layout disagree")
        return self._d[name]

    @property
    def names(self) -> set:
        return set(self._d)


def _as_f32(t) -> np.ndarray:
    a = t.detach().cpu().numpy()
    return a.astype(np.float32, copy=False) if a.dtype != np.float32 else a


def _module_bits(model, module_name: str) -> Optional[int]:
    """The CQ width a (possibly quantised) submodule carries, if any."""
    try:
        mod = model.get_submodule(module_name)
    except AttributeError:
        return None
    if getattr(mod, "cq", False) and getattr(mod, "codebook_bits", None):
        return int(mod.codebook_bits)
    return None


class _BitPolicy:
    """Resolve the Cactus-Quants width of every archive matrix.

    Precedence, highest first:

    1. ``per_tensor_bits[archive_name]`` / ``[source_name]`` / ``[block_index]``,
       or a callable ``fn(archive_name, block) -> width | None`` (``block`` is
       ``None`` for global records);
    2. the global ``bits``;
    3. the module's own ``codebook_bits`` (a ``BitLinear`` produced by
       ``set_qscheme(cq=True, ...)``);
    4. the model's ``cq_bits`` entry recorded by ``from_archive``;
    5. the reference default for that record (4 for embedding / mHC phi / probe
       heads, 2 for the projections and engram tables).
    """

    def __init__(self, model, bits, per_tensor_bits):
        self.model = model
        self.bits = bits
        self.map = per_tensor_bits
        self._callable = per_tensor_bits if callable(per_tensor_bits) else None
        self._nargs = None
        if self._callable is not None:
            try:
                params = inspect.signature(self._callable).parameters.values()
                self._nargs = len([
                    p for p in params
                    if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
            except (TypeError, ValueError):
                self._nargs = 2

    def _width(self, value, name: str) -> int:
        width = int(value)
        if width not in CQ_BITS:
            raise ValueError(
                f"{name}: CQ width {width} is not one of {CQ_BITS}")
        return width

    def _from_callable(self, name, block):
        if self._callable is None:
            return None
        value = (self._callable(name, block) if (self._nargs or 2) >= 2
                 else self._callable(name))
        return None if value is None else value

    def resolve(self, entry: ArchiveTensorMap, out_name: str, src_name: str,
                block: Optional[int], module: str) -> int:
        if entry.dtype != "cq":
            return 0
        if self._callable is not None:
            value = self._from_callable(out_name, block)
            if value is None and src_name != out_name:
                value = self._from_callable(src_name, block)
            if value is not None:
                return self._width(value, out_name)
        elif self.map:
            for key in (out_name, src_name, block):
                if key in self.map:
                    return self._width(self.map[key], out_name)
        if self.bits is not None:
            return self._width(self.bits, out_name)
        if module:
            width = _module_bits(self.model, module)
            if width is not None:
                return self._width(width, out_name)
            recorded = self.model.cq_bits.get(module)
            if recorded:
                return self._width(recorded, out_name)
        return self._width(entry.default_bits or self.model.default_cq_bits, out_name)


# --------------------------------------------------------------------------
# CQ encoding: an exact inverse of MiCoCQ.cq_dequantize
# --------------------------------------------------------------------------


def _encode_once(w: np.ndarray, bits: int, group: int):
    """One pass of the norm-preserving CQ split (see :func:`cq_encode`)."""
    idx, _ = cq_split(w, bits, group)
    out, in_dim = w.shape
    pad = (-in_dim) % group
    wp = np.pad(w, ((0, 0), (0, pad))) if pad else w
    in_pad = wp.shape[1]
    rot = wp.reshape(out, in_pad // group, group) @ hadamard(group)
    cb = codebook(bits, group)
    c = cb[np.asarray(idx, dtype=np.int64)].reshape(rot.shape)
    num = (rot * c).sum(-1)
    den = (c * c).sum(-1)
    norms = (num / np.maximum(den, 1e-30)).astype(np.float16)
    return idx, norms


def cq_encode(w: np.ndarray, bits: int, group: int = CQ_GROUP_SIZE):
    """Return ``(indices, fp16 norms)`` whose dequantisation is a fixed point.

    This differs from :func:`MiCoCQ.cq_split` in two ways, both needed so that
    ``export -> from_archive -> export`` is bit-exact:

    * the stored norm is recovered by projecting the reconstructed rotation onto
      the selected centroids, ``norm = <rot, cb[idx]> / <cb[idx], cb[idx]>``.
      ``cq_split`` would return ``norm * ||cb[idx]||`` instead, so writing its
      raw value scales every group by ``||cb[idx]||`` on the way back in;
    * the result is iterated to a fixed point of ``encode . dequantise``.  The
      centroid projection alone leaves almost every group stable, but float32
      error in ``(cb[idx] * norm) @ H @ H`` can move a component across a
      Lloyd-Max decision boundary for a handful of groups; iterating removes
      that last non-idempotence rather than hiding it behind "close enough".
    """
    w = np.asarray(w, dtype=np.float32)
    if w.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got shape {w.shape}")
    bits = int(bits)
    if bits not in CQ_BITS:
        raise ValueError(f"CQ bits must be one of {CQ_BITS}, got {bits}")
    idx, norms = _encode_once(w, bits, group)
    for _ in range(3):
        redo = cq_dequantize(idx, norms, w.shape[1], bits, group)
        idx2, norms2 = _encode_once(redo, bits, group)
        if (np.array_equal(idx2, idx)
                and np.array_equal(norms2.view(np.uint16), norms.view(np.uint16))):
            return idx, norms
        idx, norms = idx2, norms2
    raise RuntimeError(
        "CQ encode did not reach a dequantise/encode fixed point; refusing to "
        "write an archive that cannot be round-tripped byte for byte")


def cq_tensor_inverse(name: str, w: np.ndarray, bits: int,
                      group: int = CQ_GROUP_SIZE) -> CactTensor:
    """Build a CQ container tensor whose dequantisation is a fixed point."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    idx, norms = cq_encode(w, bits, group)
    blob = pack_lsb(idx, bits).tobytes() + norms.tobytes()
    return CactTensor(name, CQ, tuple(int(x) for x in w.shape), blob, group, int(bits))


# --------------------------------------------------------------------------
# Config and depth selection
# --------------------------------------------------------------------------


def cact_config_from_model(model, *, num_layers: Optional[int] = None,
                           global_layers=None, engram_sites=None) -> CactConfig:
    """Container geometry of a model, optionally remapped for a ladder rung."""
    cfg = model.config
    orders, heads, sub_dim = engram_geometry(cfg)
    conv_taps = ENGRAM_CONV_TAPS
    conv_dilation = max(orders)
    if len(model.engrams):
        conv_taps = int(getattr(model.engrams[0], "conv_taps", conv_taps))
        conv_dilation = int(getattr(model.engrams[0], "conv_dilation", conv_dilation))
    return CactConfig(
        vocab_size=cfg.vocab_size,
        out_vocab=cfg.out_vocab,
        d_model=cfg.d_model,
        num_heads=cfg.num_heads,
        num_kv_heads=cfg.num_kv_heads,
        num_layers=cfg.num_layers if num_layers is None else int(num_layers),
        qk_head_dim=cfg.qk_head_dim,
        v_head_dim=cfg.v_head_dim,
        max_seq_len=cfg.max_seq_len,
        hada_n=cfg.hada_n,
        mhc_lanes=cfg.mhc_lanes,
        sliding_window=cfg.sliding_window,
        global_layers=tuple(cfg.global_layers if global_layers is None else global_layers),
        qkv_conv_taps=cfg.qkv_conv_taps,
        engram_slots=cfg.engram_slots,
        engram_sub_dim=sub_dim,
        num_engram_tables=len(orders) * heads,
        engram_conv_taps=conv_taps,
        engram_conv_dilation=conv_dilation,
        engram_seed_heads=cfg.engram_seed_heads,
        engram_orders=tuple(orders),
        engram_sites=tuple(cfg.engram_layers if engram_sites is None else engram_sites),
        rope_theta=cfg.rope_theta,
        kv_bits=cfg.kv_bits,
        kv_window=cfg.kv_window,
        num_tensors=0,
        cb_len=len(codebooks_blob()),
    )


def _select_layers(model, depth: Optional[int]):
    """``(keep, head_rows, site_map, global_layers, engram_sites)`` for a rung.

    ``keep`` are the model block indices a rung retains, ``head_rows`` the probe
    rows they own (row ``0`` is the embedding, row ``layer + 1`` the output of
    that *original* block, exactly as :func:`MiCoCact.slice_archive`), and
    ``site_map`` the surviving engram ordinals.  The remapping of the global
    mask and engram sites matches ``slice_archive`` so a rung exported from the
    model is the same file the container slicer writes.
    """
    cfg = model.config
    n = len(model.layers)
    if n != cfg.num_layers:
        raise ValueError(
            f"model has {n} blocks but its config says {cfg.num_layers}")
    if depth is None or depth == n:
        return (list(range(n)), list(range(n + 1)), list(range(len(model.engrams))),
                tuple(cfg.global_layers), tuple(cfg.engram_layers))
    keep = list(ladder_layer_indices(n, depth))
    remap = {layer: i for i, layer in enumerate(keep)}
    new_global = tuple(sorted(remap[l] for l in cfg.global_layers if l in remap))
    new_sites = tuple(remap[l] for l in cfg.engram_layers if l in remap)
    site_map = [i for i, l in enumerate(cfg.engram_layers) if l in remap]
    head_rows = [0] + [layer + 1 for layer in keep]
    return keep, head_rows, site_map, new_global, new_sites


# --------------------------------------------------------------------------
# Placement: one archive record -> model tensor(s)
# --------------------------------------------------------------------------


@dataclasses.dataclass
class _Placement:
    entry: ArchiveTensorMap
    name: str                       # archive name in the file being written
    source: str                     # archive name in the source (for policy keys)
    block: Optional[int]
    width: int
    model_names: Tuple[str, ...]
    head_rows: Tuple[int, ...]
    kind: str


def _placements(model, keep, head_rows, site_map, bits, per_tensor_bits) -> List[_Placement]:
    """Ordered archive records to write, with the model tensors each needs.

    The positional contract interleaves: ``embedding``, then *every* per-block
    record for block 0, then every record for block 1, and so on.  So the
    per-block entries of :func:`archive_tensor_map` are emitted layer-major here
    even though the description lists them one table entry at a time.
    """
    policy = _BitPolicy(model, bits, per_tensor_bits)
    head_rows = tuple(int(r) for r in head_rows)
    entries = archive_tensor_map(model.config)
    out: List[_Placement] = []

    def add_one(entry: ArchiveTensorMap) -> None:
        if entry.op == "raw":
            return  # appended by write_cact from the tokenizer blob
        # A stacked record (mHC) aggregates the model tensors of the kept blocks.
        names = tuple(entry.parameter.format(i=sel) for sel in keep) \
            if entry.expand == "stack" else (entry.parameter,)
        module = entry.cq_module.format(i=keep[0], s=None) if entry.cq_module else ""
        out.append(_Placement(
            entry, entry.archive, entry.archive, None,
            policy.resolve(entry, entry.archive, entry.archive, None, module),
            names, head_rows, entry.kind))

    # Contiguous runs of per-block / per-site records are emitted inner-major:
    # all record types of block 0, then all of block 1, ... (site likewise).
    # The model index of a kept block is its *original* index ``sel`` (that is
    # the index ``from_archive`` used), while the archive name is its position
    # ``k`` in the rung.
    i, n = 0, len(entries)
    while i < n:
        entry = entries[i]
        if entry.expand == "layer":
            j = i
            while j < n and entries[j].expand == "layer":
                j += 1
            for k, sel in enumerate(keep):
                for e in entries[i:j]:
                    out_name = e.archive.format(layer=k)
                    src_name = e.archive.format(layer=sel)
                    module = e.cq_module.format(i=sel, s=None) if e.cq_module else ""
                    out.append(_Placement(
                        e, out_name, src_name, k,
                        policy.resolve(e, out_name, src_name, k, module),
                        (e.parameter.format(i=sel),), head_rows, e.kind))
            i = j
        elif entry.expand == "site":
            j = i
            while j < n and entries[j].expand == "site":
                j += 1
            for s, asite in enumerate(site_map):
                for e in entries[i:j]:
                    out_name = e.archive.format(site=s)
                    src_name = e.archive.format(site=asite)
                    module = e.cq_module.format(i=None, s=asite) if e.cq_module else ""
                    out.append(_Placement(
                        e, out_name, src_name, s,
                        policy.resolve(e, out_name, src_name, s, module),
                        (e.parameter.format(s=asite),), head_rows, e.kind))
            i = j
        else:
            add_one(entry)
            i += 1
    return out


def _placement_shape(mt: _ModelTensors, p: _Placement) -> Tuple[int, ...]:
    op = p.entry.op
    v0 = mt[p.model_names[0]]
    shape = tuple(int(s) for s in v0.shape)
    if op in ("direct", "hada", "manifest"):
        return shape
    if op == "mhc_a":
        return (len(p.model_names),)
    if op == "mhc_b":
        return (len(p.model_names),) + shape
    if op == "mhc_phi":
        return (len(p.model_names) * shape[0],) + shape[1:]
    if op == "engram_tables":
        return (int(np.prod(shape[:-1])), shape[-1])
    if op == "head_probes":
        return (len(p.head_rows) * shape[1], shape[2])
    if op == "head_gain":
        return (len(p.head_rows),) + shape[1:]
    if op == "head_row_bias":
        return (shape[0], len(p.head_rows)) + shape[2:]
    raise ValueError(f"unknown archive map op {op!r}")


def _placement_array(mt: _ModelTensors, p: _Placement) -> np.ndarray:
    op = p.entry.op
    if op in ("direct", "manifest"):
        return _as_f32(mt[p.model_names[0]])
    if op == "hada":
        return np.rint(_as_f32(mt[p.model_names[0]])).astype(np.float32)
    if op == "mhc_a":
        return np.concatenate(
            [_as_f32(mt[n]).reshape(1) for n in p.model_names]).astype(np.float32)
    if op == "mhc_b":
        return np.stack([_as_f32(mt[n]) for n in p.model_names]).astype(np.float32)
    if op == "mhc_phi":
        return np.concatenate(
            [_as_f32(mt[n]) for n in p.model_names], axis=0).astype(np.float32)
    if op == "engram_tables":
        v = _as_f32(mt[p.model_names[0]])
        return v.reshape(-1, v.shape[-1])
    if op == "head_probes":
        v = _as_f32(mt[p.model_names[0]])
        return v[list(p.head_rows)].reshape(-1, v.shape[2])
    if op == "head_gain":
        return _as_f32(mt[p.model_names[0]])[list(p.head_rows)]
    if op == "head_row_bias":
        return _as_f32(mt[p.model_names[0]])[:, list(p.head_rows)]
    raise ValueError(f"unknown archive map op {op!r}")


def _placement_nbytes(p: _Placement, shape: Sequence[int]) -> int:
    """The container's own size formula for one record's blob."""
    if p.entry.dtype == "cq":
        out, in_dim = int(shape[0]), int(shape[1])
        in_pad, row_bytes, norms = row_layout(in_dim, p.width, CQ_GROUP_SIZE)
        return out * row_bytes + out * norms * 2
    if p.entry.dtype == "fp16":
        return int(np.prod(shape)) * 2
    if p.entry.dtype == "fp32":
        return int(np.prod(shape)) * 4
    raise ValueError(f"no size formula for dtype {p.entry.dtype!r}")


def _emit_tensor(p: _Placement, arr: np.ndarray) -> CactTensor:
    if p.entry.dtype == "cq":
        return cq_tensor_inverse(p.name, arr, p.width, CQ_GROUP_SIZE)
    if p.entry.dtype == "fp16":
        return fp16_tensor(p.name, arr)
    if p.entry.dtype == "fp32":
        return fp32_tensor(p.name, arr)
    raise ValueError(f"cannot emit dtype {p.entry.dtype!r}")


# --------------------------------------------------------------------------
# Size report
# --------------------------------------------------------------------------


def _blank_kind_rows() -> dict:
    return {kind: {"bytes": 0, "tensors": 0, "by_width": {}}
            for kind in ARCHIVE_KINDS}


def cq_size_report(model, bits=None, per_tensor_bits=None) -> dict:
    """Exact byte totals of the archive :func:`export_cact` would write.

    Uses the container's formula directly (a CQ row is
    ``out * (in_pad * bits / 8) + out * (in_pad / group) * 2``, an FP16 tensor
    ``numel * 2``, an FP32 tensor ``numel * 4``) without materialising a blob, so
    a search can call it in its inner loop.  The total excludes the RAW tokenizer
    blob, which is not part of the model.
    """
    keep, head_rows, site_map, _, _ = _select_layers(model, None)
    mt = _ModelTensors(model)
    by_kind = _blank_kind_rows()
    by_width: Dict[str, int] = {}
    by_dtype = {name: 0 for name in DTYPE_NAMES.values()}
    total = 0
    count = 0
    for p in _placements(model, keep, head_rows, site_map, bits, per_tensor_bits):
        shape = _placement_shape(mt, p)
        nbytes = _placement_nbytes(p, shape)
        total += nbytes
        count += 1
        width_key = str(p.width) if p.entry.dtype == "cq" else p.entry.dtype
        by_width[width_key] = by_width.get(width_key, 0) + nbytes
        by_dtype[p.entry.dtype] += nbytes
        row = by_kind[p.kind]
        row["bytes"] += nbytes
        row["tensors"] += 1
        row["by_width"][width_key] = row["by_width"].get(width_key, 0) + nbytes
    return {
        "total_bytes": int(total),
        "tensor_bytes": int(total),
        "tensors": int(count),
        "by_kind": by_kind,
        "by_width": by_width,
        "by_dtype": by_dtype,
    }


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def _resolve_tokenizer(tokenizer, source_archive) -> Optional[bytes]:
    if tokenizer is None:
        if source_archive is None:
            return None
        src = (source_archive if isinstance(source_archive, CactArchive)
               else CactArchive(os.fspath(source_archive)))
        return src.blob("tokenizer")
    if isinstance(tokenizer, (bytes, bytearray, memoryview)):
        return bytes(tokenizer)
    with open(os.path.expanduser(os.fspath(tokenizer)), "rb") as fh:
        return fh.read()


def _assert_all_placed(model, mt: _ModelTensors, placements) -> None:
    referenced = {name for p in placements for name in p.model_names}
    params = set(dict(model.named_parameters()))
    unplaced = params - referenced
    if unplaced:
        raise ValueError(
            f"{len(unplaced)} model parameters are not represented by any archive "
            f"record: {sorted(unplaced)[:8]}")
    essential = {"hada_p1", "hada_p2", "heads_manifest"} - referenced
    if essential:
        raise ValueError(f"archive-critical buffers were not placed: {sorted(essential)}")
    buffers = set(dict(model.named_buffers()))
    runtime = {n for n in buffers
               if n in _RUNTIME_BUFFERS or n.endswith(("pre_off", "post_off"))}
    leftover = buffers - referenced - runtime
    if leftover:
        raise ValueError(
            f"{len(leftover)} model buffers are neither archived nor runtime state: "
            f"{sorted(leftover)[:8]}")


def export_cact(model, path: str, *, bits=None, per_tensor_bits=None, tokenizer=None,
                codebooks=None, depth=None, source_archive=None) -> dict:
    """Write ``model`` to a ``.cact`` archive.

    Parameters
    ----------
    bits:
        Global Cactus-Quants width (2, 3 or 4) for every quantisable matrix.
    per_tensor_bits:
        Per-matrix override for ``bits``.  A mapping keyed by archive tensor name
        (output or source), by block index (for a rung, the emitted block's
        index; for a full export that is the model block), or a callable
        ``fn(archive_name, block) -> width | None``.  This is the hook the MPQ
        search uses.
    tokenizer:
        A RAW SentencePiece blob (``bytes``) or a path to ``tokenizer.model``.
        When ``None`` the blob is copied from ``source_archive``.
    codebooks:
        The 28-float codebook region; defaults to the shipped codebooks.
    depth:
        When set to fewer blocks than the model holds, emit only that ladder
        rung, remapping ``num_layers``, the global-attention mask, the engram
        sites and the probe-head rows exactly as :func:`MiCoCact.slice_archive`.
    source_archive:
        A ``.cact`` path (or :class:`MiCoCact.CactArchive`) used for the tokenizer
        and codebooks when those are not given explicitly.

    Returns a dict with ``path``, ``bytes`` (whole file), ``tensors`` (record
    count) and the per-dtype / per-kind byte breakdown.
    """
    if depth is not None:
        keep, head_rows, site_map, new_global, new_sites = _select_layers(model, depth)
    else:
        keep, head_rows, site_map, new_global, new_sites = _select_layers(model, None)

    out_cfg = cact_config_from_model(model, num_layers=len(keep),
                                     global_layers=new_global, engram_sites=new_sites)
    tokenizer_blob = _resolve_tokenizer(tokenizer, source_archive)
    if tokenizer_blob is None:
        raise ValueError(
            "export_cact needs the RAW SentencePiece blob: pass tokenizer=<bytes|path> "
            "or source_archive=<.cact> (the shipped archive ends with that record)")

    src_archive = None
    if source_archive is not None and not isinstance(source_archive, CactArchive):
        src_archive = CactArchive(os.fspath(source_archive))
    elif isinstance(source_archive, CactArchive):
        src_archive = source_archive
    if codebooks is None and src_archive is not None:
        codebooks = src_archive.codebooks

    mt = _ModelTensors(model)
    placements = _placements(model, keep, head_rows, site_map, bits,
                             per_tensor_bits)
    if depth is None:
        _assert_all_placed(model, mt, placements)
    else:
        # A rung deliberately drops the blocks/sites it does not keep, so the
        # completeness check runs against the *full* model mapping and the rung
        # is checked by the positional name sequence below.
        full = _placements(
            model, list(range(len(model.layers))),
            list(range(len(model.layers) + 1)), list(range(len(model.engrams))),
            bits, per_tensor_bits)
        _assert_all_placed(model, mt, full)

    tensors = [_emit_tensor(p, _placement_array(mt, p)) for p in placements]

    expected = tensor_names(out_cfg, head_codes=model.config.head_codes,
                            has_tokenizer=True)
    got = [t.name for t in tensors]
    if got != expected[:-1]:
        missing = [n for n in expected[:-1] if n not in set(got)]
        extra = [n for n in got if n not in set(expected[:-1])]
        raise ValueError(
            "the emitted archive does not match the positional layout: "
            f"missing={missing[:8]} extra={extra[:8]}")
    if len(tensors) + 1 != len(expected):
        raise ValueError(
            f"archive holds {len(tensors)} model records but the layout wants "
            f"{len(expected) - 1}")

    info = write_cact(path, out_cfg, tensors, tokenizer=tokenizer_blob,
                      codebooks=codebooks)

    by_dtype = {name: 0 for name in DTYPE_NAMES.values()}
    by_kind = _blank_kind_rows()
    by_width: Dict[str, int] = {}
    tensor_bytes = 0
    for t in tensors:
        tensor_bytes += t.nbytes
        by_dtype[DTYPE_NAMES[t.dtype]] += t.nbytes
        kind = archive_tensor_kind(t.name)
        by_kind[kind]["bytes"] += t.nbytes
        by_kind[kind]["tensors"] += 1
        key = str(t.bits) if t.dtype == CQ else DTYPE_NAMES[t.dtype]
        by_width[key] = by_width.get(key, 0) + t.nbytes
        by_kind[kind]["by_width"][key] = by_kind[kind]["by_width"].get(key, 0) + t.nbytes
    by_dtype["raw"] = len(tokenizer_blob)
    by_width["raw"] = len(tokenizer_blob)

    result = {
        "path": info["path"],
        "bytes": info["bytes"],
        "tensors": info["tensors"],
        "tensor_bytes": int(tensor_bytes),
        "tokenizer_bytes": len(tokenizer_blob),
        "by_dtype": by_dtype,
        "by_kind": by_kind,
        "by_width": by_width,
        "size_report": {
            "total_bytes": int(tensor_bytes),
            "tensor_bytes": int(tensor_bytes),
            "tensors": len(tensors),
            "by_kind": by_kind,
            "by_width": {k: v for k, v in by_width.items() if k != "raw"},
            "by_dtype": dict(by_dtype, raw=0),
        },
        "depth": depth,
        "num_layers": len(keep),
        "kept_layers": tuple(keep),
        "global_layers": tuple(new_global),
        "engram_sites": tuple(new_sites),
    }
    return result


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def archive_bit_map(source: str) -> Dict[str, int]:
    """``{archive name: CQ width}`` for every CQ record of an archive."""
    archive = source if isinstance(source, CactArchive) else CactArchive(os.fspath(source))
    cq = CQ
    return {name: int(archive.record(name)["bits"])
            for name in archive.names
            if archive.record(name)["dtype"] == cq}


def _parse_bits(spec: Optional[str]) -> Tuple[Optional[int], bool]:
    if spec is None or spec == "from-archive":
        return None, spec == "from-archive"
    try:
        value = int(spec)
    except ValueError:
        raise SystemExit(f"--bits must be 2, 3, 4 or from-archive, got {spec!r}")
    if value not in CQ_BITS:
        raise SystemExit(f"--bits must be one of {CQ_BITS} or from-archive")
    return value, False


def _print_report(report: dict) -> None:
    print(f"{'kind':<11} {'bytes':>12} {'tensors':>8}  widths")
    for kind in ARCHIVE_KINDS:
        row = report["by_kind"][kind]
        widths = ", ".join(f"{k}:{v / 1e6:.3f}MB"
                           for k, v in sorted(row["by_width"].items()))
        print(f"{kind:<11} {row['bytes']:>12,} {row['tensors']:>8}  {widths}")
    print("-" * 60)
    print(f"{'total':<11} {report['total_bytes']:>12,} {report['tensors']:>8}")
    widths = ", ".join(f"{k}:{v / 1e6:.3f}MB"
                       for k, v in sorted(report["by_width"].items(), key=str))
    print(f"by width: {widths}")
    dtype = ", ".join(f"{k}:{v / 1e6:.3f}MB" for k, v in report["by_dtype"].items() if v)
    print(f"by dtype: {dtype}")
    print(f"({report['total_bytes'] / 1e6:.3f} MB over {report['tensors']} records)")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export a MiCo PyTorch Needle 3 model back into a .cact archive",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--archive", default=None,
                        help="source .cact holding the model and, by default, the "
                             "tokenizer/codebooks")
    parser.add_argument("--out", default=None, help="output .cact path")
    parser.add_argument("--bits", default="from-archive",
                        help="global CQ width (2, 3, 4) or from-archive")
    parser.add_argument("--engram-bits", type=int, default=None,
                        help="CQ width for the engram tables and projections, "
                             "overriding --bits")
    parser.add_argument("--depth", type=int, default=None,
                        help="emit only this ladder rung's blocks")
    parser.add_argument("--tokenizer", default=None,
                        help="tokenizer.model path (else copied from --archive)")
    parser.add_argument("--report", action="store_true",
                        help="print the size table without writing")
    args = parser.parse_args(argv)

    if not args.archive:
        parser.error("--archive is required")
    if not os.path.exists(args.archive):
        print(f"archive not found: {args.archive}", file=sys.stderr)
        return 1
    if not args.report and not args.out:
        parser.error("--out is required unless --report is given")

    bits, from_archive = _parse_bits(args.bits)
    per_tensor_bits = archive_bit_map(args.archive) if from_archive else None
    if args.engram_bits is not None:
        if args.engram_bits not in CQ_BITS:
            parser.error(f"--engram-bits must be one of {CQ_BITS}")
        overrides = dict(per_tensor_bits or {})
        for name in _engram_cq_names(args.archive):
            overrides[name] = int(args.engram_bits)
        per_tensor_bits = overrides

    print(f"loading {args.archive} ...")
    model = SimpleAttentionNetwork.from_archive(args.archive)
    model.eval()

    if args.report:
        report = cq_size_report(model, bits=bits, per_tensor_bits=per_tensor_bits)
        _print_report(report)
        return 0

    info = export_cact(model, args.out, bits=bits, per_tensor_bits=per_tensor_bits,
                       depth=args.depth, tokenizer=args.tokenizer,
                       source_archive=args.archive)
    print(f"wrote {info['path']} ({info['bytes'] / 1e6:.3f} MB, "
          f"{info['tensors']} records, {info['num_layers']} layers)")
    _print_report(info["size_report"])
    return 0


def _engram_cq_names(archive_path: str) -> List[str]:
    """Archive names of the engram CQ records (tables / key_proj / value_proj)."""
    archive = CactArchive(archive_path)
    suffixes = (".tables", ".key_proj", ".value_proj")
    return [name for name in archive.names
            if name.startswith("engram") and name.endswith(suffixes)]


if __name__ == "__main__":
    sys.exit(main())
