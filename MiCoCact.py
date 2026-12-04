"""Reader and writer for the Needle 3 ``.cact`` container.

The directory inside a ``.cact`` file is positional and nameless: 44 bytes per
record carrying dtype, shape, offset, size, group and bits, and nothing that
says which weight it is.  That makes perceptually plausible reads silently
wrong, so this module derives the name of every record from the fixed emission
order in ``needle/model/export.py`` and asserts the resulting dtype/shape
pattern against the archive.

Layout (little-endian throughout)::

    header     196 B = 48 x u32 + 1 x f32
    codebooks  cb_len x 4 B
    directory  num_tensors x 44 B
    blobs      64 B aligned

See ``doc/NEEDLE_PORT.md`` for the verified field table and blob formulas.
"""

from __future__ import annotations

import dataclasses
import os
import struct

import numpy as np

from MiCoCQ import (
    CQ_GROUP_SIZE,
    codebook,
    codebooks_blob,
    cq_dequantize,
    cq_pack_matrix,
    cq_unpack_matrix,
    pack_lsb,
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
        raise ValueError("Needle 2 archive (tag 0x05E12A83); this runtime reads Needle 3")
    if values[0] != CACT_TAG:
        raise ValueError(f"unexpected .cact tag 0x{values[0]:08X}")
    hdr = dict(zip(HDR_FIELDS, values))
    cb_len = hdr["cb_len"]
    hdr["codebooks"] = struct.unpack_from(f"<{cb_len}f", raw, _HDR_BYTES)
    hdr["directory_offset"] = _HDR_BYTES + cb_len * 4
    return hdr


_HDR_BYTES_MAX = _HDR_BYTES + 4096  # header plus room for the codebook region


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


def check_layout(hdr: dict, records: list) -> list:
    """Verify the invariants the C runtime relies on; return a list of problems."""
    problems = []
    pos = hdr["directory_offset"] + hdr["num_tensors"] * _REC_BYTES
    for r in records:
        expected = (pos + ALIGN - 1) & ~(ALIGN - 1)
        if r["offset"] % ALIGN:
            problems.append(f"tensor {r['index']}: offset {r['offset']} not {ALIGN}-aligned")
        if r["offset"] != expected:
            problems.append(f"tensor {r['index']}: offset {r['offset']} != {expected}")
        pos = r["offset"] + r["nbytes"]
        if r["dtype"] == CQ:
            if r["ndim"] != 2:
                problems.append(f"tensor {r['index']}: CQ ndim {r['ndim']} != 2")
                continue
            out, in_dim = r["shape"]
            in_pad, row_bytes, norms = row_layout(in_dim, r["bits"], r["group"])
            expect = out * row_bytes + out * norms * 2
            if r["nbytes"] != expect:
                problems.append(
                    f"tensor {r['index']}: CQ nbytes {r['nbytes']} != {expect} "
                    f"(shape={r['shape']} group={r['group']} bits={r['bits']})")
            if in_pad % 8:
                problems.append(f"tensor {r['index']}: in_pad {in_pad} not 8-aligned")
    return problems


# --------------------------------------------------------------------------
# Positional naming
# --------------------------------------------------------------------------


def tensor_names(config: CactConfig, head_codes=(2,), has_tokenizer: bool = True) -> list:
    """Names of every record, in the order the archive stores them.

    Derived from ``needle/model/export.py::_tensors`` and
    ``_head_tensors``; verified against the shipped 581-record archive.
    """
    names = ["embedding"]
    taps = int(config.qkv_conv_taps or 0)
    for layer in range(config.num_layers):
        p = f"layer{layer:02d}"
        names += [f"{p}.norm_in", f"{p}.q_proj", f"{p}.k_proj", f"{p}.v_proj"]
        if taps:
            names += [f"{p}.q_taps", f"{p}.k_taps", f"{p}.v_taps"]
        names += [
            f"{p}.q_norm", f"{p}.k_norm",
            f"{p}.gate_proj", f"{p}.out_proj",
            f"{p}.post_norm", f"{p}.attn_gate", f"{p}.pre_hada",
            f"{p}.d1", f"{p}.d2", f"{p}.b2", f"{p}.d3", f"{p}.d4",
            f"{p}.w1a", f"{p}.w1b", f"{p}.w2a", f"{p}.w2b", f"{p}.w3a", f"{p}.w3b",
            f"{p}.cond_v", f"{p}.cond_u",
        ]
    names += [
        "mhc_a_pre", "mhc_a_post", "mhc_a_res",
        "mhc_b_pre", "mhc_b_post", "mhc_b_res",
        "mhc_phi_pre", "mhc_phi_post", "mhc_phi_res",
        "hada_p1", "hada_p2",
    ]
    for site in range(len(config.engram_sites)):
        names += [f"engram{site}.tables", f"engram{site}.key_proj",
                  f"engram{site}.value_proj", f"engram{site}.taps"]
    names += ["final_norm", "heads.manifest"]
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
    """Write a Needle 3 archive.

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


class CactArchive:
    """Read-only view over a ``.cact`` archive with positional names attached."""

    def __init__(self, path: str):
        self.path = path
        with open(path, "rb") as fh:
            self.raw = fh.read()
        self.header = read_header(self.raw)
        self.config = CactConfig.from_header(self.header)
        self.records = read_directory(self.raw, self.header)
        self.codebooks = np.asarray(self.header["codebooks"], dtype=np.float32)

        manifest_index = self._manifest_index()
        self.head_codes = self._read_manifest(manifest_index)
        self.names = tensor_names(self.config, self.head_codes, has_tokenizer=True)
        if len(self.names) != len(self.records):
            raise ValueError(
                f"positional name map has {len(self.names)} entries but the "
                f"archive holds {len(self.records)} tensors; refusing to guess")
        self._by_name = {n: r for n, r in zip(self.names, self.records)}

    # -- structure ---------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self.raw)

    def _manifest_index(self) -> int:
        # final_norm, manifest, 6 per head, tokenizer at the very end
        n_heads = self._count_heads()
        return len(self.records) - 1 - 6 * n_heads - 1

    def _count_heads(self) -> int:
        # heads.manifest sits after final_norm; walk back from the tail.
        # records: [... final_norm, manifest, (6 * n_heads), tokenizer]
        # codes are small fp16 integers, so scan back for the vector of length 1
        # that is preceded by a (d_model,) fp16 record.
        d = self.config.d_model
        for idx in range(len(self.records) - 1, 0, -1):
            r = self.records[idx]
            if r["dtype"] == RAW:
                continue
            if r["shape"] == (d,):
                for j in range(idx + 1, len(self.records)):
                    if self.records[j]["shape"] == (1,) and self.records[j]["dtype"] == FP16:
                        remaining = len(self.records) - j - 2  # minus manifest, tokenizer
                        if remaining % 6:
                            raise ValueError("archive tail does not match head layout")
                        return remaining // 6
        raise ValueError("could not locate final_norm/heads.manifest in the archive")

    def _read_manifest(self, index: int) -> tuple:
        r = self.records[index]
        if r["dtype"] != FP16:
            raise ValueError("heads.manifest is not FP16")
        arr = np.frombuffer(self.raw, np.float16, r["nbytes"] // 2, r["offset"])
        return tuple(int(round(float(v))) for v in arr)

    def check(self) -> list:
        """Return layout problems, including any dtype-pattern mismatch."""
        problems = check_layout(self.header, self.records)
        if len(self.names) != len(self.records):
            problems.append("name/record count mismatch")
            return problems
        for name, r in zip(self.names, self.records):
            try:
                expect = self._expected_pattern(name)
            except KeyError:
                continue
            if expect is not None and r["dtype"] != expect:
                problems.append(f"{name}: dtype {DTYPE_NAMES[r['dtype']]} != {DTYPE_NAMES[expect]}")
        return problems

    def _expected_pattern(self, name: str):
        cfg = self.config
        if name == "embedding":
            return CQ
        if name in ("mhc_phi_pre", "mhc_phi_post", "mhc_phi_res"):
            return CQ
        if name.endswith((".q_proj", ".k_proj", ".v_proj", ".gate_proj", ".out_proj",
                          ".tables", ".key_proj", ".value_proj")):
            return CQ
        if name.endswith((".probes", ".query", ".proj")) and "_head." in name:
            return CQ
        if name == "tokenizer":
            return RAW
        if name in ("hada_p1", "hada_p2"):
            return FP32
        return FP16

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
            return cq_unpack_matrix(blob[:out * row_bytes], blob[out * row_bytes:],
                                    r["shape"], r["bits"], r["group"])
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
    cfg = src.config
    keep = ladder_layer_indices(cfg.num_layers, depth)
    remap = {layer: i for i, layer in enumerate(keep)}
    lanes = cfg.mhc_lanes

    new_global = tuple(sorted(remap[l] for l in cfg.global_layers if l in remap))
    new_sites = tuple(remap[l] for l in cfg.engram_sites if l in remap)
    new_cfg = dataclasses.replace(cfg, num_layers=depth,
                                 global_layers=new_global,
                                 engram_sites=new_sites)

    def block_source(layer):
        # positional names of one block, in order
        tap_n = int(cfg.qkv_conv_taps or 0)
        names = [f"layer{layer:02d}.norm_in", f"layer{layer:02d}.q_proj",
                 f"layer{layer:02d}.k_proj", f"layer{layer:02d}.v_proj"]
        if tap_n:
            names += [f"layer{layer:02d}.q_taps", f"layer{layer:02d}.k_taps",
                      f"layer{layer:02d}.v_taps"]
        names += [f"layer{layer:02d}.q_norm", f"layer{layer:02d}.k_norm",
                  f"layer{layer:02d}.gate_proj", f"layer{layer:02d}.out_proj",
                  f"layer{layer:02d}.post_norm", f"layer{layer:02d}.attn_gate",
                  f"layer{layer:02d}.pre_hada",
                  f"layer{layer:02d}.d1", f"layer{layer:02d}.d2", f"layer{layer:02d}.b2",
                  f"layer{layer:02d}.d3", f"layer{layer:02d}.d4",
                  f"layer{layer:02d}.w1a", f"layer{layer:02d}.w1b",
                  f"layer{layer:02d}.w2a", f"layer{layer:02d}.w2b",
                  f"layer{layer:02d}.w3a", f"layer{layer:02d}.w3b",
                  f"layer{layer:02d}.cond_v", f"layer{layer:02d}.cond_u"]
        return names

    def rename_block(name, layer, new_layer):
        return name.replace(f"layer{layer:02d}.", f"layer{new_layer:02d}.")

    tensors = [src.as_tensor("embedding")]
    for new_layer, layer in enumerate(keep):
        for name in block_source(layer):
            t = src.as_tensor(name)
            t.name = rename_block(name, layer, new_layer)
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
