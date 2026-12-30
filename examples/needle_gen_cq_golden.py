#!/usr/bin/env python3
"""Emit ``project/tests/data/cq_golden.h`` for the Cactus Quants C kernels.

The default cases are deterministic synthetic matrices; no weights or network
are needed. Pass ``--archive data/needle/needle3.cact`` to also test the three
original Needle 3 matrices. Everything the C kernel must reproduce is generated
in **float32** (not float64): the rotation uses a float32 butterfly whose
operation order matches ``MiCo_fwht_f32`` exactly, so the expected ``xq`` /
``xscale`` are bit-comparable, and the float partial sums agree to float32
rounding.

Cases emitted:

  0  synthetic CQ2 ``[96, 768]``  like layer00.k_proj
  1  synthetic CQ2 ``[128, 768]`` like layer00.v_proj
  2  synthesised CQ4 ``[48, 768]`` (no [48,768] CQ4 exists in the archive)
  3  synthetic CQ4 ``[4, 768]`` like confidence_head.query (with dequantised matrix)
  4  synthesised CQ2 ``[8, 200]`` -> in_pad 256, zero-norm second group,
     partial columns (with dequantised matrix)

  5  CQ3 scalar path with cross-byte indices
  6  CQ4 ``[129, 129]`` crosses an output tile and has a non-zero tail group

Usage:  python examples/needle_gen_cq_golden.py [--archive data/needle/needle3.cact]
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import MiCoCQ  # noqa: E402
from MiCoCact import CactArchive  # noqa: E402

OUT_HEADER = os.path.join(_REPO, "project", "tests", "data", "cq_golden.h")

CQ_GROUP = MiCoCQ.CQ_GROUP_SIZE


# --------------------------------------------------------------------------
# float32 reproductions of the C primitives
# --------------------------------------------------------------------------


def fwht_f32(x: np.ndarray) -> np.ndarray:
    """Normalised FWHT with the same butterfly order as ``MiCo_fwht_f32``."""
    y = np.asarray(x, dtype=np.float32).copy()
    n = y.shape[0]
    if n & (n - 1):
        raise ValueError(f"length {n} is not a power of two")
    h = 1
    while h < n:
        y = y.reshape(-1, 2, h)
        lo = y[:, 0, :]
        hi = y[:, 1, :]
        out = np.empty_like(y)
        out[:, 0, :] = (lo + hi).astype(np.float32)
        out[:, 1, :] = (lo - hi).astype(np.float32)
        y = out.reshape(-1)
        h *= 2
    inv = np.float32(1.0) / np.float32(np.sqrt(np.float32(n)))
    return (y * inv).astype(np.float32)


def quant_i8_group_f32(x: np.ndarray, group: int):
    """Same policy as ``MiCo_quant_i8_group`` (zero absmax -> scale 0, q 0)."""
    x = np.asarray(x, dtype=np.float32)
    n = x.shape[0]
    ng = (n + group - 1) // group
    q = np.zeros(n, dtype=np.int8)
    scale = np.zeros(ng, dtype=np.float32)
    for g in range(ng):
        seg = x[g * group:(g + 1) * group]
        absmax = np.float32(np.max(np.abs(seg)))
        if absmax == np.float32(0.0):
            continue
        s = np.float32(absmax / np.float32(127.0))
        scale[g] = s
        q[g * group:(g + 1) * group] = np.clip(
            np.rint(seg / s), np.float32(-127.0), np.float32(127.0)
        ).astype(np.int8)
    return q, scale


def rotate_quant(x_logical: np.ndarray, in_pad: int, group: int):
    xr = np.zeros(in_pad, dtype=np.float32)
    xr[: x_logical.shape[0]] = x_logical
    for g in range(in_pad // group):
        xr[g * group:(g + 1) * group] = fwht_f32(xr[g * group:(g + 1) * group])
    return quant_i8_group_f32(xr, group)


def codebook_sums(xq, idx, cb, bits, group, in_pad):
    """Per-group reduction in the LUT kernel's byte order, float32."""
    out = idx.shape[0]
    ng = in_pad // group
    lanes = 8 // bits
    bpg = group // lanes
    partials = np.zeros((out, ng), dtype=np.float32)
    for g in range(ng):
        for o in range(out):
            acc = np.float32(0.0)
            for t in range(bpg):
                blk = np.float32(0.0)
                for j in range(lanes):
                    k = g * group + t * lanes + j
                    blk = np.float32(blk + np.float32(np.float32(xq[k]) * cb[idx[o, k]]))
                acc = np.float32(acc + blk)
            partials[o, g] = acc
    return partials


def generic_codebook_sums(xq, idx, cb, bits, group, in_pad):
    """Scalar (bitstream) reduction, matching the C fallback/_Ref order."""
    out = idx.shape[0]
    ng = in_pad // group
    partials = np.zeros((out, ng), dtype=np.float32)
    for g in range(ng):
        for o in range(out):
            acc = np.float32(0.0)
            for k in range(g * group, (g + 1) * group):
                acc = np.float32(acc + np.float32(np.float32(xq[k]) * cb[idx[o, k]]))
            partials[o, g] = acc
    return partials


def kernel_output(partials, norms_f32, xscale):
    """y[o] = sum_g partials[o,g] * (norm[o,g] * xscale[g]) in float32."""
    out, ng = partials.shape
    y = np.zeros(out, dtype=np.float32)
    for g in range(ng):
        term = (partials[:, g] * np.float32(norms_f32[:, g] * xscale[g])).astype(np.float32)
        y = (y + term).astype(np.float32)
    return y


# --------------------------------------------------------------------------
# Cases
# --------------------------------------------------------------------------


class Case:
    def __init__(self, label, out, in_dim, bits, group, idx, norms, x, want_wdeq=False):
        self.label = label
        self.out = int(out)
        self.in_dim = int(in_dim)
        self.bits = int(bits)
        self.group = int(group)
        self.idx = np.asarray(idx, dtype=np.uint8)
        self.norms = np.asarray(norms, dtype=np.float16)
        self.in_pad = self.idx.shape[1]
        self.row_bytes = self.in_pad * self.bits // 8
        self.ngroups = self.in_pad // self.group
        self.packed = MiCoCQ.pack_lsb(self.idx, self.bits)
        self.codebook = MiCoCQ.codebook(self.bits, self.group)
        self.x = np.asarray(x, dtype=np.float32)
        self.xq, self.xscale = rotate_quant(self.x, self.in_pad, self.group)
        if self.bits in (2, 4):
            self.partials = codebook_sums(
                self.xq, self.idx, self.codebook, self.bits, self.group, self.in_pad
            )
        else:
            # bits 3/5 go through the scalar bitstream decoder on both sides.
            self.partials = generic_codebook_sums(
                self.xq, self.idx, self.codebook, self.bits, self.group, self.in_pad
            )
        self.norms_f32 = self.norms.astype(np.float32)
        self.yq = kernel_output(self.partials, self.norms_f32, self.xscale)
        deq = MiCoCQ.cq_dequantize(self.idx, self.norms, self.in_dim, self.bits, self.group)
        self.emit_wdeq = bool(want_wdeq)
        self.wdeq = deq.astype(np.float32) if self.emit_wdeq else None
        self.ytrue = (deq.astype(np.float32) @ self.x).astype(np.float32)


def real_case(archive, name, seed, want_wdeq=False):
    rec = archive.record(name)
    out, in_dim = (int(v) for v in rec["shape"])
    bits = int(rec["bits"])
    group = int(rec["group"])
    idx, norms = archive.cq_indices(name)
    x = np.random.default_rng(seed).standard_normal(in_dim).astype(np.float32)
    return Case(name, out, in_dim, bits, group, idx, norms, x, want_wdeq=want_wdeq)


def synth_case(label, out, in_dim, bits, seed, zero_tail=0, want_wdeq=False):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((out, in_dim)).astype(np.float32)
    if zero_tail:
        w[:, in_dim - zero_tail:] = np.float32(0.0)
    idx, norms = MiCoCQ.cq_split(w, bits, CQ_GROUP)
    x = np.random.default_rng(seed + 1).standard_normal(in_dim).astype(np.float32)
    return Case(label, out, in_dim, bits, CQ_GROUP, idx, norms, x, want_wdeq=want_wdeq)


def build_cases(archive_path=None):
    cases = [
        synth_case("synth_cq2_96x768", 96, 768, 2, 9000),
        synth_case("synth_cq2_128x768", 128, 768, 2, 9001),
        synth_case("synth_cq4_48x768", 48, 768, 4, 9002),
        synth_case("synth_cq4_4x768", 4, 768, 4, 9003, want_wdeq=True),
        # Padded reduction (in=200 -> in_pad=256) and a zero-norm second group.
        synth_case("synth_cq2_8x200_padded", 8, 200, 2, 9004, zero_tail=72, want_wdeq=True),
        # 3-bit exercises the generic bitstream decoder / scalar fallback.
        synth_case("synth_cq3_4x128", 4, 128, 3, 9005, want_wdeq=True),
        synth_case("synth_cq4_129x129", 129, 129, 4, 9006, want_wdeq=True),
    ]
    if archive_path is not None:
        archive = CactArchive(archive_path)
        problems = archive.check()
        if problems:
            raise ValueError(f"invalid Needle archive: {problems}")
        cases.extend([
            real_case(archive, "layer00.k_proj", 9000),
            real_case(archive, "layer00.v_proj", 9001),
            real_case(archive, "confidence_head.query", 9003, want_wdeq=True),
        ])
    # Sanity: the float32 butterfly must agree with the reference matrix product.
    h = MiCoCQ.hadamard(128)
    probe = np.random.default_rng(7).standard_normal(128).astype(np.float32)
    assert np.allclose(fwht_f32(probe), probe @ h, atol=1e-5, rtol=1e-5)
    return cases


# --------------------------------------------------------------------------
# C emission
# --------------------------------------------------------------------------


def f32_lit(v) -> str:
    return float(np.float32(v)).hex() + "f"


def emit_bytes(name, data: bytes, per_line: int = 16) -> str:
    lines = [f"static const unsigned char {name}[] ="]
    for i in range(0, len(data), per_line):
        chunk = data[i:i + per_line]
        lines.append('    "%s"' % "".join("\\%03o" % b for b in chunk))
    lines[-1] += ";"
    return "\n".join(lines) + "\n"


def emit_u16(name, arr, per_line: int = 12) -> str:
    flat = np.asarray(arr, dtype=np.uint16).reshape(-1)
    lines = [f"static const unsigned short {name}[] = {{"]
    row = []
    for v in flat:
        row.append("0x%04Xu" % int(v))
        if len(row) == per_line:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def emit_i8(name, arr, per_line: int = 16) -> str:
    flat = np.asarray(arr, dtype=np.int8).reshape(-1)
    lines = [f"static const signed char {name}[] = {{"]
    row = []
    for v in flat:
        row.append("%d" % int(v))
        if len(row) == per_line:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def emit_f32(name, arr, per_line: int = 5) -> str:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    lines = [f"static const float {name}[] = {{"]
    row = []
    for v in flat:
        row.append(f32_lit(v))
        if len(row) == per_line:
            lines.append("    " + ", ".join(row) + ",")
            row = []
    if row:
        lines.append("    " + ", ".join(row) + ",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def render(cases) -> str:
    parts = []
    parts.append("/* Generated by examples/needle_gen_cq_golden.py -- do not edit.")
    parts.append(" *")
    parts.append(" * Float golden data is float32.  The expected rotated activation xq/xscale")
    parts.append(" * comes from a float32 butterfly with the same operation order as")
    parts.append(" * MiCo_fwht_f32, so the C xq is bit-comparable; partials and yq follow the")
    parts.append(" * LUT kernel's reduction order.  YTRUE is the float32 x @ W^T of the")
    parts.append(" * dequantised weight, i.e. before activation quantisation. */")
    parts.append("")
    parts.append("#ifndef CQ_GOLDEN_H")
    parts.append("#define CQ_GOLDEN_H")
    parts.append("")
    parts.append(f"#define CQ_GOLDEN_NUM_CASES {len(cases)}")
    parts.append("")
    for b in sorted({case.bits for case in cases}):
        parts.append(emit_f32(f"CQ_CODEBOOK_{b}", MiCoCQ.codebook(b, CQ_GROUP)))

    for c, case in enumerate(cases):
        parts.append("")
        parts.append(f"/* case {c}: {case.label} [out={case.out} in={case.in_dim} "
                     f"in_pad={case.in_pad} group={case.group} bits={case.bits}] */")
        parts.append(emit_bytes(f"CQ{c}_PACKED", case.packed.tobytes()))
        parts.append(emit_u16(f"CQ{c}_NORMS", case.norms.view(np.uint16)))
        parts.append(emit_f32(f"CQ{c}_X", case.x))
        parts.append(emit_i8(f"CQ{c}_XQ", case.xq))
        parts.append(emit_f32(f"CQ{c}_XSCALE", case.xscale))
        parts.append(emit_f32(f"CQ{c}_PARTIALS", case.partials.reshape(-1)))
        parts.append(emit_f32(f"CQ{c}_YQ", case.yq))
        parts.append(emit_f32(f"CQ{c}_YTRUE", case.ytrue))
        if case.emit_wdeq:
            parts.append(emit_f32(f"CQ{c}_WDEQ", case.wdeq.reshape(-1)))
        parts.append(f"#define CQ{c}_OUT {case.out}")
        parts.append(f"#define CQ{c}_IN {case.in_dim}")
        parts.append(f"#define CQ{c}_IN_PAD {case.in_pad}")
        parts.append(f"#define CQ{c}_GROUP {case.group}")
        parts.append(f"#define CQ{c}_BITS {case.bits}")
        parts.append(f"#define CQ{c}_NGROUPS {case.ngroups}")
        parts.append(f"#define CQ{c}_WDEQ_LEN {case.wdeq.size if case.emit_wdeq else 0}")

    parts.append("")
    parts.append("/* per-case views */")
    tables = [
        ("CQ_PACKED", "unsigned char", "CQ{c}_PACKED"),
        ("CQ_NORMS", "unsigned short", "CQ{c}_NORMS"),
        ("CQ_X", "float", "CQ{c}_X"),
        ("CQ_XQ", "signed char", "CQ{c}_XQ"),
        ("CQ_XSCALE", "float", "CQ{c}_XSCALE"),
        ("CQ_PARTIALS", "float", "CQ{c}_PARTIALS"),
        ("CQ_YQ", "float", "CQ{c}_YQ"),
        ("CQ_YTRUE", "float", "CQ{c}_YTRUE"),
    ]
    for name, typ, pat in tables:
        parts.append(f"static const {typ} *const {name}[CQ_GOLDEN_NUM_CASES] = {{")
        for c in range(len(cases)):
            parts.append(f"    {pat.format(c=c)},")
        parts.append("};")
    parts.append("static const float *const CQ_WDEQ[CQ_GOLDEN_NUM_CASES] = {")
    for c, case in enumerate(cases):
        parts.append(f"    {(f'CQ{c}_WDEQ' if case.emit_wdeq else '0')},")
    parts.append("};")
    parts.append("static const float *const CQ_CODEBOOK[CQ_GOLDEN_NUM_CASES] = {")
    for case in cases:
        parts.append(f"    CQ_CODEBOOK_{case.bits},")
    parts.append("};")

    scalar_arrays = {
        "CQ_OUT": "CQ{c}_OUT",
        "CQ_IN": "CQ{c}_IN",
        "CQ_IN_PAD": "CQ{c}_IN_PAD",
        "CQ_GROUP": "CQ{c}_GROUP",
        "CQ_BITS": "CQ{c}_BITS",
        "CQ_NGROUPS": "CQ{c}_NGROUPS",
        "CQ_WDEQ_LEN": "CQ{c}_WDEQ_LEN",
    }
    for name, pat in scalar_arrays.items():
        parts.append(f"static const int {name}[CQ_GOLDEN_NUM_CASES] = {{")
        for c in range(len(cases)):
            parts.append(f"    {pat.format(c=c)},")
        parts.append("};")

    parts.append("")
    parts.append("#endif /* CQ_GOLDEN_H */")
    parts.append("")
    return "\n".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", help="also test real matrices from this local Needle 3 archive")
    cases = build_cases(parser.parse_args().archive)
    header = render(cases)
    os.makedirs(os.path.dirname(OUT_HEADER), exist_ok=True)
    with open(OUT_HEADER, "w") as fh:
        fh.write(header)
    print(f"wrote {OUT_HEADER} ({len(header) / 1024:.1f} KiB)")
    for c, case in enumerate(cases):
        print(f"  case {c}: {case.label:32s} out={case.out:4d} in={case.in_dim:5d} "
              f"in_pad={case.in_pad:5d} bits={case.bits} ngroups={case.ngroups}")


if __name__ == "__main__":
    main()
