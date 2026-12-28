#!/usr/bin/env python
"""Generate a tiny, fully deterministic Needle 3 fixture archive + golden data.

The point of this script is a *step-by-step* validation path for the bare-metal C
runtime: it writes a self-contained ``.cact`` archive whose geometry is small
enough to run anywhere, then emits the reference forward pass's intermediate
tensors as a plain C header.  No network, no PyTorch, no JAX.

Run from the repository root::

    python examples/needle_make_fixture.py
    python examples/needle_make_fixture.py --windowed

Outputs (both under ``project/tests/data/``):

* ``needle_tiny.cact``        -- the fixture archive (via ``MiCoCact.write_cact``)
* ``needle_tiny_golden.h``    -- KV8 and KV-off ``static const`` arrays + geometry

``--windowed`` writes the separate ``needle_tiny_windowed`` pair with unequal
48/64 key/value head widths, one local layer and one global layer.

The weights are drawn from a single seeded ``np.random.default_rng``, with a few
structures set deliberately so the runtime is actually exercised (see
``_build_tensors``): non-saturated attention gates in both directions, mixed
signed/unsigned norm scales, trained-looking conv taps, real Hadamard
permutations, non-zero engram tables and mHC maps.

The script ends with a genuine round trip: it reloads the archive it just wrote
and asserts the logits are *bit-identical* to the ones baked into the header.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from MiCoCact import (  # noqa: E402
    CactArchive,
    CactConfig,
    cq_tensor,
    fp16_tensor,
    fp32_tensor,
    tensor_names,
    write_cact,
)
from needle_ref import (  # noqa: E402
    TRACE_GLOBAL,
    TRACE_LAYER,
    NeedleRef,
    hada_blocks,
    trace_keys,
)

#: fixed geometry -- nothing here is random
TINY = dict(
    vocab_size=128,
    out_vocab=128,
    d_model=32,
    num_heads=2,
    num_kv_heads=1,
    qk_head_dim=16,
    v_head_dim=16,
    num_layers=2,
    max_seq_len=32,
    hada_n=32,
    mhc_lanes=2,
    sliding_window=0,
    global_layers=(),
    qkv_conv_taps=3,
    engram_slots=64,
    # ``engram_sub_dim`` must be what the *reference* ``engram_geometry`` derives:
    # heads = max(1, d_model // (len(orders) * ENGRAM_SUB_DIM=128)) and
    # sub_dim = d_model // (len(orders) * heads).  For d_model 32, orders (2,)
    # that is heads 1, sub_dim 32, num_tables 1.  A smaller sub_dim (e.g. 16)
    # would be self-consistent in the container but is not reproducible by the
    # reference (which derives from the constant 128) nor by models/Needle.py's
    # Engram, which then silently reshapes the tables into the wrong geometry.
    engram_sub_dim=32,
    num_engram_tables=1,       # len(orders) * heads
    engram_conv_taps=4,
    engram_conv_dilation=2,    # == max(engram_orders), as export.py writes it
    engram_seed_heads=0,
    engram_orders=(2,),
    engram_sites=(1,),
    rope_theta=10000.0,
    kv_bits=8,
    kv_window=0,
    num_tensors=0,
    cb_len=28,
)

SEED = 20250921
TOKENS = np.array([1, 5, 9, 17, 23], dtype=np.int64)   # token 0 is pad: avoid it
TOKENIZER_BLOB = (b"NEEDLE_TINY_FAKE_SENTENCEPIECE_BLOB_V1\x00" + bytes(range(32)))

DATA_DIR = os.path.join(REPO_ROOT, "project", "tests", "data")
CACT_PATH = os.path.join(DATA_DIR, "needle_tiny.cact")
GOLDEN_PATH = os.path.join(DATA_DIR, "needle_tiny_golden.h")


# ---------------------------------------------------------------------------
# weights
# ---------------------------------------------------------------------------


def _build_tensors(cfg: CactConfig) -> "list":
    """Build the positional tensor list for the tiny config.

    Only the *shapes* matter for the container; the values are chosen so that
    every branch of the forward pass is non-degenerate.
    """
    rng = np.random.default_rng(SEED)
    d = cfg.d_model
    h, kv = cfg.num_heads, cfg.num_kv_heads
    qk, vd = cfg.qk_head_dim, cfg.v_head_dim
    ba, bb = hada_blocks(cfg.hada_n)
    lanes = cfg.mhc_lanes
    nC = lanes * d
    n_tables = cfg.num_engram_tables

    def nrm(shape, scale=1.0):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def mat(out_dim, in_dim, scale=None):
        """A projection row-block of roughly unit output for unit-RMS input."""
        return nrm((out_dim, in_dim), 0.6 / np.sqrt(in_dim) if scale is None else scale)

    def mixed_scale(n):
        """Norm scale that is negative for some channels and positive for others."""
        return np.concatenate([
            rng.uniform(-1.6, -0.3, size=n // 2),
            rng.uniform(0.1, 0.9, size=n - n // 2),
        ]).astype(np.float32)

    def taps(shape):
        """Conv taps: tap 0 == 1.0, the rest same-order but smaller.

        Deliberately *not* vanishing: in the shipped model the taps are trained
        (|tap| up to ~9, no longer identity-initialised), and a fixture whose side
        taps are ~0.06 is nearly blind to a runtime that shifts along the wrong
        axis -- exactly the bug the real archive exposed.  ~0.5 keeps them
        "small" while making tap handling visible in every downstream tensor.
        """
        t = rng.uniform(-0.8, 0.8, size=shape).astype(np.float32)
        t[0] = 1.0
        return t

    # Exercise a non-default policy in the second fixture. The C reader must
    # use the per-record widths, including for the tied embedding and probes.
    mixed = bool(cfg.sliding_window)
    t = {"embedding": cq_tensor("embedding", nrm((cfg.vocab_size, d), 0.5), 2 if mixed else 4)}
    for li in range(cfg.num_layers):
        p = f"layer{li:02d}."
        # attn_gate: layer 0 a comfortable positive logit, layer 1 a negative one,
        # so sigmoid() is exercised in both directions and is never saturated.
        gate = np.array([3.0 if li == 0 else -3.0], dtype=np.float32)
        t[p + "norm_in"] = fp16_tensor(p + "norm_in", mixed_scale(d))
        t[p + "q_proj"] = cq_tensor(p + "q_proj", mat(h * qk, d), 4 if mixed and li == 1 else 2)
        t[p + "k_proj"] = cq_tensor(p + "k_proj", mat(kv * qk, d), 2)
        t[p + "v_proj"] = cq_tensor(p + "v_proj", mat(kv * vd, d), 2)
        t[p + "q_taps"] = fp16_tensor(p + "q_taps", taps((cfg.qkv_conv_taps, h * qk)))
        t[p + "k_taps"] = fp16_tensor(p + "k_taps", taps((cfg.qkv_conv_taps, kv * qk)))
        t[p + "v_taps"] = fp16_tensor(p + "v_taps", taps((cfg.qkv_conv_taps, kv * vd)))
        t[p + "q_norm"] = fp16_tensor(p + "q_norm", mixed_scale(qk))
        t[p + "k_norm"] = fp16_tensor(p + "k_norm", mixed_scale(qk))
        t[p + "gate_proj"] = cq_tensor(p + "gate_proj", mat(h * vd, d), 2)
        t[p + "out_proj"] = cq_tensor(p + "out_proj", mat(d, h * vd), 2)
        t[p + "post_norm"] = fp16_tensor(p + "post_norm", mixed_scale(d))
        t[p + "attn_gate"] = fp16_tensor(p + "attn_gate", gate)
        t[p + "pre_hada"] = fp16_tensor(p + "pre_hada", mixed_scale(d))
        t[p + "d1"] = fp16_tensor(p + "d1", (1.0 + nrm(cfg.hada_n, 0.1)).astype(np.float32))
        t[p + "d2"] = fp16_tensor(p + "d2", (1.0 + nrm(cfg.hada_n, 0.1)).astype(np.float32))
        t[p + "b2"] = fp16_tensor(p + "b2", nrm(cfg.hada_n, 0.05))
        t[p + "d3"] = fp16_tensor(p + "d3", (1.0 + nrm(cfg.hada_n, 0.1)).astype(np.float32))
        t[p + "d4"] = fp16_tensor(p + "d4", nrm(cfg.hada_n, 0.05))     # small
        for s in "123":
            t[p + f"w{s}a"] = fp16_tensor(p + f"w{s}a", nrm((ba, ba), 0.65))
            t[p + f"w{s}b"] = fp16_tensor(p + f"w{s}b", nrm((bb, bb), 0.65))
        t[p + "cond_v"] = fp16_tensor(p + "cond_v", nrm((d, 8), 0.25))
        t[p + "cond_u"] = fp16_tensor(p + "cond_u", nrm((8, cfg.hada_n), 0.1))

    # mHC: non-zero gates and maps; b_res is the near-identity 4*eye init.
    t["mhc_a_pre"] = fp16_tensor("mhc_a_pre", rng.uniform(0.5, 1.5, size=cfg.num_layers))
    t["mhc_a_post"] = fp16_tensor("mhc_a_post", rng.uniform(0.5, 1.5, size=cfg.num_layers))
    t["mhc_a_res"] = fp16_tensor("mhc_a_res", rng.uniform(0.5, 1.5, size=cfg.num_layers))
    t["mhc_b_pre"] = fp16_tensor("mhc_b_pre", nrm((cfg.num_layers, lanes), 0.1))
    t["mhc_b_post"] = fp16_tensor("mhc_b_post", nrm((cfg.num_layers, lanes), 0.1))
    t["mhc_b_res"] = fp16_tensor(
        "mhc_b_res",
        np.broadcast_to(4.0 * np.eye(lanes), (cfg.num_layers, lanes, lanes)).copy())
    t["mhc_phi_pre"] = cq_tensor("mhc_phi_pre", nrm((cfg.num_layers * lanes, nC), 0.3), 4)
    t["mhc_phi_post"] = cq_tensor("mhc_phi_post", nrm((cfg.num_layers * lanes, nC), 0.3), 4)
    t["mhc_phi_res"] = cq_tensor("mhc_phi_res",
                                 nrm((cfg.num_layers * lanes * lanes, nC), 0.3), 4)

    # hada_p1/p2 must be genuine permutations: they are gathers, not weights.
    t["hada_p1"] = fp32_tensor("hada_p1",
                               rng.permutation(cfg.hada_n).astype(np.float32))
    t["hada_p2"] = fp32_tensor("hada_p2",
                               rng.permutation(cfg.hada_n).astype(np.float32))

    for s in range(len(cfg.engram_sites)):
        p = f"engram{s}."
        t[p + "tables"] = cq_tensor(
            p + "tables",
            nrm((n_tables * cfg.engram_slots, cfg.engram_sub_dim), 0.6), 2)
        t[p + "key_proj"] = cq_tensor(p + "key_proj", mat(d, d), 2)
        t[p + "value_proj"] = cq_tensor(p + "value_proj", mat(d, d), 2)
        t[p + "taps"] = fp16_tensor(p + "taps", taps((cfg.engram_conv_taps, d)))

    t["final_norm"] = fp16_tensor("final_norm", mixed_scale(d))
    t["heads.manifest"] = fp16_tensor("heads.manifest", np.array([2.0], np.float32))
    l1, k, q = cfg.num_layers + 1, 4, 4
    t["confidence_head.probes"] = cq_tensor(
        "confidence_head.probes", nrm((l1 * k, d), 0.5), 2 if mixed else 4)
    t["confidence_head.gain"] = fp16_tensor(
        "confidence_head.gain", (1.0 + nrm((l1, k), 0.2)).astype(np.float32))
    t["confidence_head.query"] = cq_tensor(
        "confidence_head.query", nrm((q, d), 0.5), 4)
    t["confidence_head.row_bias"] = fp16_tensor(
        "confidence_head.row_bias", nrm((q, l1, k), 0.1))
    t["confidence_head.proj"] = cq_tensor(
        "confidence_head.proj", nrm((1, q * d), 0.3), 4)
    t["confidence_head.bias"] = fp16_tensor(
        "confidence_head.bias", np.array([0.25], np.float32))

    # Emit in the positional order the container contract fixes.
    names = tensor_names(cfg, head_codes=(2,), has_tokenizer=False)
    missing = [n for n in names if n not in t]
    extra = [n for n in t if n not in names]
    if missing or extra:
        raise AssertionError(f"tensor build mismatch: missing={missing} extra={extra}")
    return [t[n] for n in names]


# ---------------------------------------------------------------------------
# C header emission
# ---------------------------------------------------------------------------


def _c_name(name: str) -> str:
    return "NEEDLE_G_" + re.sub(r"[^0-9A-Za-z]", "_", name).upper()


def _fmt_float(v: float) -> str:
    v = float(v)
    if not np.isfinite(v):
        raise ValueError(f"refusing to emit non-finite golden value {v!r}")
    s = f"{v:.9g}"
    if "e" not in s and "." not in s and "inf" not in s and "nan" not in s:
        s += ".0"
    return s + "f"


def _fmt_int(v) -> str:
    return str(int(v))


def _emit_array(lines, name, arr, fmt, store=None):
    cname = _c_name(name)
    flat = np.asarray(arr).reshape(-1)
    lines.append(f"/* {name}  shape={tuple(np.shape(arr))} */")
    lines.append(f"#define {cname}_LEN {flat.size}")
    # An empty list still needs a valid C array; keep one dummy element so the
    # declaration compiles and let _LEN == 0 carry the real size.
    body = ", ".join(fmt(v) for v in flat) if flat.size else "0"
    ctype = "float" if fmt is _fmt_float else "int"
    kind = np.float32 if fmt is _fmt_float else np.int64
    lines.append(f"static const {ctype} {cname}[{max(flat.size, 1)}] "
                 f"NEEDLE_G_UNUSED = {{ {body} }};")
    lines.append("")
    if store is not None:
        store[name] = np.asarray(arr, dtype=kind)


_ARRAY_RE = re.compile(
    r"static const (float|int) (NEEDLE_G_\w+)\[(\d+)\][^=]*=\s*\{([^}]*)\};",
    re.S)


def _parse_golden_header(path):
    """Read a generated header back into ``{NEEDLE_G_name: np.ndarray}``.

    Used by the self-check: a cosine comparison cannot see a common scale error,
    so the emitted text is parsed and compared element-wise (bit-exactly) against
    the arrays that produced it.
    """
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    lengths = {m.group(1): int(m.group(2))
               for m in re.finditer(r"#define (NEEDLE_G_\w+)_LEN (\d+)", text)}
    out = {}
    for m in _ARRAY_RE.finditer(text):
        ctype, cname, _size, body = m.groups()
        kind = np.float32 if ctype == "float" else np.int64
        values = np.array([float(v.strip().rstrip("fF")) for v in body.split(",")],
                          dtype=kind) if body.strip() else np.zeros(0, dtype=kind)
        want = lengths.get(cname)
        if want is not None:
            # An empty list is emitted with one dummy element so the C array is
            # well formed; _LEN carries the logical size.
            if values.size != want and not (want == 0 and values.size == 1):
                raise AssertionError(
                    f"{cname}: declared _LEN {want} but {values.size} values")
            values = values[:want]
        out[cname] = values
    return out


def write_golden(path, cfg, tok, references, attn_gates):
    #: every emitted array, keyed by its logical name (self-check reference)
    emitted = {}
    ln = []
    ln.append("/*")
    ln.append(" * Tiny Needle 3 reference -- GENERATED FILE, DO NOT EDIT.")
    ln.append(" *")
    ln.append(" * Tiny Needle 3 fixture + golden intermediates for the bare-metal")
    ln.append(" * C runtime.  Produced by:")
    ln.append(" *")
    ln.append(" *     python examples/needle_make_fixture.py" + (" --windowed" if cfg.sliding_window else ""))
    ln.append(" *")
    ln.append(" * Both policies use quant=True (A8). The ROW runtime uses KV8.")
    ln.append(" * KV_OFF is the Python default, not a substitute for the KV8 reference.")
    ln.append(" *")
    ln.append(" * The golden sequence avoids pad token 0. Local layers use the archive's")
    ln.append(" * sliding window if nonzero. The probe matrices are not re-quantised.")
    ln.append(" *")
    ln.append(" * fp16 tensors are already dequantised to float32 here; CQ weights play")
    ln.append(" * no part in this header (they live in the .cact file).")
    ln.append(" */")
    ln.append("#ifndef NEEDLE_TINY_GOLDEN_H")
    ln.append("#define NEEDLE_TINY_GOLDEN_H")
    ln.append("")
    ln.append("#if defined(__GNUC__) || defined(__clang__)")
    ln.append("#define NEEDLE_G_UNUSED __attribute__((unused))")
    ln.append("#else")
    ln.append("#define NEEDLE_G_UNUSED")
    ln.append("#endif")
    ln.append("")
    ln.append("/* ---- geometry (mirrors the .cact header) ---------------------- */")
    geo = [
        ("VOCAB_SIZE", cfg.vocab_size), ("OUT_VOCAB", cfg.out_vocab),
        ("D_MODEL", cfg.d_model), ("NUM_HEADS", cfg.num_heads),
        ("NUM_KV_HEADS", cfg.num_kv_heads), ("NUM_LAYERS", cfg.num_layers),
        ("QK_HEAD_DIM", cfg.qk_head_dim), ("V_HEAD_DIM", cfg.v_head_dim),
        ("MAX_SEQ_LEN", cfg.max_seq_len), ("HADA_N", cfg.hada_n),
        ("MHC_LANES", cfg.mhc_lanes), ("SLIDING_WINDOW", cfg.sliding_window),
        ("QKV_CONV_TAPS", cfg.qkv_conv_taps), ("ENGRAM_SLOTS", cfg.engram_slots),
        ("ENGRAM_SUB_DIM", cfg.engram_sub_dim),
        ("NUM_ENGRAM_TABLES", cfg.num_engram_tables),
        ("ENGRAM_HEADS", cfg.engram_heads), ("ENGRAM_CONV_TAPS", cfg.engram_conv_taps),
        ("ENGRAM_CONV_DILATION", cfg.engram_conv_dilation),
        ("ENGRAM_SEED_HEADS", cfg.engram_seed_heads),
        ("NUM_ENGRAM_ORDERS", len(cfg.engram_orders)),
        ("NUM_ENGRAM_SITES", len(cfg.engram_sites)),
        ("NUM_GLOBAL_LAYERS", len(cfg.global_layers)),
        ("KV_BITS", cfg.kv_bits), ("KV_WINDOW", cfg.kv_window),
        ("NUM_TENSORS", cfg.num_tensors),
    ]
    for name, value in geo:
        ln.append(f"#define NEEDLE_G_{name} {int(value)}")
    ln.append(f"#define NEEDLE_G_ROPE_THETA {_fmt_float(cfg.rope_theta)}")
    gmask = 0
    for layer in cfg.global_layers or ():
        gmask |= 1 << int(layer)
    ln.append(f"#define NEEDLE_G_GLOBAL_MASK 0x{gmask:08x}u")
    ln.append("")
    _emit_array(ln, "engram_orders", cfg.engram_orders, _fmt_int, emitted)
    _emit_array(ln, "engram_sites", cfg.engram_sites, _fmt_int, emitted)
    # An empty global-layer list is legal (sliding_window == 0): the array keeps
    # a dummy element and NEEDLE_G_NUM_GLOBAL_LAYERS carries the real count.
    _emit_array(ln, "global_layers", tuple(cfg.global_layers), _fmt_int, emitted)
    _emit_array(ln, "attn_gate", attn_gates, _fmt_float, emitted)

    ln.append("/* ---- input + golden output ------------------------------------ */")
    _emit_array(ln, "tokens", tok, _fmt_int, emitted)
    ln.append("/* square root of d_model, the embedding scale */")
    _emit_array(ln, "embed_scale", [float(np.sqrt(cfg.d_model))], _fmt_float, emitted)

    ln.append("/* ---- traced intermediates (quant=True) ------------------------- */")
    ln.append("/*")
    ln.append(" * DEFINITION OF EVERY TRACED STAGE.  Read this before comparing: the")
    ln.append(" * ATTN_OUT includes the residual; GATED_ATTN does not.")
    ln.append(" *")
    for name, definition in TRACE_GLOBAL:
        ln.append(f" *   {name.upper():<14} {definition}")
    for suffix, definition in TRACE_LAYER:
        ln.append(f" *   {suffix.upper():<14} {definition}")
    ln.append(" *   FINAL_NORM     ZCRMSNorm(lane-mean of the last LANE_OUT)")
    ln.append(" *   LOGITS         act(FINAL_NORM) @ embedding[:OUT_VOCAB].T")
    ln.append(" *")
    ln.append(f" * Space layout: {len(TRACE_GLOBAL)} leading arrays, then "
              f"{cfg.num_layers} layers x")
    ln.append(" * ({}) in the order listed, then FINAL_NORM and LOGITS."
              .format(" ".join(s.upper() for s, _ in TRACE_LAYER)))
    ln.append(" * (T, D_MODEL) unless noted; LANE_OUT is (T, MHC_LANES, D_MODEL).")
    ln.append(" * SKIP == U on a layer with no engram site.")
    ln.append(" */")
    for policy, (trace, confidence) in references.items():
        for name in trace_keys(cfg.num_layers):
            arr = trace[name]
            fmt = _fmt_int if arr.dtype.kind in "iu" else _fmt_float
            _emit_array(ln, f"{policy}.{name}", arr, fmt, emitted)
        argmax_all = np.argmax(trace["logits"], axis=-1)
        _emit_array(ln, f"{policy}.argmax_all", argmax_all, _fmt_int, emitted)
        _emit_array(ln, f"{policy}.argmax", argmax_all[-1:], _fmt_int, emitted)
        _emit_array(ln, f"{policy}.confidence", [confidence], _fmt_float, emitted)

    ln.append("#endif /* NEEDLE_TINY_GOLDEN_H */")
    text = "\n".join(ln) + "\n"
    with open(path, "w") as fh:
        fh.write(text)
    return text, emitted


def cfg_gate(cfg, li):
    return 3.0 if li == 0 else -3.0


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _summary_line(name, arr):
    a = np.asarray(arr, dtype=np.float32)
    return (f"  {name:<22} shape={str(tuple(a.shape)):<14} "
            f"min={a.min():+.6f} max={a.max():+.6f} absmax={np.abs(a).max():.6f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cact", help="fixture archive to write")
    ap.add_argument("--header", help="golden C header to write")
    ap.add_argument("--windowed", action="store_true", help="exercise unequal QK/V widths across a local attention window")
    args = ap.parse_args(argv)

    geometry = TINY.copy()
    if args.windowed:
        geometry.update(d_model=128, hada_n=128, engram_sub_dim=128,
                        qk_head_dim=48, v_head_dim=64, sliding_window=3, global_layers=(1,))
    stem = "needle_tiny_windowed" if args.windowed else "needle_tiny"
    args.cact = args.cact or os.path.join(DATA_DIR, stem + ".cact")
    args.header = args.header or os.path.join(DATA_DIR, stem + "_golden.h")
    cfg = CactConfig(**geometry)
    tensors = _build_tensors(cfg)

    os.makedirs(os.path.dirname(args.cact) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.header) or ".", exist_ok=True)
    info = write_cact(args.cact, cfg, tensors, tokenizer=TOKENIZER_BLOB)

    # ---- reload through the container and check the layout --------------
    archive = CactArchive(args.cact)
    problems = archive.check()
    assert problems == [], f"archive.check() reported {problems}"
    assert tuple(archive.config.engram_sites) == tuple(cfg.engram_sites)
    assert archive.head_codes == (2,), archive.head_codes

    # ---- reference forward ----------------------------------------------
    references = {}
    for policy, kv_quant in (("kv_off", False), ("kv8", True)):
        ref = NeedleRef(archive, kv_quant=kv_quant)
        logits, trace = ref.forward_traced(TOKENS, quant=True)
        assert logits.shape == (TOKENS.size, cfg.out_vocab), logits.shape
        assert np.isfinite(logits).all(), "non-finite golden logits"
        references[policy] = (trace, ref.confidence(TOKENS, quant=True))
    kv_delta = np.max(np.abs(references["kv8"][0]["logits"] - references["kv_off"][0]["logits"]))
    assert kv_delta > 1e-3, "fixture must distinguish KV8 from KV-off"

    # ---- emit the golden header -----------------------------------------
    attn_gates = np.array([archive.f32(f"layer{li:02d}.attn_gate").reshape(-1)[0]
                           for li in range(cfg.num_layers)], dtype=np.float32)
    _text, emitted = write_golden(args.header, archive.config, TOKENS, references, attn_gates)

    # ---- self-check ------------------------------------------------------
    # 1. fresh archive -> fresh NeedleRef -> bit-identical logits
    archive2 = CactArchive(args.cact)
    for policy, (trace, confidence) in references.items():
        ref2 = NeedleRef(archive2) if policy == "kv_off" else NeedleRef(archive2, kv_quant=True)
        logits = trace["logits"]
        np.testing.assert_array_equal(logits, ref2.forward(TOKENS, quant=True))
        assert ref2.confidence(TOKENS, quant=True) == confidence, policy
        print(f"{policy}: logits and confidence round-trip exactly, argmax={logits.argmax(-1).tolist()}")

    # 2. the emitted C arrays must parse back bit-identically.  A cosine check
    #    cannot see a common scale error, so this compares raw magnitudes.
    parsed = _parse_golden_header(args.header)
    want_cnames = {_c_name(n) for n in emitted}
    assert set(parsed) == want_cnames, (
        f"header/expected mismatch: missing={sorted(want_cnames - set(parsed))} "
        f"extra={sorted(set(parsed) - want_cnames)}")
    for name, arr in emitted.items():
        want = np.asarray(arr).reshape(-1)
        got = parsed[_c_name(name)]
        assert got.shape == want.shape, (name, got.shape, want.shape)
        assert np.array_equal(got, want), f"golden array {name} changed on emission"
    checked = len(parsed)
    trace, confidence = references["kv8"]
    logits = trace["logits"]
    t_absmax = float(np.abs(logits).max())
    assert t_absmax > 0.0 and np.isfinite(t_absmax)

    # ---- summary ---------------------------------------------------------
    print(f"archive : {args.cact}  ({info['bytes']} bytes, {info['tensors']} tensors, "
          f"check() == [])")
    print(f"header  : {args.header}  ({os.path.getsize(args.header)} bytes)")
    print(f"geometry: vocab={cfg.vocab_size} d_model={cfg.d_model} layers={cfg.num_layers} "
          f"heads={cfg.num_heads}/{cfg.num_kv_heads} qk={cfg.qk_head_dim} v={cfg.v_head_dim} "
          f"hada_n={cfg.hada_n} lanes={cfg.mhc_lanes} orders={cfg.engram_orders} "
          f"sites={cfg.engram_sites} tables={cfg.num_engram_tables}x{cfg.engram_slots}"
          f"x{cfg.engram_sub_dim}")
    print(f"tokens  : {TOKENS.tolist()}")
    print(f"KV8 vs kv_off: max abs {kv_delta:.8g}")
    print(f"KV8 logits: shape={logits.shape} min={logits.min():+.6f} "
          f"max={logits.max():+.6f} absmax={t_absmax:.6f}")
    print(f"argmax  : last={int(logits[-1].argmax())} all={np.argmax(logits, axis=-1).tolist()}")
    print(f"confidence: {confidence:+.6f}")
    print("traced intermediates (quant=True, kv_quant=True):")
    for name in trace_keys(cfg.num_layers):
        print(_summary_line(name, trace[name]))
    print(f"self-check: {checked} golden arrays parsed back from the header are "
          f"bit-identical to the emitted values "
          f"(logits absmax {t_absmax:.6f}, not just cosine)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
