"""numpy-only reference forward pass for the Needle 3 "Laddered Simple Attention
Network" (SAN).

This module is the *specification* a bare-metal C port is compared against.  It
reads a :class:`MiCoCact.CactArchive` (the shipped container), dequantises every
Cactus-Quants weight with ``archive.f32(name)`` and reproduces the JAX reference
``needle/model/architecture.py`` step for step:

* token embedding scaled by ``sqrt(d_model)``,
* multi-lane hyper-connections (mHC) with per-layer Sinkhorn residual mixing,
* GQA attention: causal conv taps on q/k/v, per-head ZCRMSNorm, half-split
  (NeoX) RoPE, int8 query/KV fake quantisation, sliding-window + global-layer
  masking, attention gate, ``out_proj``,
* the Monarch / Hadamard MLP with its rank-8 conditional gate,
* the hashed n-gram engram (gather, not a matmul reduction),
* ``final_norm`` and the tied output head,
* the optional confidence probe head (``NeedleRef.confidence``).

Numerics
--------
Everything is float32 and numpy only -- no torch, no JAX.  The upstream model
runs in bfloat16 with ``configure_deploy(act_bits=8, kv_bits=8)``; the archive
already carries the CQ-quantised weights, so the only thing ``quant`` switches is
the int8 *activation* fake quantisation.

K/V quantisation is deliberately **off** by default (``kv_quant=False``): the
reference Python path has ``quantize.KV_BITS == 0``, so ``maybe_quant_kv`` is the
identity there, and the engine-validated torch port (``models/Needle.py``) does
the same.  The header's ``kv_bits == 8`` describes the *native* int8 KV cache the
C runtime uses. This changes logits even when argmax agrees; construct
``NeedleRef(archive, kv_quant=True)`` to model that path instead.  The query is
always A8-quantised per head when ``quant`` is on (``maybe_quant_query`` is gated
on ``ACT_BITS``, which is 8).

Where float32 differs from bfloat16 the differences are in the last few bits,
which is irrelevant for a step-by-step cross-check of a float32 C runtime.

The comments marked ``C:`` state what the C runtime has to do at that point;
they are the point of this file.
"""

from __future__ import annotations

import math

import numpy as np

from MiCoCact import HEAD_CODES
from MiCoCQ import CQ_GROUP_SIZE, cq_dequantize, cq_split

__all__ = [
    "NeedleRef",
    "fake_quant_act",
    "zcrmsnorm",
    "rms_unit",
    "apply_rope",
    "precompute_rope_freqs",
    "hada_blocks",
    "sinkhorn",
    "engram_indices",
    "TRACE_GLOBAL",
    "TRACE_LAYER",
    "trace_keys",
]

#: Non-per-layer traced intermediates, in emission order, with the exact
#: definition that goes into the generated golden header.  Stage names must stay
#: unambiguous: ``attn_out`` includes the residual, ``gated_attn`` does not.
TRACE_GLOBAL = (
    ("embedding", "token embedding [tok] * sqrt(d_model), before the lane broadcast"),
    ("engram_indices", "(T, num_engram_tables) hashed n-gram slot indices"),
)

#: Per-layer traced intermediates, in emission order, as ``(suffix, definition)``.
#: Keys are ``layerNN.<suffix>``. All are ``(T, d_model)`` except for the
#: per-head K/V cache and the post-mHC lanes, whose shapes are noted below.
TRACE_LAYER = (
    ("u", "lane-collapsed mHC block input: sum_lane hpre[lane] * lane_tensor"),
    ("skip", "block input after the engram add == pre-attention residual"),
    ("norm_in", "ZCRMSNorm(skip), i.e. (1+norm_in) * x / rms(x)"),
    ("k_cache", "post-RoPE keys after KV policy (T, num_kv_heads, qk_head_dim)"),
    ("v_cache", "tapped values after KV policy (T, num_kv_heads, v_head_dim)"),
    ("mha_out", "raw MultiHeadAttention output (after out_proj, before post_norm)"),
    ("post_norm", "ZCRMSNorm(mha_out), i.e. (1+post_norm) * x / rms(x)"),
    ("gated_attn", "sigmoid(attn_gate) * post_norm, before residual addition"),
    ("attn_out", "skip + gated_attn: attention sub-layer residual sum"),
    ("pre_hada", "ZCRMSNorm(attn_out), i.e. (1+pre_hada) * x / rms(x)"),
    ("hada_out", "attn_out + HadamardMLP(pre_hada): whole block output"),
    ("mlp_out", "hada_out - u: the mHC block delta y"),
    ("lane_out", "post-mHC lane tensor (T, mhc_lanes, d_model)"),
)


def trace_keys(num_layers):
    """The full ordered trace key list for a model with ``num_layers`` blocks."""
    keys = [name for name, _ in TRACE_GLOBAL]
    for li in range(num_layers):
        keys += [f"layer{li:02d}.{suffix}" for suffix, _ in TRACE_LAYER]
    keys += ["final_norm", "logits"]
    return keys

#: reference ``quantize.ACT_BITS`` after ``configure_deploy(act_bits=8, ...)``
ACT_BITS = 8
#: reference ``architecture.HADA_COND_RANK``
HADA_COND_RANK = 8
#: reference ``architecture._sinkhorn`` iterations
SINKHORN_ITERS = 20
#: reference ``TransformerConfig.pad_token_id``
PAD_TOKEN_ID = 0

_ENGRAM_SEED = 0x9E3779B9
_ENGRAM_PRIME = 0x01000193
_ROPE_EPS = 1e-6


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------


def _sigmoid(x):
    # exp() overflows for very negative inputs; the result is 0.0 there and the
    # reference gate logits are large (attn_gate ~ +/-104 in the shipped model).
    with np.errstate(over="ignore"):
        return (1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float32)))).astype(np.float32)


def _softmax(x, axis=-1):
    """Stable softmax (max-subtracted), matching ``jax.nn.softmax`` up to fp32."""
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    # A fully-masked row yields all -inf; keep the arithmetic honest (NaN) but
    # silent.  The reference has the same degenerate case; our fixtures never
    # produce one because every query keeps at least its own causal key.
    with np.errstate(invalid="ignore", divide="ignore"):
        e = np.exp(x - m)
        return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32)


def _silu(x):
    """``jax.nn.silu``: x * sigmoid(x)."""
    x = np.asarray(x, dtype=np.float32)
    return (x * _sigmoid(x)).astype(np.float32)


def _logsumexp(x, axis, keepdims=True):
    x = np.asarray(x, dtype=np.float32)
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).astype(np.float32)


def fake_quant_act(x):
    """The reference ``fake_quant_act``: per-row absmax symmetric INT8.

    ``fake_quant(x, group_size=x.shape[-1], bits=8)`` collapses to one group per
    row of the last axis::

        absmax = max|x| over the last axis
        scale  = absmax / 127            (1.0 when the row is all zero)
        q      = clip(round(x / scale), -128, 127) * scale

    ``jnp.round`` and ``np.round`` both round half to even, so the rounding
    agrees.  C: one pass for absmax, one for round-to-nearest-even, one for the
    rescale; ``absmax == 0`` must map to identity, not a division by zero.
    """
    xf = np.asarray(x, dtype=np.float32)
    d = xf.shape[-1]
    g = xf.reshape(*xf.shape[:-1], -1, d)
    absmax = np.max(np.abs(g), axis=-1, keepdims=True)
    scale = np.where(absmax > 0.0, absmax / float((1 << (ACT_BITS - 1)) - 1), 1.0)
    q = np.clip(np.round(g / scale), float(-(1 << (ACT_BITS - 1))),
                float((1 << (ACT_BITS - 1)) - 1)) * scale
    return q.reshape(xf.shape).astype(np.float32)


def rms_unit(x, epsilon=_ROPE_EPS):
    """``architecture._rms_unit``: no scale, unit RMS (used by mHC and engram)."""
    xf = np.asarray(x, dtype=np.float32)
    return (xf / np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + epsilon)).astype(np.float32)


def zcrmsnorm(x, scale, epsilon=_ROPE_EPS):
    """Zero-centred RMSNorm: ``y = (1 + scale) * x / sqrt(mean(x^2) + 1e-6)``.

    ``scale`` is stored raw and applied as ``(1 + scale)`` -- the shipped
    ``norm_in`` scales are negative, so the effective multiplier can be negative.
    C: load ``scale``, add one, do *not* apply the stored value directly.
    """
    xf = np.asarray(x, dtype=np.float32)
    rms = np.sqrt(np.mean(xf * xf, axis=-1, keepdims=True) + epsilon)
    return ((1.0 + np.asarray(scale, dtype=np.float32)) * xf / rms).astype(np.float32)


def precompute_rope_freqs(head_dim, seq_len, theta):
    """``architecture.precompute_rope_freqs`` -- cos/sin tables of shape (T, hd/2)."""
    freqs = np.float32(1.0) / np.power(
        np.float32(theta),
        (np.arange(0, head_dim, 2).astype(np.float32) / np.float32(head_dim)))
    t = np.arange(seq_len).astype(np.float32)
    angles = np.outer(t, freqs).astype(np.float32)
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_rope(x, cos, sin):
    """Half-split (NeoX) RoPE over the last axis of an ``(..., T, head_dim)`` tensor.

    ``x[:half]`` is rotated against ``x[half:]`` -- **not** adjacent pairs, which
    is what ``llama2.c``-style interleaved RoPE does.  ``half = head_dim // 2``.
    C: a dedicated unit test is warranted; getting this wrong still produces
    plausible-looking logits.
    """
    x = np.asarray(x, dtype=np.float32)
    t = x.shape[-2]
    half = x.shape[-1] // 2
    # (..., T, half): the rope tables get one leading batch axis per folded
    # batch axis of x (NeedleRef folds batch 1 into the head axis).
    lead = (None,) * (x.ndim - 2)
    c = cos[:t][lead]
    s = sin[:t][lead]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1).astype(np.float32)


def hada_blocks(n):
    """``architecture._hada_blocks``: the Monarch factorisation of ``n``.

    ``1 << ((n-1).bit_length() // 2)`` and ``n // that``.  ``n`` is always the
    next power of two ``>= d_model`` (768 -> 1024 -> 32x32; 32 -> 4x8).
    """
    b = 1 << ((n - 1).bit_length() // 2)
    return b, n // b


def sinkhorn(logits, iters=SINKHORN_ITERS):
    """Log-domain Sinkhorn normalisation, doubly stochastic in the limit.

    ``architecture._sinkhorn`` alternates row then column ``logsumexp``
    subtraction for ``iters`` (20) rounds and exponentiates.  Applied to the
    4x4 lane mixing logits.  C: 20 iterations, row pass first, then column,
    each a logsumexp subtraction in the log domain.
    """
    log_k = np.asarray(logits, dtype=np.float32)
    for _ in range(iters):
        log_k = log_k - _logsumexp(log_k, axis=-1)
        log_k = log_k - _logsumexp(log_k, axis=-2)
    return np.exp(log_k).astype(np.float32)


def _shift_right(x, offset):
    """Zero-fill a right shift along the **time** axis.

    The reference (``architecture._shift_right``) pads axis 1 of a ``(B, T, ...)``
    tensor.  ``NeedleRef`` folds batch 1 away, so time is axis 0 of every
    ``(T, ...)`` tensor here; shifting any other axis silently corrupts the
    causal conv taps while leaving position 0 correct (the ``tap_ok`` diagonal
    mask zeroes those taps at t < j), which is exactly the kind of bug that
    survives a casual magnitude check.
    """
    if offset == 0:
        return x
    out = np.zeros_like(x)
    if offset >= x.shape[0]:
        return out
    out[offset:] = x[:-offset]
    return out


def _mask_diag(mask, offset):
    """``architecture._mask_diag`` for a 2-D causal mask.

    Returns a length-T vector whose entry ``t`` is ``mask[t, t-offset]`` (i.e.
    "position t may look ``offset`` steps back"), zero-padded at the front.
    C: a diagonal gather with a left shift; used to gate the causal conv taps
    and the engram n-gram/conv gates.
    """
    m = np.asarray(mask, dtype=bool)
    t = m.shape[-1]
    if offset >= t:
        return np.zeros(t, dtype=bool)
    d = np.diagonal(m, offset=-offset)
    if offset == 0:
        return d
    return np.concatenate([np.zeros(offset, dtype=bool), d])


def _causal_mask(seq_len):
    return np.tril(np.ones((seq_len, seq_len), dtype=bool))


def _tokens(tokens):
    tok = np.asarray(tokens, dtype=np.int64).reshape(-1)
    if tok.ndim != 1:
        raise ValueError("NeedleRef is batch-1: pass a 1-D token sequence")
    return tok


def engram_indices(tokens, orders, heads, slots, seed_heads=0):
    """``architecture.engram_indices`` -- the hashed n-gram slot table.

    For each order ``oi`` and head ``h``::

        seed = 0x9E3779B9 * (oi * stride + h + 1)        (u32 wrap)
        acc  = seed
        for j in 0..order-1: acc = (acc ^ (tokens >> j)) * 0x01000193   (u32 wrap)
        acc ^= acc >> 15
        idx   = acc % slots

    ``stride = seed_heads or heads``.  Order varies slowest, head fastest, which
    is the order the table rows are indexed in.  C: all arithmetic is u32 and
    must wrap; ``>>`` is a logical shift.
    """
    u = np.asarray(tokens, dtype=np.uint32).reshape(-1)
    stride = int(seed_heads) or int(heads)
    out = []
    for oi, order in enumerate(orders):
        for h in range(int(heads)):
            seed = (_ENGRAM_SEED * (oi * stride + h + 1)) & 0xFFFFFFFF
            acc = np.full(u.shape, seed, dtype=np.uint32)
            for j in range(int(order)):
                acc = (acc ^ _shift_right(u, j).astype(np.uint32)) * np.uint32(_ENGRAM_PRIME)
            acc = acc ^ (acc >> np.uint32(15))
            out.append((acc % np.uint32(int(slots))).astype(np.int64))
    return np.stack(out, axis=-1)


def _kron_apply(z, a, b):
    """``architecture._kron_apply``: apply the Monarch factor pair ``(a, b)``.

    ``z`` is reshaped to ``(..., a0, b0)`` and contracted as
    ``z'[k, l] = sum_ij a[i, k] * z[i, j] * b[j, l]`` before being flattened
    again.  C: this is two small factor matmuls (32x32 at the shipped size),
    not one big 1024x1024 matmul.
    """
    lead = z.shape[:-1]
    z = z.reshape(*lead, a.shape[0], b.shape[0])
    z = np.einsum("...ij,ik,jl->...kl", z, a, b)
    return z.reshape(*lead, a.shape[0] * b.shape[0])


# ---------------------------------------------------------------------------
# the reference model
# ---------------------------------------------------------------------------


class NeedleRef:
    """NumPy forward pass for one ``.cact`` Needle 3 archive (batch 1).

    Construction dequantises every tensor once; ``forward`` is then a pure
    function of the token ids.
    """

    def __init__(self, archive, kv_quant=False, head_requant=False):
        self.archive = archive
        cfg = archive.config
        self.cfg = cfg
        # K/V quantisation is OFF by default: this mirrors the reference Python
        # path (``quantize.maybe_quant_kv`` is the identity while the module
        # global ``KV_BITS == 0``) and the engine-validated torch port.  The
        # archive's ``kv_bits`` describes the *native* int8 KV cache the C engine
        # runs; pass ``kv_quant=True`` to model that too (per-head A8 on K and V).
        self.kv_quant = bool(kv_quant)
        # Probe-head matrices live in the archive already CQ-quantised, so the
        # oracle uses them directly -- what the C engine does.  The reference
        # *training* path additionally re-quantises them through ``head_weight``
        # (a straight-through QAT artifact); ``head_requant=True`` reproduces
        # that and moves the confidence logit by ~3% (the shipped CQ4 values are
        # not a fixed point of the quantiser).
        self.head_requant = bool(head_requant)

        self.d = int(cfg.d_model)
        self.h = int(cfg.num_heads)
        self.kv = int(cfg.num_kv_heads)
        self.qk = int(cfg.qk_head_dim)
        self.vd = int(cfg.v_head_dim)
        self.L = int(cfg.num_layers)
        self.lanes = int(cfg.mhc_lanes)
        self.nC = self.lanes * self.d
        self.hada_n = int(cfg.hada_n)
        self.ba, self.bb = hada_blocks(self.hada_n)
        self.taps_n = int(cfg.qkv_conv_taps or 0)
        self.orders = tuple(int(o) for o in cfg.engram_orders)
        self.sites = tuple(int(s) for s in cfg.engram_sites)
        self.num_tables = int(cfg.num_engram_tables)
        self.sub_dim = int(cfg.engram_sub_dim)
        self.slots = int(cfg.engram_slots)
        self.conv_taps = int(cfg.engram_conv_taps)
        # The reference derives both from the geometry; the archive states them.
        self.engram_heads = self.num_tables // max(1, len(self.orders))
        if self.num_tables * self.sub_dim != self.d:
            raise ValueError(
                f"engram geometry inconsistent: num_tables({self.num_tables}) * "
                f"sub_dim({self.sub_dim}) != d_model({self.d})")
        # The reference passes max(orders) as the engram conv dilation; the header
        # carries the same number (export.py writes max(orders)).
        self.conv_dilation = int(cfg.engram_conv_dilation) or max(self.orders)

        # mHC lane offsets (architecture.Stack): lane l uses lane index l % lanes.
        lane = np.eye(self.lanes, dtype=np.float32)[np.arange(self.L) % self.lanes]
        self.pre_off = (8.0 * lane - 4.0).astype(np.float32)     # (L, lanes)
        self.post_off = (-4.0 * (1.0 - lane)).astype(np.float32)  # (L, lanes)

        # site_flags[l, s] == 1 iff engram site s runs at layer l.
        flags = np.zeros((self.L, len(self.sites)), dtype=np.float32)
        for s, layer in enumerate(self.sites):
            if not 0 <= layer < self.L:
                raise ValueError(f"engram site layer {layer} out of range")
            flags[layer, s] = 1.0
        self.site_flags = flags

        g = archive.f32
        self.embedding = np.asarray(g("embedding"), dtype=np.float32)  # (vocab, d)
        out_vocab = int(cfg.out_vocab or cfg.vocab_size)
        self.head = self.embedding[:out_vocab] if out_vocab else self.embedding

        # --- per-layer block weights -------------------------------------
        self.layers = []
        for li in range(self.L):
            p = f"layer{li:02d}."
            lay = {
                "norm_in": g(p + "norm_in"),
                "q_proj": g(p + "q_proj"),
                "k_proj": g(p + "k_proj"),
                "v_proj": g(p + "v_proj"),
                "q_norm": g(p + "q_norm"),
                "k_norm": g(p + "k_norm"),
                "gate_proj": g(p + "gate_proj"),
                "out_proj": g(p + "out_proj"),
                "post_norm": g(p + "post_norm"),
                "attn_gate": g(p + "attn_gate"),
                "pre_hada": g(p + "pre_hada"),
                "d1": g(p + "d1"), "d2": g(p + "d2"), "b2": g(p + "b2"),
                "d3": g(p + "d3"), "d4": g(p + "d4"),
                "w1a": g(p + "w1a"), "w1b": g(p + "w1b"),
                "w2a": g(p + "w2a"), "w2b": g(p + "w2b"),
                "w3a": g(p + "w3a"), "w3b": g(p + "w3b"),
                "cond_v": g(p + "cond_v"), "cond_u": g(p + "cond_u"),
            }
            if self.taps_n:
                lay["q_taps"] = g(p + "q_taps")
                lay["k_taps"] = g(p + "k_taps")
                lay["v_taps"] = g(p + "v_taps")
            self.layers.append(lay)

        # --- multi-lane hyper-connections --------------------------------
        # phi_* are stored as [L*lanes, nC] (transposed) and must be read back as
        # per-layer (nC, lanes) / (nC, lanes*lanes) matrices -- C: index row
        # (l*lanes + out_lane) and treat the nC axis as the reduction axis.
        phi_pre = archive.f32("mhc_phi_pre")
        phi_post = archive.f32("mhc_phi_post")
        phi_res = archive.f32("mhc_phi_res")
        n = self.lanes
        self.mhc = {
            "a_pre": archive.f32("mhc_a_pre").reshape(self.L).astype(np.float32),
            "a_post": archive.f32("mhc_a_post").reshape(self.L).astype(np.float32),
            "a_res": archive.f32("mhc_a_res").reshape(self.L).astype(np.float32),
            "b_pre": archive.f32("mhc_b_pre").reshape(self.L, n).astype(np.float32),
            "b_post": archive.f32("mhc_b_post").reshape(self.L, n).astype(np.float32),
            "b_res": archive.f32("mhc_b_res").reshape(self.L, n, n).astype(np.float32),
            "phi_pre": [np.ascontiguousarray(phi_pre[l * n:(l + 1) * n].T)
                        for l in range(self.L)],
            "phi_post": [np.ascontiguousarray(phi_post[l * n:(l + 1) * n].T)
                         for l in range(self.L)],
            "phi_res": [np.ascontiguousarray(phi_res[l * n * n:(l + 1) * n * n].T)
                        for l in range(self.L)],
        }

        # hada_p1/p2 are FP32 *index* permutations of 0..hada_n-1 (not weights).
        self.p1 = np.rint(g("hada_p1")).astype(np.int64)
        self.p2 = np.rint(g("hada_p2")).astype(np.int64)
        for name, perm in (("hada_p1", self.p1), ("hada_p2", self.p2)):
            if sorted(perm.tolist()) != list(range(self.hada_n)):
                raise ValueError(f"{name} is not a permutation of 0..{self.hada_n - 1}")

        # --- engram tables ------------------------------------------------
        # Stored [num_tables*slots, sub_dim], table-major: row = t*slots + slot.
        self.engrams = []
        for s in range(len(self.sites)):
            p = f"engram{s}."
            tables = archive.f32(p + "tables")
            self.engrams.append({
                "tables": tables.reshape(self.num_tables, self.slots, self.sub_dim),
                "key_proj": archive.f32(p + "key_proj"),
                "value_proj": archive.f32(p + "value_proj"),
                "taps": archive.f32(p + "taps"),
            })

        self.final_norm = archive.f32("final_norm")

        # --- probe heads --------------------------------------------------
        self.head_codes = tuple(int(c) for c in archive.head_codes)
        self.probe = None
        for code in self.head_codes:
            if code == 2:
                self.probe = self._load_probe("confidence_head")
            else:
                # The embedding/router heads need config fields the .cact header
                # does not carry (embedding_dim, calibration), so they are out of
                # scope for this oracle.
                raise NotImplementedError(
                    f"probe head code {code} ({HEAD_CODES.get(code)}) is not "
                    "implemented in NeedleRef")

        self.trace = None

    # -- loading helpers ---------------------------------------------------

    def _load_probe(self, key):
        g = self.archive.f32
        l1 = self.L + 1
        probes = g(f"{key}.probes")
        k = probes.shape[0] // l1
        return {
            "key": key,
            "probes": probes.reshape(l1, k, self.d),
            "gain": g(f"{key}.gain").reshape(l1, k),
            "query": g(f"{key}.query"),
            "row_bias": g(f"{key}.row_bias"),
            "proj": g(f"{key}.proj"),     # (out_dim, q*d_model)
            "bias": g(f"{key}.bias"),
        }

    # -- activation quantisation ------------------------------------------

    def _act(self, x, quant):
        """``architecture._aq``: identity when ``quant`` is off."""
        return fake_quant_act(x) if quant else np.asarray(x, dtype=np.float32)

    def _quant_query(self, q, quant):
        """``quantize.maybe_quant_query``: per-head A8, gated on ACT_BITS (8)."""
        return self._act(q, quant)

    def _quant_kv(self, z, quant):
        """``quantize.maybe_quant_kv``.

        The reference Python path runs with ``KV_BITS == 0``, so this is the
        identity; ``kv_quant=True`` models the native engine's int8 KV cache
        (per-head symmetric absmax over the head dimension, gated on the header's
        ``kv_bits == 8``). A KV-off reference is not a substitute for KV8.
        """
        if not quant or not self.kv_quant:
            return z
        bits = int(self.cfg.kv_bits)
        if bits == 8:
            return fake_quant_act(z)
        if bits == 0:
            return z
        raise NotImplementedError(
            f"kv_bits={bits} (CQ-compressed KV cache) is not implemented")

    # -- rope / masks ------------------------------------------------------

    def rope_tables(self, seq_len):
        return precompute_rope_freqs(self.qk, seq_len, float(self.cfg.rope_theta))

    def _local_mask(self, seq_len, causal):
        """Sliding-window mask + the per-layer global flag.

        ``band[t, s] = (t - s) < sliding_window`` (strict ``<``, so the window is
        exactly ``sliding_window`` keys wide).  Layers listed in
        ``global_layers`` ignore the band and attend over the full context.
        ``sliding_window == 0`` disables the whole mechanism.
        """
        sw = int(self.cfg.sliding_window or 0)
        if not sw:
            return None, None
        pos = np.arange(seq_len)
        band = (pos[:, None] - pos[None, :]) < sw
        gflags = np.array([li in tuple(self.cfg.global_layers) for li in range(self.L)],
                          dtype=bool)
        return causal & band, gflags

    # -- engram ------------------------------------------------------------

    def _engram_indices(self, tok):
        return engram_indices(tok, self.orders, self.engram_heads, self.slots,
                              self.cfg.engram_seed_heads)

    def _engram_kv(self, tok, mask, quant, trace=None):
        """Gather the engram keys and values for the whole sequence.

        Returns ``(keys, values)`` of shape ``(S, T, d_model)`` plus the raw
        ``(T, num_tables)`` indices, or ``(None, None, None)`` when the model has
        no engram.  ``mask`` is the causal (and, on the head path, padding) mask:
        it gates whole n-grams (``ngram_ok``, offset ``order-1``) and each conv
        tap (``tap_ok``, offset ``tap*max(orders)``).
        """
        if not self.engrams:
            return None, None, None
        idx = self._engram_indices(tok)
        t = tok.size
        ngram_ok = np.stack(
            [_mask_diag(mask, o - 1) for o in self.orders
             for _ in range(self.engram_heads)], axis=-1)              # (T, num_tables)
        tap_ok = np.stack(
            [_mask_diag(mask, j * max(self.orders)) for j in range(self.conv_taps)],
            axis=-1)                                                    # (T, conv_taps)
        keys, vals = [], []
        for site in self.engrams:
            tables = site["tables"]
            fetched = tables[np.arange(self.num_tables), idx]           # (T, nt, sub_dim)
            fetched = fetched * ngram_ok[..., None].astype(np.float32)
            e = fetched.reshape(t, self.num_tables * self.sub_dim)
            # C: gathered embedding is activation-quantised before the two
            # projections, exactly like every other activation.
            e = self._act(e, quant)
            k = e @ site["key_proj"].T
            v = e @ site["value_proj"].T
            taps = site["taps"]
            v = sum(taps[j] * _shift_right(v, j * self.conv_dilation)
                    * tap_ok[:, j][:, None].astype(np.float32)
                    for j in range(self.conv_taps))
            keys.append(k)
            vals.append(v)
        return (np.stack(keys, axis=0).astype(np.float32),
                np.stack(vals, axis=0).astype(np.float32), idx)

    # -- attention ---------------------------------------------------------

    def _tapped(self, z, taps, taps_ok):
        """Causal depthwise conv over time: tap 0 unshifted, tap j shifted by j.

        ``taps_ok[j]`` is the diagonal mask gate (future/pad positions) and may
        be ``None`` for tap 0.  The taps are *trained*, not identity.
        """
        out = taps[0] * z
        for j in range(1, self.taps_n):
            zj = _shift_right(z, j)
            if taps_ok[j] is not None:
                zj = zj * taps_ok[j]
            out = out + taps[j] * zj
        return out

    def _attention(self, x, li, mask, rope, taps_ok, quant, trace=None):
        w = self.layers[li]
        # (_aq of the post-norm_in activation) feeds q/k/v *and* the gate.
        xq = self._act(x, quant)
        q = xq @ w["q_proj"].T
        k = xq @ w["k_proj"].T
        v = xq @ w["v_proj"].T
        if self.taps_n:
            q = self._tapped(q, w["q_taps"], taps_ok)
            k = self._tapped(k, w["k_taps"], taps_ok)
            v = self._tapped(v, w["v_taps"], taps_ok)

        t = x.shape[0]
        # (T, H*qk) -> (H, T, qk); ZCRMSNorm and RoPE run per head.
        q = q.reshape(t, self.h, self.qk).transpose(1, 0, 2)
        k = k.reshape(t, self.kv, self.qk).transpose(1, 0, 2)
        v = v.reshape(t, self.kv, self.vd).transpose(1, 0, 2)
        q = zcrmsnorm(q, w["q_norm"])
        k = zcrmsnorm(k, w["k_norm"])
        q = apply_rope(q, rope[0], rope[1])
        k = apply_rope(k, rope[0], rope[1])
        q = self._quant_query(q, quant)
        k = self._quant_kv(k, quant)
        v = self._quant_kv(v, quant)
        if trace is not None:
            trace[f"layer{li:02d}.k_cache"] = k.transpose(1, 0, 2).copy()
            trace[f"layer{li:02d}.v_cache"] = v.transpose(1, 0, 2).copy()

        # GQA: repeat the kv heads.  Flash attention pads q/k to max(qk, v) and
        # scales q by sqrt(fused/qk), which is algebraically q.k / sqrt(qk).
        rep = self.h // self.kv
        kk = np.repeat(k, rep, axis=0) if rep > 1 else k
        vv = np.repeat(v, rep, axis=0) if rep > 1 else v
        scores = np.einsum("htd,hsd->hts", q, kk) / np.float32(math.sqrt(self.qk))
        scores = np.where(mask[None, :, :], scores, -np.inf)
        probs = _softmax(scores, axis=-1)
        out = np.einsum("hts,hsd->htd", probs, vv)          # (H, T, v_head_dim)
        out = out.transpose(1, 0, 2).reshape(t, self.h * self.vd)

        # The gate is a *pre-sigmoid logit* stored raw in the archive.
        gate = _sigmoid(xq @ w["gate_proj"].T)
        out = out * gate
        out = self._act(out, quant)
        return out @ w["out_proj"].T

    # -- Hadamard MLP ------------------------------------------------------

    def _hadamard_mlp(self, x, li):
        w = self.layers[li]
        n = self.hada_n
        # Rank-8 conditional gate: cond = 1 + softmax(x @ cond_v) @ cond_u.
        cond = 1.0 + _softmax(x @ w["cond_v"], axis=-1) @ w["cond_u"]
        pad = n - self.d
        z = np.pad(x, ((0, 0), (0, pad))) if pad else x
        z = _kron_apply(w["d1"] * z, w["w1a"], w["w1b"])[..., self.p1]
        z = _kron_apply(_silu(w["d2"] * cond * z + w["b2"]), w["w2a"], w["w2b"])[..., self.p2]
        z = _kron_apply(w["d3"] * z, w["w3a"], w["w3b"])
        return (w["d4"] * z)[..., :self.d]

    # -- one block, one lane step -----------------------------------------

    def _block(self, x, li, mask, rope, taps_ok, ek, ev, sflags, quant, trace=None):
        """``architecture.Block`` in the collapsed (T, d_model) frame.

        Returns ``block_out = attn_out + mlp(attn_out)``; every intermediate
        (including the attention sub-layer's residual sum) lands in ``trace``.

        ``trace`` (a dict, when tracing) receives every stage the C runtime
        prints, each with an unambiguous name -- see ``TRACE_STAGES`` and the
        header of the generated golden file for the definitions.
        """
        w = self.layers[li]
        if ek is not None and np.any(sflags):
            # Engram injection: cosine-like gate over RMS-normalised vectors,
            # gated per site by site_flags[layer].
            rx = rms_unit(x)
            re = rms_unit(ek)
            alpha = _sigmoid(np.einsum("td,std->st", rx, re) / np.float32(math.sqrt(self.d)))
            x = x + np.einsum("s,st,std->td", sflags.astype(np.float32), alpha, ev)

        if trace is not None:
            trace[f"layer{li:02d}.skip"] = x.copy()

        skip = x                                         # pre-attention residual
        xn = zcrmsnorm(x, w["norm_in"])
        if trace is not None:
            trace[f"layer{li:02d}.norm_in"] = xn.copy()
        mha = self._attention(xn, li, mask, rope, taps_ok, quant, trace)
        if trace is not None:
            trace[f"layer{li:02d}.mha_out"] = mha.copy()
        pn = zcrmsnorm(mha, w["post_norm"])
        if trace is not None:
            trace[f"layer{li:02d}.post_norm"] = pn.copy()
        gated = _sigmoid(np.float32(w["attn_gate"].reshape(-1)[0])) * pn
        if trace is not None:
            trace[f"layer{li:02d}.gated_attn"] = gated.copy()
        x = skip + gated
        attn_out = x
        if trace is not None:
            trace[f"layer{li:02d}.attn_out"] = attn_out.copy()

        skip = x                                         # pre-Hadamard residual
        h = zcrmsnorm(x, w["pre_hada"])
        if trace is not None:
            trace[f"layer{li:02d}.pre_hada"] = h.copy()
        h = self._hadamard_mlp(h, li)
        return skip + h

    def _advance(self, stream, li, mask, rope, taps_ok, ek, ev, sflags, quant,
                 trace=None):
        """One mHC step: pre-mix lanes, run the block, post-mix, Sinkhorn residual.

        ``pre_off``/``post_off`` bias the lane gates so that layer ``l`` prefers
        lane ``l % lanes`` (offsets +4 on the preferred lane, -4 elsewhere).
        C: the residual path uses the *pre-block* lane tensor and the block delta
        ``y = block(u) - u``.
        """
        t = stream.shape[0]
        xf = stream.astype(np.float32)
        hc = self.mhc
        # Lane-collapsed RMS-normalised view of the whole lane tensor, A8-quantised.
        nx = self._act(rms_unit(stream.reshape(t, self.nC)), quant)
        hpre = _sigmoid(hc["a_pre"][li] * (nx @ hc["phi_pre"][li])
                        + hc["b_pre"][li] + self.pre_off[li])
        u = np.einsum("tn,tnc->tc", hpre, xf).astype(np.float32)
        if trace is not None:
            trace[f"layer{li:02d}.u"] = u.copy()
        block_out = self._block(u, li, mask, rope, taps_ok, ek, ev, sflags,
                                quant, trace)
        if trace is not None:
            trace[f"layer{li:02d}.hada_out"] = block_out.copy()
        y = block_out - u
        if trace is not None:
            trace[f"layer{li:02d}.mlp_out"] = y.copy()

        hpost = 2.0 * _sigmoid(hc["a_post"][li] * (nx @ hc["phi_post"][li])
                               + hc["b_post"][li] + self.post_off[li])
        res = nx @ hc["phi_res"][li]
        hres = sinkhorn(hc["a_res"][li] * res.reshape(t, self.lanes, self.lanes)
                        + hc["b_res"][li])
        new_x = (np.einsum("tij,tjc->tic", hres, xf)
                 + hpost[:, :, None] * y[:, None, :])
        return new_x.astype(np.float32)

    # -- the stack ---------------------------------------------------------

    def _stack(self, x0, causal, local, gflags, rope, ek, ev, quant,
               trace=None, collect_hidden=False):
        t = x0.shape[0]
        # Broadcast the single embedding stream across the mHC lanes.
        x = np.broadcast_to(x0[:, None, :], (t, self.lanes, self.d)).astype(np.float32)
        hidden = []
        for li in range(self.L):
            m = local if (local is not None and not gflags[li]) else causal
            taps_ok = ([None] + [_mask_diag(m, j)[:, None].astype(np.float32)
                                 for j in range(1, self.taps_n)]) if self.taps_n else []
            xnew = self._advance(
                x, li, m, rope, taps_ok, ek, ev, self.site_flags[li], quant, trace)
            if trace is not None:
                trace[f"layer{li:02d}.lane_out"] = xnew.copy()
            x = xnew
            if collect_hidden:
                hidden.append(x.mean(axis=1))
        return x, hidden

    # -- public API --------------------------------------------------------

    def forward(self, tokens, quant=True, trace=False):
        """Run the model; return float32 logits of shape ``(T, vocab)``.

        ``quant=True`` (the mode the C runtime must match) applies the int8
        activation fake quantisation at the reference ``_aq`` sites; ``quant=False``
        keeps the dequantised CQ weights but skips every activation quantiser.

        When ``trace=True`` the named intermediates are stored in ``self.trace``
        (see :meth:`forward_traced` for a version that returns them).  The stage
        list is :data:`TRACE_GLOBAL` + per-layer :data:`TRACE_LAYER` +
        ``final_norm`` + ``logits``; see :func:`trace_keys`.  The definitions are
        reproduced verbatim in the generated golden header.
        """
        tok = _tokens(tokens)
        t = tok.size
        if t > int(self.cfg.max_seq_len):
            raise ValueError(f"sequence of {t} exceeds max_seq_len "
                             f"{self.cfg.max_seq_len}")
        tr = {} if trace else None

        x0 = self.embedding[tok] * np.float32(math.sqrt(self.d))
        if tr is not None:
            tr["embedding"] = x0.copy()

        causal = _causal_mask(t)
        local, gflags = self._local_mask(t, causal)
        rope = self.rope_tables(t)
        ek, ev, idx = self._engram_kv(tok, causal, quant)
        if tr is not None:
            tr["engram_indices"] = (idx if idx is not None
                                    else np.zeros((t, 0), dtype=np.int64)).copy()

        x, _ = self._stack(x0, causal, local, gflags, rope, ek, ev, quant, tr, False)
        xm = x.mean(axis=1)
        xf = zcrmsnorm(xm, self.final_norm)
        if tr is not None:
            tr["final_norm"] = xf.copy()

        logits = (self._act(xf, quant) @ self.head.T).astype(np.float32)
        if tr is not None:
            tr["logits"] = logits.copy()
        self.trace = tr
        return logits

    def forward_traced(self, tokens, quant=True):
        """Convenience: ``(logits, trace)``."""
        logits = self.forward(tokens, quant=quant, trace=True)
        return logits, self.trace

    def hidden_cells(self, tokens, quant=True):
        """The ``(T, L+1, d_model)`` cell stack the probe heads pool over.

        Cell 0 is the scaled embedding; cell ``l+1`` is the lane-mean of the
        lane tensor after layer ``l``.  Mask = causal AND padding (token 0), and
        ``Stack`` still applies ``cfg.sliding_window`` at non-global layers even
        though the head path passes ``window=0``.
        """
        tok = _tokens(tokens)
        t = tok.size
        x0 = self.embedding[tok] * np.float32(math.sqrt(self.d))
        keep = (tok != PAD_TOKEN_ID)
        causal = _causal_mask(t) & keep[None, :]
        local, gflags = self._local_mask(t, causal)
        rope = self.rope_tables(t)
        ek, ev, _ = self._engram_kv(tok, causal, quant)
        _, hidden = self._stack(x0, causal, local, gflags, rope, ek, ev, quant,
                                None, True)
        return np.stack([x0, *hidden], axis=1).astype(np.float32), keep

    def confidence(self, tokens, quant=True):
        """Scalar confidence-head logit for the sequence (batch 1).

        Mirrors ``SimpleAttentionNetwork.forward_confidence``: pool the hidden
        cells with learned probes, re-weight with a learned query and a per-row
        bias, project to one logit.  ``pad`` tokens are excluded from the key
        softmax.  C: this is a gather + softmax + small matmul; the probe softmax
        runs over the *time* axis, the second softmax over ``(L+1)*k``.
        """
        if self.probe is None:
            raise ValueError("archive carries no confidence head")
        cells, keep = self.hidden_cells(tokens, quant=quant)
        return float(self._probe_pool(cells, keep, self.probe, quant).reshape(-1)[0])

    def _head_matrix(self, name, w):
        """Head matrices as the engine sees them.

        C: read the CQ4 matrix from the archive and dequantise it -- do *not*
        re-quantise.  The reference training path wraps these in ``head_weight``
        (CQ4 straight-through) even at inference, which perturbs the confidence
        logit by ~3%; ``head_requant=True`` reproduces that for parity checks.
        """
        if not self.head_requant:
            return np.asarray(w, dtype=np.float32)
        bits = 4                                   # quantize.HEAD_BITS
        flat = np.asarray(w, np.float32).reshape(-1, w.shape[-1])
        idx, norms = cq_split(flat, bits, CQ_GROUP_SIZE)
        return cq_dequantize(idx, norms, w.shape[-1], bits, CQ_GROUP_SIZE).reshape(w.shape)

    def _probe_pool(self, cells, keep, head, quant):
        """``architecture.probe_pool`` + ``HeadProjection`` for one probe head."""
        cf = np.asarray(cells, dtype=np.float32)              # (T, l1, d)
        t, l1, d = cf.shape
        probes = self._head_matrix("probes", head["probes"]) if quant else head["probes"]
        query = self._head_matrix("query", head["query"]) if quant else head["query"]
        proj = self._head_matrix("proj", head["proj"]) if quant else head["proj"]
        k = probes.shape[1]
        q = query.shape[0]
        scores = np.einsum("tld,lkd->lkt", cf, probes) / np.float32(math.sqrt(d))
        scores = np.where(keep[None, None, :].astype(bool), scores, -np.inf)
        r = np.einsum("lkt,tld->lkd", _softmax(scores, axis=-1), cf)
        r = rms_unit(r) * head["gain"][:, :, None].astype(np.float32)
        u = (np.einsum("lkd,qd->qlk", r, query.astype(np.float32))
             / np.float32(math.sqrt(d)) + head["row_bias"].astype(np.float32))
        w = _softmax(u.reshape(q, l1 * k), axis=-1)
        pooled = np.einsum("qm,md->qd", w, r.reshape(l1 * k, d))
        # proj is stored [out, q*d]; bias is a pre-sigmoid-free additive bias.
        return (pooled.reshape(1, q * d) @ proj.T
                + head["bias"].reshape(1, -1)).astype(np.float32)
