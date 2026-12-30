"""Needle 3: Cactus-Compute's Laddered Simple Attention Network, ported to PyTorch/MiCo.

This implements the Needle 3 decoder and optional confidence head, using the
``.cact`` weight layout in :mod:`MiCoCact` / :mod:`MiCoCQ`. In particular:

* :class:`ZCRMSNorm` is ``(1 + scale) * x / sqrt(mean(x^2) + eps)`` with a
  zero-initialised ``scale`` -- *not* ``nn.RMSNorm``.
* RoPE is half-split (NeoX), rotating ``x[..., :half]`` against ``x[..., half:]``.
* ``attn_gate`` is a pre-sigmoid logit; the model applies ``sigmoid`` itself.
* the Hashed n-gram ("engram") lookup is a gather, so its ``engram_indices`` must
  match the reference's u32 avalanche exactly.

:meth:`SimpleAttentionNetwork.from_archive` decodes CQ weights into float32.
Set CQ widths at export with :func:`MiCoNeedleGen.export_cact`, then reload
the result to evaluate it. MiCo's generic ``set_qscheme`` uses uniform integer
quantisation, not Cactus codebooks.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from MiCoCact import CactArchive, CactConfig, ladder_order as ladder_layer_order
from MiCoCQ import CQ_GROUP_SIZE, cq_fake_quant
from MiCoModel import MiCoModel

__all__ = [
    "NeedleConfig",
    "ZCRMSNorm",
    "Engram",
    "MultiHeadAttention",
    "HadamardMLP",
    "NeedleLayer",
    "ProbeHead",
    "ConfidenceHead",
    "SimpleAttentionNetwork",
    "Needle",
    "engram_indices",
    "engram_geometry",
    "ArchiveTensorMap",
    "archive_tensor_map",
    "archive_tensor_kind",
    "ladder_layer_order",
    "ladder_order",
    "ladder_layer_indices",
    "apply_rope",
    "probe_pool",
    "load_needle_archive",
    "NeedleTiny",
    "Needle3L20",
    "Needle3L2",
]

#: defaults for a newly initialised model
ENGRAM_SUB_DIM = 128
ENGRAM_CONV_TAPS = 4
ENGRAM_SEED = 0x9E3779B9
ENGRAM_PRIME = 0x01000193
_U32 = 0xFFFFFFFF
HADA_COND_RANK = 8
_HADA_PERM_SEEDS = (11, 13)
#: probe-head matrices are Cactus-Quants 4-bit in the reference (``HEAD_BITS``)
HEAD_BITS = 4

#: optional local checkpoint, never downloaded on import
DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "needle" / "needle3.cact"


# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------


@dataclass
class NeedleConfig:
    """Geometry of a Needle 3 model; mirrors the reference ``TransformerConfig``."""

    vocab_size: int = 16384
    d_model: int = 768
    num_heads: int = 12
    num_kv_heads: int = 2
    num_layers: int = 20
    qk_head_dim: int = 48
    v_head_dim: int = 64
    max_seq_len: int = 4096
    pad_token_id: int = 0
    embedding_dim: int = 128
    embedding_probes: int = 4
    embedding_queries: int = 4
    confidence_probes: int = 4
    confidence_queries: int = 4
    router_probes: int = 4
    router_queries: int = 4
    rope_theta: float = 100000.0
    engram_orders: Tuple[int, ...] = (2, 3)
    engram_heads: int = 0  # 0 derives d_model // (len(orders) * 128)
    engram_slots: int = 18432
    engram_seed_heads: int = 0
    engram_layers: Tuple[int, ...] = (3, 7, 11, 15, 19)
    global_layers: Tuple[int, ...] = (4, 9, 14, 19)
    sliding_window: int = 1024
    mhc_lanes: int = 4
    qkv_conv_taps: int = 3
    out_vocab: int = 0  # 0 means "the whole vocabulary"
    kv_window: int = 0
    kv_bits: int = 8
    act_bits: int = 8
    #: probe heads carried by the archive (MiCoCact.HEAD_CODES keys)
    head_codes: Tuple[int, ...] = (2,)
    #: bisection order of a sliced ladder rung, empty for a full model
    ladder_order: Tuple[int, ...] = ()
    dtype: str = "float32"
    engram_conv_taps: int = ENGRAM_CONV_TAPS
    engram_conv_dilation: int = 0  # 0 derives max(engram_orders)

    def __post_init__(self):
        self.engram_orders = tuple(int(o) for o in self.engram_orders)
        self.engram_layers = tuple(int(l) for l in self.engram_layers)
        self.global_layers = tuple(int(l) for l in self.global_layers)
        self.head_codes = tuple(int(c) for c in self.head_codes)
        self.ladder_order = tuple(int(l) for l in self.ladder_order)
        if not self.out_vocab:
            self.out_vocab = self.vocab_size
        if self.head_codes not in ((), (2,)):
            raise ValueError(f"unsupported Needle probe-head codes {self.head_codes}")
        if not 0 < self.out_vocab <= self.vocab_size:
            raise ValueError("out_vocab must be within the tied embedding vocabulary")
        if self.num_kv_heads <= 0 or self.num_heads % self.num_kv_heads:
            raise ValueError("num_heads must be a multiple of num_kv_heads")
        if self.qk_head_dim <= 0 or self.qk_head_dim % 2:
            raise ValueError("RoPE requires a positive even qk_head_dim")
        if self.engram_layers and (not self.engram_orders or self.engram_conv_taps <= 0):
            raise ValueError("Engram sites require orders and convolution taps")

    @property
    def hada_n(self) -> int:
        """The padded Monarch width: ``1 << (d_model - 1).bit_length()``."""
        return 1 << (self.d_model - 1).bit_length()

    @property
    def jax_dtype(self) -> torch.dtype:
        return torch.float32

    @classmethod
    def from_cact(cls, cfg: CactConfig) -> "NeedleConfig":
        """Build a config from a parsed ``.cact`` header, checking its geometry."""
        orders = tuple(int(o) for o in cfg.engram_orders)
        heads = 0
        if orders:
            # Derive the table count from the header's own sub_dim rather than the
            # module constant: the container carries engram_sub_dim so that the
            # geometry is self-describing, and the C runtime reads it the same
            # way.  Using the constant rejects any self-consistent archive whose
            # sub_dim differs from 128 (for example a small test fixture).
            sub_dim = max(1, int(cfg.engram_sub_dim))
            heads = max(1, cfg.d_model // (len(orders) * sub_dim))
            if cfg.num_engram_tables != len(orders) * heads:
                raise ValueError(
                    f"engram tables {cfg.num_engram_tables} != "
                    f"{len(orders)} orders x {heads} heads")
            if cfg.engram_sub_dim != cfg.d_model // (len(orders) * heads):
                raise ValueError("engram sub_dim does not match the derived geometry")
        out = cls(
            vocab_size=cfg.vocab_size,
            out_vocab=cfg.out_vocab,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_kv_heads=cfg.num_kv_heads,
            num_layers=cfg.num_layers,
            qk_head_dim=cfg.qk_head_dim,
            v_head_dim=cfg.v_head_dim,
            max_seq_len=cfg.max_seq_len,
            engram_orders=orders,
            # Carry the derived head count instead of 0: engram_geometry() falls
            # back to the module constant 128 when this is 0, which would rebuild
            # a different (and for sub_dim != 128, silently scrambled) engram than
            # the header describes.
            engram_heads=heads,
            engram_slots=cfg.engram_slots,
            engram_seed_heads=cfg.engram_seed_heads,
            engram_conv_taps=cfg.engram_conv_taps,
            engram_conv_dilation=cfg.engram_conv_dilation,
            engram_layers=tuple(int(s) for s in cfg.engram_sites),
            global_layers=tuple(int(l) for l in cfg.global_layers),
            sliding_window=cfg.sliding_window,
            mhc_lanes=cfg.mhc_lanes,
            qkv_conv_taps=cfg.qkv_conv_taps,
            kv_window=cfg.kv_window,
            kv_bits=cfg.kv_bits,
            # The header is the contract for RoPE too; dropping it silently
            # defaults to 100000.0, which is invisible on the shipped archive but
            # wrong for any archive with a different theta.
            rope_theta=float(cfg.rope_theta),
        )
        if out.hada_n != cfg.hada_n:
            raise ValueError(
                f"header hada_n {cfg.hada_n} != derived {out.hada_n} for d_model {cfg.d_model}")
        return out

    @classmethod
    def from_json(cls, path: str) -> "NeedleConfig":
        """Build a config from the paired ``config.json`` (tolerant key mapping)."""
        with open(path, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        extras = raw.get("extras", {}) or {}
        engram = extras.get("engram", {}) or {}
        quant = raw.get("quantization", {}) or {}
        code_of = {"embedding": 1, "confidence": 2, "router": 3}
        heads = tuple(code_of[str(h).replace("_head", "")]
                      for h in extras.get("heads", ("confidence",)))
        return cls(
            vocab_size=int(raw.get("vocab_size", 16384)),
            out_vocab=int(raw.get("output_vocab_size", 0) or 0),
            d_model=int(raw.get("hidden_size", 768)),
            num_heads=int(raw.get("num_attention_heads", 12)),
            num_kv_heads=int(raw.get("num_key_value_heads", 2)),
            num_layers=int(raw.get("num_hidden_layers", 20)),
            qk_head_dim=int(raw.get("qk_head_dim", 48)),
            v_head_dim=int(raw.get("value_head_dim", 64)),
            max_seq_len=int(raw.get("max_position_embeddings", 4096)),
            rope_theta=float(raw.get("rope_theta", 100000.0)),
            engram_orders=tuple(engram.get("orders", (2, 3))),
            engram_slots=int(engram.get("slots", 18432)),
            engram_layers=tuple(engram.get("sites", (3, 7, 11, 15, 19))),
            global_layers=tuple(extras.get("global_attention_layers", (4, 9, 14, 19))),
            sliding_window=int(raw.get("sliding_window", 1024) or 0),
            mhc_lanes=int(extras.get("mhc_lanes", 4)),
            qkv_conv_taps=int(extras.get("qkv_conv_taps", 3)),
            kv_window=int(raw.get("kv_window", 0) or 0),
            kv_bits=int(quant.get("kv_cache_bits", 8)),
            act_bits=int(quant.get("activation_bits", 8)),
            head_codes=heads,
        )


# --------------------------------------------------------------------------
# Ladder (depth rungs)
# --------------------------------------------------------------------------


def ladder_order(spec) -> Tuple[int, ...]:
    """The ladder order of a layer count, or a sliced rung's carried order."""
    if isinstance(spec, int):
        return ladder_layer_order(spec)
    saved = tuple(getattr(spec, "ladder_order", ()) or ())
    if saved:
        if sorted(saved) != list(range(spec.num_layers)):
            raise ValueError(f"ladder_order {saved} is not a permutation of "
                             f"{spec.num_layers} blocks")
        return saved
    return ladder_layer_order(spec.num_layers)


def ladder_layer_indices(spec, depth: int) -> Tuple[int, ...]:
    """Stable, nested original-layer indices for a depth rung."""
    num_layers = spec if isinstance(spec, int) else spec.num_layers
    if not 2 <= depth <= num_layers:
        raise ValueError(f"ladder depth must be in [2, {num_layers}], got {depth}")
    return tuple(sorted(ladder_order(spec)[:depth]))


# --------------------------------------------------------------------------
# Small numeric helpers
# --------------------------------------------------------------------------


def _shift_right(x: torch.Tensor, offset: int) -> torch.Tensor:
    """Zero-fill the front of axis 1 and truncate back to the original length."""
    if offset == 0:
        return x
    if offset >= x.shape[1]:
        return torch.zeros_like(x)
    pad_shape = list(x.shape)
    pad_shape[1] = offset
    pad = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
    return torch.cat([pad, x[:, : x.shape[1] - offset]], dim=1)


def _mask_diag(mask: torch.Tensor, offset: int) -> torch.Tensor:
    """``mask[b, t, t - offset]`` for every query position ``t``.

    Used to gate the shifted causal conv taps and the engram n-gram windows.
    """
    m = mask[:, 0]
    T = m.shape[-1]
    if offset >= T:
        return torch.zeros(m.shape[:-2] + (T,), dtype=m.dtype, device=m.device)
    d = torch.diagonal(m, offset=-offset, dim1=-2, dim2=-1)
    if offset == 0:
        return d
    return F.pad(d, (offset, 0))


def _rms_unit(x: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """``x / sqrt(mean(x^2) + eps)`` without the ``(1 + scale)`` of ZCRMSNorm."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + epsilon)


def _sinkhorn(logits: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """20 log-domain Sinkhorn iterations, exactly as the reference normalises mHC."""
    log_k = logits
    for _ in range(iters):
        log_k = log_k - torch.logsumexp(log_k, dim=-1, keepdim=True)
        log_k = log_k - torch.logsumexp(log_k, dim=-2, keepdim=True)
    return torch.exp(log_k)


def _walsh_matrix(n: int) -> torch.Tensor:
    """Normalised Sylvester/Hadamard matrix of size ``n`` (a power of two)."""
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return torch.as_tensor(h / math.sqrt(n))


def _hada_blocks(n: int) -> Tuple[int, int]:
    """The two Monarch factor sizes: for 1024 that is ``(32, 32)``."""
    b = 1 << ((n - 1).bit_length() // 2)
    return b, n // b


def _hada_perms(n: int, split: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """The reference's two seeded permutations (used for a freshly built model)."""
    if split:
        h = n // 2
        return tuple(np.concatenate([np.random.RandomState(s).permutation(h),
                                     h + np.random.RandomState(s + 977).permutation(h)])
                     for s in _HADA_PERM_SEEDS)
    return tuple(np.random.RandomState(s).permutation(n) for s in _HADA_PERM_SEEDS)


def _kron_apply(z: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The Monarch application of two factors: ``...ij, ik, jl -> ...kl``."""
    lead = z.shape[:-1]
    z = z.reshape(*lead, a.shape[0], b.shape[0])
    z = torch.einsum("...ij,ik,jl->...kl", z, a, b)
    return z.reshape(*lead, a.shape[0] * b.shape[0])


def _fake_quant(x: torch.Tensor, group_size: Optional[int] = None,
                bits: int = 8) -> torch.Tensor:
    """Per-group symmetric int fake quantisation, forward value = quantised."""
    if group_size is None:
        group_size = x.shape[-1]
    qmax = 2 ** (bits - 1) - 1
    D = x.shape[-1]
    pad = (-D) % group_size
    xp = F.pad(x, (0, pad)) if pad else x
    g = xp.reshape(*xp.shape[:-1], -1, group_size).float()
    absmax = g.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(absmax > 0, absmax / qmax, torch.ones_like(absmax))
    q = torch.clamp(torch.round(g / scale), -qmax - 1, qmax) * scale
    q = q.reshape(xp.shape).to(x.dtype)
    if pad:
        q = q[..., :D]
    return q


def _aq(x: torch.Tensor, quant: bool, bits: int = 8) -> torch.Tensor:
    """The reference ``_aq``: int8 activation fake quantisation when enabled."""
    return _fake_quant(x, None, bits) if quant else x


def _cq_ste(w: torch.Tensor, bits: int = 4, group: int = CQ_GROUP_SIZE) -> torch.Tensor:
    """Cactus-Quants round trip wrapped in a straight-through estimator."""
    flat = w.reshape(-1, w.shape[-1])
    q = cq_fake_quant(flat, bits, group).reshape(w.shape)
    return w + (q - w).detach()


def _head_weight(w: torch.Tensor, quant: bool, bits: int = HEAD_BITS) -> torch.Tensor:
    """Probe-head matrices are CQ4 in the shipped archive (``head_weight``)."""
    return _cq_ste(w, bits) if quant else w


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split (NeoX) RoPE: rotate ``x[..., :half]`` against ``x[..., half:]``."""
    T = x.shape[2]
    half = x.shape[-1] // 2
    cos = cos[:T][None, None, :, :]
    sin = sin[:T][None, None, :, :]
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def precompute_rope_freqs(head_dim: int, seq_len: int,
                          theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """``(cos, sin)`` of shape ``[seq_len, head_dim // 2]``."""
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(seq_len).float()
    angles = torch.outer(t, freqs)
    return torch.cos(angles), torch.sin(angles)


def repeat_kv(x: torch.Tensor, repeats: int) -> torch.Tensor:
    """GQA expansion along the head axis, matching ``jnp.repeat(..., axis=1)``."""
    if repeats == 1:
        return x
    return x.repeat_interleave(repeats, dim=1)


def make_causal_mask(seq_len: int) -> torch.Tensor:
    return torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))[None, None]


def make_padding_mask(tokens: torch.Tensor, pad_token_id: int) -> torch.Tensor:
    return (tokens != pad_token_id)[:, None, None, :]


# --------------------------------------------------------------------------
# Engram (hashed n-gram memory)
# --------------------------------------------------------------------------


def engram_geometry(config: NeedleConfig) -> Tuple[Tuple[int, ...], int, int]:
    """``(orders, heads, sub_dim)`` for the engram sites."""
    orders = tuple(config.engram_orders)
    if not orders:
        return (), 0, 0
    heads = config.engram_heads or max(1, config.d_model // (len(orders) * ENGRAM_SUB_DIM))
    if config.d_model % (len(orders) * heads):
        raise ValueError("Engram tables must span d_model exactly")
    sub_dim = config.d_model // (len(orders) * heads)
    return orders, heads, sub_dim


def engram_indices(tokens: torch.Tensor, orders: Sequence[int], heads: int,
                   slots: int, seed_heads: int = 0) -> torch.Tensor:
    """Positional hash of every n-gram, one column per (order, head) table.

    Mirrors the reference u32 avalanche exactly::

        seed = 0x9E3779B9 * (oi * stride + h + 1)
        acc  = (acc ^ (tokens >> j)) * 0x01000193  for j in 0..order-1
        acc ^= acc >> 15
        idx  = acc % slots
    """
    u = tokens.to(torch.int64) & _U32
    stride = seed_heads or heads
    idx: List[torch.Tensor] = []
    for oi, order in enumerate(orders):
        for h in range(heads):
            seed = (ENGRAM_SEED * (oi * stride + h + 1)) & _U32
            acc = torch.full_like(u, seed)
            for j in range(order):
                acc = ((acc ^ _shift_right(u, j)) * ENGRAM_PRIME) & _U32
            acc = acc ^ (acc >> 15)
            idx.append(acc % slots)
    return torch.stack(idx, dim=-1)


class Engram(nn.Module):
    """Hashed n-gram gather plus key/value projections and causal value taps."""

    def __init__(self, d_model: int, num_tables: int, slots: int, sub_dim: int,
                 conv_dilation: int, conv_taps: int = ENGRAM_CONV_TAPS):
        super().__init__()
        self.d_model = d_model
        self.num_tables = num_tables
        self.slots = slots
        self.sub_dim = sub_dim
        self.conv_dilation = conv_dilation
        self.conv_taps = conv_taps
        self.embedding = nn.Parameter(torch.empty(num_tables, slots, sub_dim))
        self.key_proj = nn.Linear(d_model, d_model, bias=False)
        self.value_proj = nn.Linear(d_model, d_model, bias=False)
        self.taps = nn.Parameter(torch.zeros(conv_taps, d_model))

    def forward(self, indices: torch.Tensor, ngram_ok: torch.Tensor,
                tap_ok: torch.Tensor, quant: bool = False
                ) -> Tuple[torch.Tensor, torch.Tensor]:
        rows = torch.arange(self.num_tables, device=indices.device)
        fetched = self.embedding[rows, indices]  # [B, T, tables, sub_dim]
        fetched = fetched * ngram_ok[..., None]
        e = fetched.reshape(*indices.shape[:2], self.num_tables * self.sub_dim)
        e = _aq(e, quant)
        k = self.key_proj(e)
        v = self.value_proj(e)
        v = sum(self.taps[j] * _shift_right(v, j * self.conv_dilation)
                * tap_ok[j][..., None] for j in range(self.conv_taps))
        return k, v


# --------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------


class ZCRMSNorm(nn.Module):
    """Zero-centred RMSNorm: ``(1 + scale) * x / sqrt(mean(x^2) + eps)``.

    ``scale`` is a learned parameter initialised to zeros, so a fresh layer is an
    exact RMS unit.  The ``1 +`` and the zero init both matter: the shipped
    ``norm_in`` scales are negative, giving ``(1 + scale) < 0``.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.sqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return (1.0 + self.scale) * x / rms


class MultiHeadAttention(nn.Module):
    """GQA with per-head ZCRMSNorm, half-split RoPE, causal q/k/v taps and a gate."""

    def __init__(self, config: NeedleConfig):
        super().__init__()
        self.config = config
        self.num_heads = config.num_heads
        self.num_kv_heads = config.num_kv_heads
        self.qk_head_dim = config.qk_head_dim
        self.v_head_dim = config.v_head_dim
        self.d_model = config.d_model
        self.out_dim = config.num_heads * config.v_head_dim
        self.qkv_conv_taps = config.qkv_conv_taps

        self.q_proj = nn.Linear(config.d_model, config.num_heads * config.qk_head_dim,
                                bias=False)
        self.k_proj = nn.Linear(config.d_model, config.num_kv_heads * config.qk_head_dim,
                                bias=False)
        self.v_proj = nn.Linear(config.d_model, config.num_kv_heads * config.v_head_dim,
                                bias=False)
        if self.qkv_conv_taps:
            self.q_taps = nn.Parameter(torch.zeros(self.qkv_conv_taps,
                                                   config.num_heads * config.qk_head_dim))
            self.k_taps = nn.Parameter(torch.zeros(self.qkv_conv_taps,
                                                   config.num_kv_heads * config.qk_head_dim))
            self.v_taps = nn.Parameter(torch.zeros(self.qkv_conv_taps,
                                                   config.num_kv_heads * config.v_head_dim))
        else:
            self.register_parameter("q_taps", None)
            self.register_parameter("k_taps", None)
            self.register_parameter("v_taps", None)
        self.q_norm = ZCRMSNorm(config.qk_head_dim)
        self.k_norm = ZCRMSNorm(config.qk_head_dim)
        self.gate_proj = nn.Linear(config.d_model, self.out_dim, bias=False)
        self.out_proj = nn.Linear(self.out_dim, config.d_model, bias=False)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor],
                cos: torch.Tensor, sin: torch.Tensor,
                quant: bool = False, kv_quant: bool = False) -> torch.Tensor:
        B, T, _ = x.shape
        qk_hd, v_hd = self.qk_head_dim, self.v_head_dim

        x = _aq(x, quant, self.config.act_bits)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        if self.qkv_conv_taps:
            tap_ok = [None] + [
                (_mask_diag(mask, j)[..., None] if mask is not None else None)
                for j in range(1, self.qkv_conv_taps)
            ]

            def tapped(z: torch.Tensor, j: int) -> torch.Tensor:
                shifted = _shift_right(z, j)
                return shifted if tap_ok[j] is None else shifted * tap_ok[j]

            q = sum(self.q_taps[j] * tapped(q, j) for j in range(self.qkv_conv_taps))
            k = sum(self.k_taps[j] * tapped(k, j) for j in range(self.qkv_conv_taps))
            v = sum(self.v_taps[j] * tapped(v, j) for j in range(self.qkv_conv_taps))

        q = q.reshape(B, T, self.num_heads, qk_hd).transpose(1, 2)
        k = k.reshape(B, T, self.num_kv_heads, qk_hd).transpose(1, 2)
        v = v.reshape(B, T, self.num_kv_heads, v_hd).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # The historical Python reference used A8 with float K/V. The ROW
        # runtime also quantises each K/V head independently before GQA.
        if quant:
            q = _fake_quant(q, q.shape[-1], 8)
            if kv_quant and self.config.kv_bits:
                if self.config.kv_bits != 8:
                    raise ValueError(f"unsupported kv_bits={self.config.kv_bits}; expected 8")
                k = _fake_quant(k, qk_hd, 8)
                v = _fake_quant(v, v_hd, 8)

        # Standard (non-flash) path; it computes the same thing as the fused
        # branch, which scales q by sqrt(fused_hd / qk_hd) then by 1/sqrt(fused_hd).
        repeats = self.num_heads // self.num_kv_heads
        k = repeat_kv(k, repeats)
        v = repeat_kv(v, repeats)
        scale = math.sqrt(qk_hd)
        attn = torch.matmul(q, k.transpose(-2, -1)) / scale
        if mask is not None:
            attn = attn.masked_fill(~mask.bool(), torch.finfo(attn.dtype).min)
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).reshape(B, T, self.out_dim)

        gate = torch.sigmoid(self.gate_proj(x))
        out = out * gate
        out = _aq(out, quant, self.config.act_bits)
        return self.out_proj(out)


# --------------------------------------------------------------------------
# Hadamard (Monarch) MLP
# --------------------------------------------------------------------------


class HadamardMLP(nn.Module):
    """The FFN replacement: three Monarch factor pairs and a rank-8 gate.

    ``z = d1*z -> p1 -> silu(d2*cond*z + b2) -> p2 -> d3*z -> d4*z`` where
    ``cond = 1 + softmax(x @ cond_v) @ cond_u`` and each ``->`` is a Monarch
    application of a 32x32 (or ``_hada_blocks``) factor pair.
    """

    def __init__(self, config: NeedleConfig):
        super().__init__()
        self.config = config
        self.d_model = config.d_model
        n = config.hada_n
        ba, bb = _hada_blocks(n)
        self.hada_n = n
        self.ba = ba
        self.bb = bb
        self.d1 = nn.Parameter(torch.ones(n))
        self.d2 = nn.Parameter(torch.ones(n))
        self.b2 = nn.Parameter(torch.zeros(n))
        self.d3 = nn.Parameter(torch.ones(n))
        self.d4 = nn.Parameter(torch.full((n,), 0.02))
        for s in (1, 2, 3):
            self.register_parameter(f"w{s}a",
                                    nn.Parameter(_walsh_matrix(ba).clone()))
            self.register_parameter(f"w{s}b",
                                    nn.Parameter(_walsh_matrix(bb).clone()))
        self.cond_v = nn.Parameter(torch.empty(config.d_model, HADA_COND_RANK))
        self.cond_u = nn.Parameter(torch.zeros(HADA_COND_RANK, n))

    def forward(self, x: torch.Tensor, p1: torch.Tensor,
                p2: torch.Tensor) -> torch.Tensor:
        n = self.hada_n
        cond = 1.0 + F.softmax(x @ self.cond_v, dim=-1) @ self.cond_u
        pad = n - self.d_model
        z = F.pad(x, (0, pad)) if pad else x
        z = _kron_apply(self.d1 * z, self.w1a, self.w1b)[..., p1]
        z = _kron_apply(F.silu(self.d2 * cond * z + self.b2),
                        self.w2a, self.w2b)[..., p2]
        z = _kron_apply(self.d3 * z, self.w3a, self.w3b)
        return (self.d4 * z)[..., : self.d_model]


# --------------------------------------------------------------------------
# mHC block and the per-layer stack
# --------------------------------------------------------------------------


class _MHCParams(nn.Module):
    """Per-layer multi-lane hyper-connection parameters.

    ``phi_pre``/``phi_post`` map ``nC = lanes * d_model`` to ``lanes`` and
    ``phi_res`` to ``lanes * lanes``; the archive stores them batched as
    ``[L * lanes, nC]`` / ``[L * lanes * lanes, nC]`` and the loader splits rows.
    """

    def __init__(self, config: NeedleConfig, lane: int):
        super().__init__()
        n = config.mhc_lanes
        nC = n * config.d_model
        self.lanes = n
        self.phi_pre = nn.Linear(nC, n, bias=False)
        self.phi_post = nn.Linear(nC, n, bias=False)
        self.phi_res = nn.Linear(nC, n * n, bias=False)
        self.b_pre = nn.Parameter(torch.zeros(n))
        self.b_post = nn.Parameter(torch.zeros(n))
        self.b_res = nn.Parameter(4.0 * torch.eye(n))
        self.a_pre = nn.Parameter(torch.full((1,), 0.01))
        self.a_post = nn.Parameter(torch.full((1,), 0.01))
        self.a_res = nn.Parameter(torch.full((1,), 0.01))
        lane_onehot = torch.eye(n)[lane]
        self.register_buffer("pre_off", 8 * lane_onehot - 4, persistent=False)
        self.register_buffer("post_off", -4 * (1 - lane_onehot), persistent=False)


class NeedleLayer(nn.Module):
    """One mHC block: lane mixing around a ZCRMSNorm/attention/HadamardMLP block."""

    def __init__(self, config: NeedleConfig, lane: int):
        super().__init__()
        self.config = config
        self.mhc = _MHCParams(config, lane)
        self.norm_in = ZCRMSNorm(config.d_model)
        self.self_attn = MultiHeadAttention(config)
        self.post_norm = ZCRMSNorm(config.d_model)
        self.attn_gate = nn.Parameter(torch.zeros(1))
        self.pre_hada = ZCRMSNorm(config.d_model)
        self.hadamard_mlp = HadamardMLP(config)

    def _block(self, x: torch.Tensor, mask: Optional[torch.Tensor],
               cos: torch.Tensor, sin: torch.Tensor,
               site_flags: Optional[torch.Tensor],
               engram_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
               p1: torch.Tensor, p2: torch.Tensor, quant: bool,
               kv_quant: bool, *, cross=None) -> torch.Tensor:
        if engram_kv is not None:
            ek, ev = engram_kv
            alpha = torch.sigmoid(
                torch.einsum("btd,sbtd->sbt", _rms_unit(x), _rms_unit(ek))
                / math.sqrt(self.config.d_model))
            x = x + torch.einsum("s,sbt,sbtd->btd", site_flags, alpha, ev.float())

        skip = x
        h = self.norm_in(x)
        h = self.self_attn(h, mask, cos, sin, quant, kv_quant)
        h = self.post_norm(h)
        x = skip + torch.sigmoid(self.attn_gate) * h

        # Audio conditions each block here, inside the shared mHC residual.
        # Pass projected K/V per request; do not store input state on the layer.
        if cross is not None:
            attention, memory = cross
            x = attention(x, memory)

        skip = x
        h = self.pre_hada(x)
        h = self.hadamard_mlp(h, p1, p2)
        return skip + h

    def forward(self, stream: torch.Tensor, mask: Optional[torch.Tensor],
                cos: torch.Tensor, sin: torch.Tensor,
                site_flags: Optional[torch.Tensor],
                engram_kv: Optional[Tuple[torch.Tensor, torch.Tensor]],
                p1: torch.Tensor, p2: torch.Tensor, quant: bool, kv_quant: bool = False,
                **block_kwargs
                ) -> torch.Tensor:
        B, T, n, C = stream.shape
        xf = stream.float()
        nx = _aq(_rms_unit(stream.reshape(B, T, n * C)), quant, self.config.act_bits)
        hpre = torch.sigmoid(self.mhc.a_pre * self.mhc.phi_pre(nx)
                             + self.mhc.b_pre + self.mhc.pre_off)
        u = torch.einsum("btn,btnc->btc", hpre, xf)
        y = self._block(u, mask, cos, sin, site_flags, engram_kv, p1, p2, quant,
                        kv_quant, **block_kwargs) - u
        hpost = 2.0 * torch.sigmoid(self.mhc.a_post * self.mhc.phi_post(nx)
                                    + self.mhc.b_post + self.mhc.post_off)
        res = self.mhc.phi_res(nx)
        hres = _sinkhorn(self.mhc.a_res * res.reshape(B, T, n, n) + self.mhc.b_res)
        return (torch.einsum("btij,btjc->btic", hres, xf)
                + hpost[..., None] * y[:, :, None, :])


# --------------------------------------------------------------------------
# Probe heads
# --------------------------------------------------------------------------


def probe_pool(cells: torch.Tensor, keep: Optional[torch.Tensor],
               probes: torch.Tensor, gain: torch.Tensor, query: torch.Tensor,
               bias: torch.Tensor, row_keep: Optional[torch.Tensor] = None
               ) -> torch.Tensor:
    """Two-stage probe attention over the per-layer hidden cells."""
    cf = cells.float()
    b, t, l1, d = cf.shape
    k = probes.shape[1]
    q = query.shape[0]
    scores = torch.einsum("btld,lkd->blkt", cf, probes.float()) / math.sqrt(d)
    if keep is not None:
        scores = scores.masked_fill((keep <= 0)[:, None, None, :], float("-inf"))
    r = torch.einsum("blkt,btld->blkd", F.softmax(scores, dim=-1), cf)
    r = _rms_unit(r) * gain.float()[None, :, :, None]
    u = (torch.einsum("blkd,qd->bqlk", r, query.float()) / math.sqrt(d)
         + bias.float()[None])
    if row_keep is not None:
        u = u.masked_fill((row_keep <= 0)[None, None, :, None], float("-inf"))
    w = F.softmax(u.reshape(b, q, l1 * k), dim=-1)
    return torch.einsum("bqm,bmd->bqd", w, r.reshape(b, l1 * k, d)).reshape(b, q * d)


class HeadProjection(nn.Linear):
    """Probe-head output projection; a plain Linear so MiCo can quantise it."""


class ProbeHead(nn.Module):
    """A probe head: pooled cells -> :class:`HeadProjection` -> float32 logits."""

    key = "probe_head"
    code = 0
    out_dim = 0

    def __init__(self, config: NeedleConfig):
        super().__init__()
        name = self.key.removesuffix("_head")
        self.config = config
        self.l1 = config.num_layers + 1
        self.num_probes = int(getattr(config, f"{name}_probes"))
        self.num_queries = int(getattr(config, f"{name}_queries"))
        d = config.d_model
        self.probes = nn.Parameter(torch.empty(self.l1, self.num_probes, d))
        self.gain = nn.Parameter(torch.ones(self.l1, self.num_probes))
        self.query = nn.Parameter(torch.empty(self.num_queries, d))
        self.row_bias = nn.Parameter(torch.zeros(self.num_queries, self.l1,
                                                 self.num_probes))
        self.proj = HeadProjection(self.num_queries * d, self.out_dim, bias=True)

    def pooled(self, cells: torch.Tensor, keep: Optional[torch.Tensor],
               row_keep: Optional[torch.Tensor], quant: bool = False) -> torch.Tensor:
        return probe_pool(cells, keep,
                          _head_weight(self.probes, quant),
                          self.gain,
                          _head_weight(self.query, quant),
                          self.row_bias, row_keep)

    def forward(self, cells: torch.Tensor, keep: Optional[torch.Tensor] = None,
                row_keep: Optional[torch.Tensor] = None,
                quant: bool = False) -> torch.Tensor:
        pooled = self.pooled(cells, keep, row_keep, quant)
        proj = self.proj
        if quant and type(proj) is HeadProjection:
            # The reference also CQ-quantises the head kernel (head_weight with
            # reduce_second_last).  Once set_qscheme has swapped the projection
            # for a BitLinear that layer quantises its own weight, so only the
            # plain module needs the explicit round trip here.
            kernel = _head_weight(proj.weight, True, HEAD_BITS)
            return F.linear(pooled, kernel, proj.bias).float()
        return proj(pooled).float()


class ConfidenceHead(ProbeHead):
    """The head the shipped ``needle3.cact`` carries (manifest code 2)."""

    key = "confidence_head"
    code = 2
    out_dim = 1


HEAD_CLASSES = {cls.code: cls for cls in (ConfidenceHead,)}


# --------------------------------------------------------------------------
# Archive <-> model mapping (single source of truth)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ArchiveTensorMap:
    """One ``.cact`` record and the model tensor(s) it maps onto.

    :func:`archive_tensor_map` returns the ordered list of these, and it is the
    *only* description of the archive/model relationship: both
    :meth:`SimpleAttentionNetwork._load_archive` and the exporter in
    ``MiCoNeedleGen`` drive their work from it, so the two cannot drift apart.

    ``archive`` and ``parameter`` are name templates.  ``{layer}`` is the
    *source* block index of a per-block record, ``{i}`` the model block index,
    ``{site}`` the source engram ordinal and ``{s}`` the model engram ordinal.
    ``expand`` says how one record fans out onto the model:

    * ``"layer"``  -- one model tensor per block (archive has ``{layer}``)
    * ``"stack"``  -- one record aggregating every block's model tensor
    * ``"site"``   -- one model tensor per engram site
    * ``"global"`` -- exactly one model tensor

    ``op`` names the transform half that is not a plain copy; ``dtype`` is the
    archive dtype the record must carry; ``cq_module`` is the ``cq_bits`` key
    template for a Cactus-Quants record and ``default_bits`` its width when the
    model carries no explicit policy.
    """

    archive: str
    parameter: str
    dtype: str
    op: str
    expand: str = "global"
    kind: str = "other"
    cq_module: str = ""
    default_bits: int = 0


#: per-block records: ``(archive suffix, model sub-path, dtype, cq module
#: sub-path, default bits)``.  The three conv-tap entries are emitted only when
#: the model has ``qkv_conv_taps``.
_PER_LAYER_TABLE = (
    ("norm_in", "norm_in.scale", "fp16", "", 0),
    ("q_proj", "self_attn.q_proj.weight", "cq", "self_attn.q_proj", 2),
    ("k_proj", "self_attn.k_proj.weight", "cq", "self_attn.k_proj", 2),
    ("v_proj", "self_attn.v_proj.weight", "cq", "self_attn.v_proj", 2),
    ("q_taps", "self_attn.q_taps", "fp16", "", 0),
    ("k_taps", "self_attn.k_taps", "fp16", "", 0),
    ("v_taps", "self_attn.v_taps", "fp16", "", 0),
    ("q_norm", "self_attn.q_norm.scale", "fp16", "", 0),
    ("k_norm", "self_attn.k_norm.scale", "fp16", "", 0),
    ("gate_proj", "self_attn.gate_proj.weight", "cq", "self_attn.gate_proj", 2),
    ("out_proj", "self_attn.out_proj.weight", "cq", "self_attn.out_proj", 2),
    ("post_norm", "post_norm.scale", "fp16", "", 0),
    ("attn_gate", "attn_gate", "fp16", "", 0),
    ("pre_hada", "pre_hada.scale", "fp16", "", 0),
    ("d1", "hadamard_mlp.d1", "fp16", "", 0),
    ("d2", "hadamard_mlp.d2", "fp16", "", 0),
    ("b2", "hadamard_mlp.b2", "fp16", "", 0),
    ("d3", "hadamard_mlp.d3", "fp16", "", 0),
    ("d4", "hadamard_mlp.d4", "fp16", "", 0),
    ("w1a", "hadamard_mlp.w1a", "fp16", "", 0),
    ("w1b", "hadamard_mlp.w1b", "fp16", "", 0),
    ("w2a", "hadamard_mlp.w2a", "fp16", "", 0),
    ("w2b", "hadamard_mlp.w2b", "fp16", "", 0),
    ("w3a", "hadamard_mlp.w3a", "fp16", "", 0),
    ("w3b", "hadamard_mlp.w3b", "fp16", "", 0),
    ("cond_v", "hadamard_mlp.cond_v", "fp16", "", 0),
    ("cond_u", "hadamard_mlp.cond_u", "fp16", "", 0),
)

_HADAMARD_SUFFIXES = frozenset(
    {"pre_hada", "d1", "d2", "b2", "d3", "d4", "w1a", "w1b", "w2a", "w2b",
     "w3a", "w3b", "cond_v", "cond_u"})

#: size-accounting bucket of every archive tensor
ARCHIVE_KINDS = ("attention", "hadamard", "mhc", "engram", "embedding", "head", "other")


def archive_tensor_kind(name: str) -> str:
    """Bucket an archive tensor name for the size report."""
    for entry in ("embedding", "mhc_", "engram", "heads.", "tokenizer"):
        if name.startswith(entry):
            return {"embedding": "embedding", "mhc_": "mhc", "engram": "engram",
                    "heads.": "head", "tokenizer": "other"}[entry]
    if "_head." in name:
        return "head"
    suffix = name.rsplit(".", 1)[-1]
    if suffix in _HADAMARD_SUFFIXES or name.startswith("hada_p"):
        return "hadamard"
    if name == "final_norm":
        return "head"
    return "attention"


def archive_tensor_map(config: NeedleConfig) -> List[ArchiveTensorMap]:
    """Ordered archive-record to model-tensor mapping for a Needle 3 model.

    The archive names this produces for a full model are exactly
    :func:`MiCoCact.tensor_names`, in the same order; the exporter asserts that,
    so no archive position can silently go unfilled.
    """
    entries: List[ArchiveTensorMap] = [
        ArchiveTensorMap("embedding", "embedding.weight", "cq", "direct",
                         "global", "embedding", "embedding", 4),
    ]
    has_taps = bool(int(config.qkv_conv_taps or 0))
    for suffix, path, dtype, cqmod, dbits in _PER_LAYER_TABLE:
        if suffix in ("q_taps", "k_taps", "v_taps") and not has_taps:
            continue
        entries.append(ArchiveTensorMap(
            f"layer{{layer:02d}}.{suffix}", f"layers.{{i}}.{path}", dtype, "direct",
            "layer", "hadamard" if suffix in _HADAMARD_SUFFIXES else "attention",
            f"layers.{{i}}.{cqmod}" if cqmod else "", dbits))

    for name, op in (("mhc_a_pre", "mhc_a"), ("mhc_a_post", "mhc_a"),
                     ("mhc_a_res", "mhc_a"), ("mhc_b_pre", "mhc_b"),
                     ("mhc_b_post", "mhc_b"), ("mhc_b_res", "mhc_b")):
        entries.append(ArchiveTensorMap(name, f"layers.{{i}}.mhc.{name[4:]}", "fp16",
                                        op, "stack", "mhc"))
    for name in ("mhc_phi_pre", "mhc_phi_post", "mhc_phi_res"):
        entries.append(ArchiveTensorMap(
            name, f"layers.{{i}}.mhc.{name[4:]}.weight", "cq", "mhc_phi", "stack",
            "mhc", f"layers.{{i}}.mhc.{name[4:]}", HEAD_BITS))
    entries.append(ArchiveTensorMap("hada_p1", "hada_p1", "fp32", "hada",
                                    "global", "hadamard"))
    entries.append(ArchiveTensorMap("hada_p2", "hada_p2", "fp32", "hada",
                                    "global", "hadamard"))

    for suffix, param, dtype, op, cqmod in (
            ("tables", "engrams.{s}.embedding", "cq", "engram_tables",
             "engrams.{s}.embedding"),
            ("key_proj", "engrams.{s}.key_proj.weight", "cq", "direct",
             "engrams.{s}.key_proj"),
            ("value_proj", "engrams.{s}.value_proj.weight", "cq", "direct",
             "engrams.{s}.value_proj"),
            ("taps", "engrams.{s}.taps", "fp16", "direct", "")):
        entries.append(ArchiveTensorMap(
            f"engram{{site}}.{suffix}", param, dtype, op, "site", "engram",
            cqmod, 2 if dtype == "cq" else 0))

    entries.append(ArchiveTensorMap("final_norm", "final_norm.scale", "fp16",
                                    "direct", "global", "head"))
    if config.head_codes:
        entries.append(ArchiveTensorMap("heads.manifest", "heads_manifest", "fp16",
                                        "manifest", "global", "head"))
    for code in config.head_codes:
        cls = HEAD_CLASSES.get(int(code))
        if cls is None:
            raise ValueError(f"unsupported probe-head code {code}")
        key = cls.key
        entries += [
            ArchiveTensorMap(f"{key}.probes", f"heads.{key}.probes", "cq",
                             "head_probes", "global", "head",
                             f"heads.{key}.probes", HEAD_BITS),
            ArchiveTensorMap(f"{key}.gain", f"heads.{key}.gain", "fp16",
                             "head_gain", "global", "head"),
            ArchiveTensorMap(f"{key}.query", f"heads.{key}.query", "cq", "direct",
                             "global", "head", f"heads.{key}.query", HEAD_BITS),
            ArchiveTensorMap(f"{key}.row_bias", f"heads.{key}.row_bias", "fp16",
                             "head_row_bias", "global", "head"),
            ArchiveTensorMap(f"{key}.proj", f"heads.{key}.proj.weight", "cq", "direct",
                             "global", "head", f"heads.{key}.proj", HEAD_BITS),
            ArchiveTensorMap(f"{key}.bias", f"heads.{key}.proj.bias", "fp16", "direct",
                             "global", "head"),
        ]
    entries.append(ArchiveTensorMap("tokenizer", "", "raw", "raw", "global", "raw"))
    return entries


# --------------------------------------------------------------------------
# The network
# --------------------------------------------------------------------------


class SimpleAttentionNetwork(MiCoModel):
    """Needle 3: embeddings, the mHC stack, ``final_norm`` and a tied output head.

    ``n_layers`` counts generic MiCo quantisable layers, not decoder blocks or
    physical CQ records. See :func:`archive_tensor_map` for the CQ mapping.
    """

    def __init__(self, config: Optional[NeedleConfig] = None, **kwargs):
        super().__init__()
        self.config = config if config is not None else NeedleConfig(**kwargs)
        cfg = self.config

        self.embedding = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.embed_scale = math.sqrt(cfg.d_model)
        self.layers = nn.ModuleList(
            NeedleLayer(cfg, layer % cfg.mhc_lanes) for layer in range(cfg.num_layers))
        self.final_norm = ZCRMSNorm(cfg.d_model)

        orders, heads, sub_dim = engram_geometry(cfg)
        self.engrams = nn.ModuleList(
            Engram(cfg.d_model, len(orders) * heads, cfg.engram_slots, sub_dim,
                   cfg.engram_conv_dilation or max(orders), cfg.engram_conv_taps)
            for _ in cfg.engram_layers)

        self.heads = nn.ModuleDict()
        for code in cfg.head_codes:
            cls = HEAD_CLASSES.get(int(code))
            if cls is None:
                raise ValueError(f"unsupported probe-head code {code}")
            self.heads[cls.key] = cls(cfg)

        p1, p2 = _hada_perms(cfg.hada_n)
        self.register_buffer("hada_p1", torch.as_tensor(p1, dtype=torch.long),
                             persistent=False)
        self.register_buffer("hada_p2", torch.as_tensor(p2, dtype=torch.long),
                             persistent=False)
        cos, sin = precompute_rope_freqs(cfg.qk_head_dim, cfg.max_seq_len,
                                         cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        if cfg.head_codes:
            self.register_buffer("heads_manifest",
                                 torch.as_tensor(cfg.head_codes, dtype=torch.long),
                                 persistent=False)

        num_layers = cfg.num_layers
        flags = torch.zeros(num_layers, len(cfg.engram_layers))
        for s, layer in enumerate(cfg.engram_layers):
            flags[layer, s] = 1.0
        self.register_buffer("site_flags", flags, persistent=False)
        self.register_buffer(
            "global_flags",
            torch.as_tensor([1.0 if i in cfg.global_layers else 0.0
                             for i in range(num_layers)]), persistent=False)

        # Cactus-Quants policy: the group size and, per quantisable module, the
        # codebook bits the archive used.
        self.cq_group_size = CQ_GROUP_SIZE
        self.default_cq_bits = 2
        self.cq_bits: Dict[str, int] = {}
        for entry in archive_tensor_map(cfg):
            if entry.cq_module:
                count = {"layer": num_layers, "stack": num_layers,
                         "site": len(self.engrams), "global": 1}[entry.expand]
                for i in range(count):
                    self.cq_bits[entry.cq_module.format(i=i, s=i)] = entry.default_bits

        self.apply(self._init_weights)
        self._special_init()
        self.n_layers = len(self.get_qlayers())

    # -- init --------------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, Engram):
            nn.init.normal_(module.embedding, mean=0.0, std=0.02)
        elif isinstance(module, HadamardMLP):
            nn.init.normal_(module.cond_v, mean=0.0, std=0.02)
        elif isinstance(module, ProbeHead):
            nn.init.normal_(module.probes, mean=0.0, std=0.02)
            nn.init.normal_(module.query, mean=0.0, std=0.02)

    def _special_init(self) -> None:
        """Reference inits: conv taps, residual-scaled projections, mHC identity."""
        std = 0.02 / math.sqrt(2 * max(1, self.config.num_layers))
        for layer in self.layers:
            for taps in (layer.self_attn.q_taps, layer.self_attn.k_taps,
                         layer.self_attn.v_taps):
                if taps is not None:
                    nn.init.zeros_(taps)
                    with torch.no_grad():
                        taps[0].fill_(1.0)
            nn.init.normal_(layer.self_attn.out_proj.weight, mean=0.0, std=std)
            nn.init.zeros_(layer.mhc.b_res)
            with torch.no_grad():
                layer.mhc.b_res.copy_(4.0 * torch.eye(self.config.mhc_lanes))
        for engram in self.engrams:
            nn.init.zeros_(engram.taps)
            with torch.no_grad():
                engram.taps[0].fill_(1.0)
            nn.init.normal_(engram.value_proj.weight, mean=0.0, std=std)

    # -- CQ policy helpers -------------------------------------------------

    def cq_bits_per_qlayer(self) -> List[int]:
        """Codebook bits for each :meth:`get_qlayers` entry, in that order."""
        names = {id(m): n for n, m in self.named_modules()}
        return [int(self.cq_bits.get(names.get(id(m), ""), self.default_cq_bits))
                for m in self.get_qlayers()]

    def cq_qscheme(self, act_bits: Optional[int] = None) -> List[List[int]]:
        """Nominal linear-layer widths for comparisons, not a CQ inference API.

        The generic ``set_qscheme`` cannot reproduce CQ with these bit counts.
        This view excludes non-linear records such as Engram tables and the tied
        embedding; use ``MiCoNeedleGen.cq_size_report`` for tensor payloads.
        """
        bits = self.cq_bits_per_qlayer()
        act = self.config.act_bits if act_bits is None else int(act_bits)
        return [list(bits), [act] * len(bits)]

    # -- forward -----------------------------------------------------------

    def _input_embeddings(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.dtype not in (torch.int32, torch.int64):
            raise ValueError("tokens must be an integer tensor of shape (batch, length)")
        if not tokens.numel() or tokens.shape[1] > self.config.max_seq_len:
            raise ValueError(f"expected nonempty tokens with length <= max_seq_len "
                             f"{self.config.max_seq_len}, got {tuple(tokens.shape)}")
        if ((tokens < 0) | (tokens >= self.config.vocab_size)).any():
            raise ValueError("token ID outside the embedding vocabulary")
        return self.embedding(tokens) * self.embed_scale

    def _rope(self, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.rope_cos[:seq_len], self.rope_sin[:seq_len]

    def _engram_kv(self, tokens: torch.Tensor, mask: torch.Tensor, quant: bool):
        if len(self.engrams) == 0:
            return None
        cfg = self.config
        orders, heads, _ = engram_geometry(cfg)
        indices = engram_indices(tokens, orders, heads, cfg.engram_slots,
                                 cfg.engram_seed_heads)
        ngram_ok = torch.stack(
            [_mask_diag(mask, o - 1) for o in orders for _ in range(heads)],
            dim=-1).float()
        tap_ok = torch.stack(
            [_mask_diag(mask, j * self.engrams[0].conv_dilation)
             for j in range(self.engrams[0].conv_taps)],
            dim=0).float()
        pairs = [e(indices, ngram_ok, tap_ok, quant) for e in self.engrams]
        keys = torch.stack([k for k, _ in pairs], dim=0)
        values = torch.stack([v for _, v in pairs], dim=0)
        return keys, values

    def _stack(self, x: torch.Tensor, mask: torch.Tensor,
               cos: torch.Tensor, sin: torch.Tensor, engram_kv, quant: bool,
               collect_hidden: bool = False, kv_quant: bool = False):
        B, T, _ = x.shape
        n = self.config.mhc_lanes
        x = x[:, :, None, :].expand(B, T, n, x.shape[-1])
        local_mask = None
        if self.config.sliding_window and mask is not None:
            pos = torch.arange(T, device=x.device)
            band = ((pos[:, None] - pos[None, :]) < self.config.sliding_window
                    )[None, None]
            local_mask = mask & band
        hidden = [] if collect_hidden else None
        for layer, module in enumerate(self.layers):
            layer_mask = mask
            if local_mask is not None and self.global_flags[layer] <= 0:
                layer_mask = local_mask
            site = self.site_flags[layer] if engram_kv is not None else None
            x = module(x, layer_mask, cos, sin, site, engram_kv,
                       self.hada_p1, self.hada_p2, quant, kv_quant)
            if collect_hidden:
                hidden.append(x.mean(dim=2))
        x = self.final_norm(x.mean(dim=2))
        return x, hidden

    def forward(self, tokens: torch.Tensor, mask: Optional[torch.Tensor] = None,
                quant: bool = False, *, kv_quant: bool = False) -> torch.Tensor:
        """Return logits of shape ``(B, T, out_vocab)``.

        ``quant=True`` enables activation quantisation. Also pass ``kv_quant=True``
        to simulate per-head KV8 when enabled in the archive. This recomputes the
        entire sequence: ``sliding_window`` masks local attention, global layers
        see all prior tokens, and no finite ``kv_window`` cache is allocated.
        """
        x = self._input_embeddings(tokens)
        if mask is None:
            mask = make_causal_mask(tokens.shape[1]).to(tokens.device)
        cos, sin = self._rope(tokens.shape[1])
        engram_kv = self._engram_kv(tokens, mask, quant)
        x, _ = self._stack(x, mask, cos, sin, engram_kv, quant, kv_quant=kv_quant)
        head = self.embedding.weight[: self.config.out_vocab]
        return _aq(x, quant, self.config.act_bits).float() @ head.T

    # -- probe heads -------------------------------------------------------

    def hidden_cells(self, tokens: torch.Tensor, quant: bool = False,
                     window: int = 0, sink: Optional[torch.Tensor] = None,
                     *, kv_quant: bool = False
                     ) -> torch.Tensor:
        """``[x0, *hidden]`` stacked on axis 2: shape ``(B, T, L + 1, d_model)``."""
        cfg = self.config
        x0 = self._input_embeddings(tokens)
        mask = (make_causal_mask(tokens.shape[1]).to(tokens.device)
                & make_padding_mask(tokens, cfg.pad_token_id))
        if window:
            pos = torch.arange(tokens.shape[1], device=tokens.device)
            recent = ((pos[:, None] - pos[None, :]) < window)[None, None]
            keep = recent if sink is None else (recent | sink[:, None, None, :])
            mask = mask & keep
        cos, sin = self._rope(tokens.shape[1])
        engram_kv = self._engram_kv(tokens, mask, quant)
        _, hidden = self._stack(x0, mask, cos, sin, engram_kv, quant,
                                collect_hidden=True, kv_quant=kv_quant)
        return torch.stack([x0, *hidden], dim=2)

    def forward_confidence(self, tokens: torch.Tensor, quant: bool = False,
                           window: int = 0, sink: Optional[torch.Tensor] = None,
                           *, kv_quant: bool = False, head_requant: bool = False
                           ) -> torch.Tensor:
        """Return raw confidence logits; ``head_requant`` emulates training only.

        Inference uses the loaded CQ weights directly, without a second CQ4 pass.
        """
        if "confidence_head" not in self.heads:
            raise ValueError("archive carries no confidence head")
        cells = self.hidden_cells(tokens, quant, window, sink, kv_quant=kv_quant).detach()
        keep = tokens != self.config.pad_token_id
        if not keep.any(dim=1).all():
            raise ValueError("confidence requires at least one non-padding token per sequence")
        return self.heads["confidence_head"](cells, keep, quant=quant and head_requant)[..., 0]

    def hidden_states(self, tokens: torch.Tensor,
                      mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self._input_embeddings(tokens)
        if mask is None:
            mask = make_causal_mask(tokens.shape[1]).to(tokens.device)
        cos, sin = self._rope(tokens.shape[1])
        engram_kv = self._engram_kv(tokens, mask, False)
        _, hidden = self._stack(x, mask, cos, sin, engram_kv, False,
                                collect_hidden=True)
        return torch.stack(hidden, dim=0).float()

    # -- archive loading ---------------------------------------------------

    @classmethod
    def from_archive(cls, path: str = str(DEFAULT_ARCHIVE),
                     depth: Optional[int] = None,
                     device: Optional[torch.device] = None) -> "SimpleAttentionNetwork":
        """Build a Needle 3 model from a ``.cact`` archive.

        ``depth`` selects a ladder rung (e.g. ``2`` keeps blocks ``{0, 19}`` and
        remaps the engram sites, global layers and probe rows).
        """
        archive = path if isinstance(path, CactArchive) else CactArchive(path)
        problems = archive.check()
        if problems:
            raise ValueError("archive layout problems: " + "; ".join(problems))
        if tuple(archive.head_codes) not in ((), (2,)):
            raise ValueError(f"unsupported Needle probe-head codes {archive.head_codes}")
        base = NeedleConfig.from_cact(archive.config)
        base.head_codes = tuple(archive.head_codes)
        if base.head_codes:
            base.confidence_probes = archive.record("confidence_head.gain")["shape"][1]
            base.confidence_queries = archive.record("confidence_head.query")["shape"][0]
        if depth is None or depth == base.num_layers:
            config = base
            selected = list(range(base.num_layers))
            site_map = list(range(len(base.engram_layers)))
            head_rows = list(range(base.num_layers + 1))
        else:
            selected = list(ladder_layer_indices(base, depth))
            config = _ladder_config(base, depth)
            site_map = [base.engram_layers.index(selected[l])
                        for l in config.engram_layers]
            head_rows = [0] + [s + 1 for s in selected]
        model = cls(config)
        model._archive_out_vocab = archive.header["out_vocab"]
        if device is not None:
            model = model.to(device)
        model._load_archive(archive, selected, site_map, head_rows,
                            strict=depth is None or depth == base.num_layers)
        return model

    def _load_archive(self, archive: CactArchive, selected: Sequence[int],
                      site_map: Sequence[int], head_rows: Sequence[int],
                      strict: bool = True) -> None:
        cfg = self.config
        store = dict(self.named_parameters())
        buffers = dict(self.named_buffers())
        filled_p, filled_b, used = set(), set(), set()

        def arr(name: str) -> np.ndarray:
            used.add(name)
            return archive.f32(name)

        def put_param(pname: str, val) -> None:
            p = store[pname]
            if tuple(val.shape) != tuple(p.shape):
                raise ValueError(f"{pname}: expected shape {tuple(p.shape)}, got {val.shape}")
            with torch.no_grad():
                p.copy_(torch.as_tensor(np.ascontiguousarray(val, dtype=np.float32),
                                        dtype=p.dtype, device=p.device))
            filled_p.add(pname)

        def put_buffer(bname: str, val) -> None:
            b = buffers[bname]
            with torch.no_grad():
                b.copy_(torch.as_tensor(val).to(dtype=b.dtype, device=b.device))
            filled_b.add(bname)

        def fill(entry, pname: str, val, ctx: dict, src: str) -> None:
            """Apply one archive->model transform, driven by ``ArchiveTensorMap``."""
            if entry.cq_module:
                self.cq_bits[entry.cq_module.format(**ctx)] = \
                    int(archive.record(src)["bits"])
            sel = ctx["sel"]
            if entry.op == "direct":
                put_param(pname, val)
            elif entry.op == "mhc_a":
                put_param(pname, val[sel].reshape(1))
            elif entry.op == "mhc_b":
                put_param(pname, val[sel])
            elif entry.op == "mhc_phi":
                rows = store[pname].shape[0]
                put_param(pname, val[sel * rows:(sel + 1) * rows])
            elif entry.op == "engram_tables":
                put_param(pname, val.reshape(store[pname].shape))
            elif entry.op == "hada":
                perm = np.rint(val).astype(np.int64)
                if not np.array_equal(perm, val) or sorted(perm.tolist()) != list(range(cfg.hada_n)):
                    raise ValueError(f"{src} is not a permutation of 0..{cfg.hada_n - 1}")
                put_buffer(pname, perm)
            elif entry.op == "manifest":
                manifest = tuple(int(v) for v in val)
                if manifest != tuple(int(c) for c in cfg.head_codes):
                    raise ValueError(f"head manifest {manifest} != config {cfg.head_codes}")
                put_buffer(pname, val)
            elif entry.op == "head_probes":
                k, d = store[pname].shape[1], store[pname].shape[2]
                put_param(pname, val.reshape(-1, k, d)[ctx["head_rows"]])
            elif entry.op == "head_gain":
                put_param(pname, val[ctx["head_rows"]])
            elif entry.op == "head_row_bias":
                put_param(pname, val[:, ctx["head_rows"]])
            else:
                raise ValueError(f"unknown archive map op {entry.op!r}")

        for entry in archive_tensor_map(cfg):
            if entry.op == "raw":
                used.add(entry.archive)  # tokenizer blob, not a model tensor
                continue
            if entry.expand == "layer":
                for i, sel in enumerate(selected):
                    src = entry.archive.format(layer=sel)
                    ctx = {"i": i, "s": None, "sel": sel, "head_rows": head_rows}
                    fill(entry, entry.parameter.format(i=i), arr(src), ctx, src)
            elif entry.expand == "stack":
                values = arr(entry.archive)
                for i, sel in enumerate(selected):
                    ctx = {"i": i, "s": None, "sel": sel, "head_rows": head_rows}
                    fill(entry, entry.parameter.format(i=i), values, ctx, entry.archive)
            elif entry.expand == "site":
                for s, asite in enumerate(site_map):
                    src = entry.archive.format(site=asite)
                    ctx = {"i": None, "s": s, "sel": None, "head_rows": head_rows}
                    fill(entry, entry.parameter.format(s=s), arr(src), ctx, src)
            else:
                ctx = {"i": None, "s": None, "sel": None, "head_rows": head_rows}
                fill(entry, entry.parameter, arr(entry.archive), ctx, entry.archive)

        missing = set(store) - filled_p
        if missing:
            raise ValueError(f"{len(missing)} parameters were not filled: "
                             f"{sorted(missing)[:8]}")
        required_b = {"hada_p1", "hada_p2"} - filled_b
        if cfg.head_codes and "heads_manifest" not in filled_b:
            required_b.add("heads_manifest")
        if required_b:
            raise ValueError(f"buffers were not filled: {sorted(required_b)}")
        if strict:
            unused = set(archive.names) - used
            if unused:
                raise ValueError(f"{len(unused)} archive tensors were not consumed: "
                                 f"{sorted(unused)[:8]}")

    def check_finite(self) -> None:
        """Raise if any parameter or buffer holds a non-finite value."""
        for name, tensor in list(self.named_parameters()) + list(self.named_buffers()):
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise ValueError(f"{name} holds non-finite values")


#: the class name used by the port notes
Needle = SimpleAttentionNetwork


def _ladder_config(config: NeedleConfig, depth: int) -> NeedleConfig:
    """The reference ``ladder_config``: remap layers into a nested rung."""
    selected = ladder_layer_indices(config, depth)
    remap = {layer: i for i, layer in enumerate(selected)}
    fields = dict(vars(config))
    out = NeedleConfig(**fields)
    out.num_layers = depth
    out.ladder_order = tuple(remap[l] for l in ladder_order(config) if l in remap)
    out.global_layers = tuple(remap[l] for l in config.global_layers if l in remap)
    out.engram_layers = tuple(remap[l] for l in config.engram_layers if l in remap)
    return out


def load_needle_archive(path: str = str(DEFAULT_ARCHIVE),
                        depth: Optional[int] = None
                        ) -> SimpleAttentionNetwork:
    """Build a Needle 3 model and fill it from a ``.cact`` archive."""
    return SimpleAttentionNetwork.from_archive(path, depth=depth)


# --------------------------------------------------------------------------
# Factories
# --------------------------------------------------------------------------


def NeedleTiny() -> SimpleAttentionNetwork:
    """A small config used by tests: 2 layers, d_model 64, one engram site."""
    config = NeedleConfig(
        vocab_size=256,
        d_model=64,
        num_heads=2,
        num_kv_heads=1,
        num_layers=2,
        qk_head_dim=32,
        v_head_dim=32,
        max_seq_len=64,
        confidence_probes=4,
        confidence_queries=4,
        engram_orders=(2, 3),
        engram_slots=512,
        engram_layers=(1,),
        global_layers=(1,),
        sliding_window=64,
        mhc_lanes=2,
        qkv_conv_taps=3,
        head_codes=(2,),
    )
    return SimpleAttentionNetwork(config)


def Needle3L20(path: str = str(DEFAULT_ARCHIVE)) -> SimpleAttentionNetwork:
    """The shipped 20-layer Needle 3 checkpoint."""
    return SimpleAttentionNetwork.from_archive(path)


def Needle3L2(path: str = str(DEFAULT_ARCHIVE)) -> SimpleAttentionNetwork:
    """The 2-layer ladder rung (blocks 0 and 19) of the shipped checkpoint."""
    return SimpleAttentionNetwork.from_archive(path, depth=2)
