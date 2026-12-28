"""Whistle v1 speech decoder and shared PyTorch stack for Mirage.

CQ weights are decoded to float32 once. Inference emulates per-row A8 and
per-head Q8/KV8 with float32 arithmetic, not the SDK's integer kernels. The
Whistle input is one unpadded sequence of encoder final-norm frames, *without* PE.
"""

import math
import re

import torch
from torch import nn

from MiCoCact import WhistleArchive
from MiCoModel import MiCoModel
from mico_cactus.tokenizer import RawTokenizer
from models.Needle import (
    NeedleConfig, SimpleAttentionNetwork, ZCRMSNorm, _aq, _fake_quant,
    make_causal_mask,
)


class _CrossAttention(nn.Module):
    """Gated residual attention to all valid memory rows, with full K/V heads."""

    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.num_heads
        self.kv_quant = cfg.kv_bits == 8
        d, qk, v = cfg.d_model, self.heads * cfg.qk_head_dim, self.heads * cfg.v_head_dim
        self.norm = ZCRMSNorm(d)
        self.q_proj = nn.Linear(d, qk, bias=False)
        self.k_proj = nn.Linear(d, qk, bias=False)
        self.v_proj = nn.Linear(d, v, bias=False)
        self.q_norm = ZCRMSNorm(cfg.qk_head_dim)
        self.k_norm = ZCRMSNorm(cfg.qk_head_dim)
        self.gate_proj = nn.Linear(d, v, bias=False)
        self.out_proj = nn.Linear(v, d, bias=False)
        self.post_norm = ZCRMSNorm(d)
        self.gate = nn.Parameter(torch.zeros(1))

    def load(self, archive, index):
        def get(suffix):
            return torch.from_numpy(archive.f32(f"layer{index:02d}.{suffix}"))

        state = {f"{key}.weight": get(f"cross.{key}")
                 for key in ("q_proj", "k_proj", "v_proj", "gate_proj", "out_proj")}
        state.update({"norm.scale": get("cross_norm"), "q_norm.scale": get("cross_q_norm"),
                      "k_norm.scale": get("cross_k_norm"), "post_norm.scale": get("post_cross_norm"),
                      "gate": get("cross_gate")})
        self.load_state_dict(state)

    def _heads(self, x):
        return x.reshape(1, -1, self.heads, x.shape[-1] // self.heads).transpose(1, 2)

    def project_memory(self, memory):
        k = self.k_norm(self._heads(self.k_proj(memory)))
        v = self._heads(self.v_proj(memory))
        return _aq(k, self.kv_quant), _aq(v, self.kv_quant)

    def forward(self, x, kv):
        # No RoPE, GQA expansion, causal taps or text mask on the cross branch.
        h = _fake_quant(self.norm(x))
        q = _fake_quant(self.q_norm(self._heads(self.q_proj(h))))
        k, v = kv
        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        out = (scores.softmax(-1) @ v).transpose(1, 2).flatten(2)
        out = self.out_proj(_fake_quant(out * self.gate_proj(h).sigmoid()))
        return x + self.gate.sigmoid() * self.post_norm(out)


class _CrossDecoder(MiCoModel):
    """Needle's causal stack with cross-attention before each Hadamard MLP."""

    def __init__(self, config: NeedleConfig, text: int, tokenizer: RawTokenizer, *, references=0):
        super().__init__()
        if config.kv_bits not in (0, 8) or config.sliding_window or config.kv_window:
            raise ValueError(f"{self._family} requires full causal attention with float or 8-bit KV")
        if config.max_seq_len < 3:
            raise ValueError("max_seq_len must accommodate BOS, a language tag and EOS")
        if config.head_codes or config.out_vocab != config.vocab_size:
            raise ValueError(f"{self._family} requires a headless decoder with a full tied vocabulary")
        if (len(tokenizer.pieces) + references != config.vocab_size or not 0 < text < len(tokenizer.pieces)
                or max(tokenizer.bos, tokenizer.eos, tokenizer.pad, tokenizer.unk) >= text):
            raise ValueError(f"{self._family} tokenizer does not match the text and language vocabulary")
        tags = tokenizer.pieces[text:]
        if len(set(tags)) != len(tags) or not all(re.fullmatch(r"<\|[A-Za-z0-9_-]+\|>", t) for t in tags):
            raise ValueError(f"expected unique {self._family} language tags after the text vocabulary")
        self.config = config
        self.tokenizer = tokenizer
        self.text = text
        self.bos, self.eos = tokenizer.bos, tokenizer.eos
        self.languages = tuple(t[2:-2] for t in tags)
        self.backbone = SimpleAttentionNetwork(config)
        self.cross = nn.ModuleList(_CrossAttention(config) for _ in range(config.num_layers))
        self.n_layers = len(self.get_qlayers())

    @classmethod
    @torch.no_grad()
    def _from_archive(cls, archive, text, **kwargs):
        cfg = NeedleConfig.from_cact(archive.config)
        cfg.head_codes = archive.head_codes
        model = cls(cfg, text, RawTokenizer(archive.blob("tokenizer")), **kwargs)
        # strict=False permits the modality tail; Needle still checks every shared
        # parameter and both permutations. The archive validates the layout.
        model.backbone._load_archive(archive, range(cfg.num_layers), range(len(cfg.engram_layers)),
                                     (), strict=False)
        for i, cross in enumerate(model.cross):
            cross.load(archive, i)
        return model

    def _add_positions(self, memory):
        return memory  # Mirage positions its grid before appending the slots.

    def _prepare(self, memory):
        if (not isinstance(memory, torch.Tensor) or memory.dtype != torch.float32
                or memory.ndim != 2 or memory.shape[1] != self.config.d_model or not memory.shape[0]
                or memory.device != self.backbone.embedding.weight.device or not torch.isfinite(memory).all()):
            raise ValueError("memory must be finite float32 [rows > 0, d_model] on the model device")
        mem = _fake_quant(self._add_positions(memory))
        return [cross.project_memory(mem) for cross in self.cross]

    def _logits(self, tokens, memory_kv, *, last_only=False):
        net, cfg = self.backbone, self.config
        x = net._input_embeddings(tokens)
        mask = make_causal_mask(tokens.shape[1]).to(tokens.device)
        cos, sin = net._rope(tokens.shape[1])
        pairs = net._engram_kv(tokens, mask, quant=True)
        stream = x.unsqueeze(2).expand(-1, -1, cfg.mhc_lanes, -1)
        for i, layer in enumerate(net.layers):
            stream = layer(stream, mask, cos, sin, net.site_flags[i], pairs,
                           net.hada_p1, net.hada_p2, quant=True, kv_quant=True,
                           cross=(self.cross[i], memory_kv[i]))
        if last_only:
            stream = stream[:, -1:]
        return _fake_quant(net.final_norm(stream.mean(2))) @ net.embedding.weight.T

    def forward(self, tokens: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Return [1, T, vocab] float32 logits for one [1, T] long prefix."""
        if (not isinstance(tokens, torch.Tensor) or tokens.ndim != 2 or tokens.shape[0] != 1
                or tokens.dtype != torch.long or tokens.device != self.backbone.embedding.weight.device):
            raise ValueError("tokens must be long [1, T] on the model device")
        return self._logits(tokens, self._prepare(memory))

    @torch.inference_mode()
    def _generate(self, memory, language, max_new_tokens, *, reference_ranges=()):
        limit = self.config.max_seq_len - 2
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= limit:
            raise ValueError(f"max_new_tokens must be an integer in [1, {limit}]")
        if language is not None and language not in self.languages:
            raise ValueError(f"unsupported language {language!r}; expected one of {self.languages}")
        kv = self._prepare(memory)
        ids = [self.bos]
        blocked = torch.arange(self.config.vocab_size, device=memory.device) >= self.text
        for span in reference_ranges:
            blocked[span] = False

        def next_logits():
            tokens = torch.tensor([ids], device=memory.device, dtype=torch.long)
            scores = self._logits(tokens, kv, last_only=True)[0, -1]
            if not torch.isfinite(scores).all():
                raise ValueError(f"non-finite {self._family} decoder logits")
            return scores

        tag = (next_logits()[self.text:len(self.tokenizer.pieces)].argmax().item() if language is None
               else self.languages.index(language))
        ids.append(self.text + tag)
        for _ in range(max_new_tokens):
            token = next_logits().masked_fill(blocked, -torch.inf).argmax().item()
            ids.append(token)
            if token == self.eos:
                break
        return ids[1:]


class WhistleDecoder(_CrossDecoder):
    """Condition the shared decoder on audio frames with gated 1D positions."""

    _family = "Whistle"

    def __init__(self, config: NeedleConfig, text: int, tokenizer: RawTokenizer):
        if config.d_model < 4 or config.d_model % 2:
            raise ValueError("Whistle sinusoidal PE requires an even d_model >= 4")
        super().__init__(config, text, tokenizer)
        self.pe_gate = nn.Parameter(torch.zeros(1))
        half = config.d_model // 2
        freq = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(10000.) / (half - 1)))
        self.register_buffer("frequencies", freq, persistent=False)

    @classmethod
    @torch.no_grad()
    def from_archive(cls, archive: WhistleArchive) -> "WhistleDecoder":
        """Load only the shared decoder and audio conditioning, not the encoder."""
        if len(archive.manifest) != 13 or archive.manifest[:2] != (3246, 1):
            raise ValueError("expected a Whistle v1 archive")
        model = cls._from_archive(archive, int(archive.manifest[2]))
        model.pe_gate.copy_(torch.from_numpy(archive.f32("pe_gate")))
        return model

    def _add_positions(self, memory):
        pos = torch.arange(memory.shape[0], device=memory.device, dtype=memory.dtype)
        angle = torch.outer(pos, self.frequencies)
        pe = torch.cat((angle.sin(), angle.cos()), dim=-1)
        return memory + self.pe_gate.sigmoid() * pe

    def generate(self, memory: torch.Tensor, *, language: str | None = None,
                 max_new_tokens: int = 64) -> list[int]:
        """Return [language tag, *text, EOS if reached]; omit the initial BOS.

        The budget is 1..max_seq_len-2 tokens after the tag, including EOS.
        Select the tag from BOS logits unless forced, then restrict argmax to
        the text vocabulary (IDs below ``self.text``), as in Whistle scoring.
        Only the audio K/V are cached; text prefixes are recomputed in full.
        """
        return self._generate(memory, language, max_new_tokens)
