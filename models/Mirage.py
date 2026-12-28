"""Mirage vision backbone: letterboxed RGB to image cells, before decoder PE.

The stem and convolutional body use floating-point weights. Only the vision
attention projections use CQ, unpacked once by MirageArchive. Unlike the text
decoder, the vision stack does not fake-quantise activations or Q/K/V.
"""

import torch
from torch import nn
import torch.nn.functional as F

from MiCoCact import MirageArchive
from MiCoModel import MiCoModel
from .Needle import MultiHeadAttention, NeedleConfig, ZCRMSNorm, precompute_rope_freqs


def stage_mask(extent, size, stride, device=None):
    """Top-left letterbox, including the last partially covered row/column."""
    axis = torch.arange(size, device=device) * stride
    return (axis[:, None] < extent[0]) & (axis[None, :] < extent[1])


def _rope_2d(config, grid, registers):
    # Half of each head's rotation pairs encode rows, the rest columns.
    # Registers come after the cells and have zero rotation on both axes.
    axis = torch.arange(grid)
    coords = torch.stack((axis.repeat_interleave(grid), axis.repeat(grid)), dim=1)
    coords = F.pad(coords, (0, 0, 0, registers))
    tables = precompute_rope_freqs(config.qk_head_dim // 2, grid, config.rope_theta)
    return tuple(table[coords].flatten(1) for table in tables)


def _fwht(x):
    """Normalised Mirage butterfly: alternating signs and interleaved outputs."""
    width = x.shape[-1]
    signs = x.new_ones(width // 2)
    signs[1::2] = -1
    k = 1
    while k < width:
        a, b = x.reshape(*x.shape[:-1], -1, 2, k).unbind(-2)
        t = b * signs[:k]
        x = torch.stack((a + t, a - t), dim=-1).flatten(-3)
        k *= 2
    return x * (width ** -0.5)


def _channel_conv(x, weight):
    # Each *output* channel has its own centred, non-wrapping neighbourhood.
    # Keep [channels, taps] weights rather than materialising a square matrix.
    k = weight.shape[1]
    windows = F.pad(x, (k // 2, k // 2)).unfold(-1, k, 1)
    return torch.einsum('...ck,ck->...c', windows, weight)


class _HConvGLU(nn.Module):
    def __init__(self, dim, kernel):
        super().__init__()
        self.gate_conv = nn.Parameter(torch.randn(dim, kernel) * .02)
        self.gate_bias = nn.Parameter(torch.zeros(dim))
        self.value_conv = nn.Parameter(torch.randn(dim, kernel) * .02)
        self.out_conv = nn.Parameter(torch.randn(dim, kernel) * .02)

    def forward(self, x):
        u = _fwht(x)
        gate = _channel_conv(u, self.gate_conv) + self.gate_bias
        value = _channel_conv(u, self.value_conv)
        return _fwht(_channel_conv(F.gelu(gate, approximate='tanh') * value, self.out_conv))


class _Stem(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.w0 = nn.Conv2d(3, channels[0], 3, stride=2, padding=1, bias=False)
        self.dw = nn.ModuleList(nn.Conv2d(c, c, 3, stride=2, padding=1, groups=c, bias=False)
                                for c in channels[:-1])
        self.pw = nn.ModuleList(nn.Linear(src, dst, bias=False)
                                for src, dst in zip(channels, channels[1:]))
        self.norm = nn.ModuleList(ZCRMSNorm(c) for c in channels)

    def forward(self, pixels, extent):
        x = pixels.to(self.w0.weight.dtype) / 127.5 - 1.0
        x = self.w0(x.movedim(-1, 0)).movedim(0, -1)
        stages = {}
        for i, norm in enumerate(self.norm):
            if i:
                x = self.dw[i - 1](x.movedim(-1, 0)).movedim(0, -1)
                x = self.pw[i - 1](x)
            stride = 1 << (i + 1)
            valid = stage_mask(extent, x.shape[0], stride, x.device)
            x = F.silu(norm(x) * valid[..., None])
            if stride in (4, 8, 16):
                stages[stride] = x
        return x.flatten(0, 1), valid.flatten(), stages


class _GatedConvMix(nn.Module):
    def __init__(self, dim, kernel, grid):
        super().__init__()
        self.grid = grid
        opts = dict(kernel_size=kernel, padding=kernel // 2, groups=dim)
        self.dw_value = nn.Conv2d(dim, dim, **opts)
        self.dw_gate = nn.Conv2d(dim, dim, **opts)
        self.dw_down = nn.Conv2d(dim, dim, bias=False, **opts)

    def forward(self, x):
        g = x.T.reshape(-1, self.grid, self.grid)
        h = self.dw_value(g) * F.silu(self.dw_gate(g))
        return self.dw_down(h).flatten(1).T


class _GlobalResponseNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x, keep):
        spread = ((x * keep).float().square().sum(0) + 1e-6).sqrt()
        response = spread / (spread.mean() + 1e-6)
        return x + self.gamma * (x * response.to(x.dtype)) + self.beta


class _BodyBlock(nn.Module):
    def __init__(self, dim, kernel, mix_kernel, grid):
        super().__init__()
        self.mix_norm = ZCRMSNorm(dim)
        self.mix = _GatedConvMix(dim, mix_kernel, grid)
        self.hconv_norm = ZCRMSNorm(dim)
        self.hconv = _HConvGLU(dim, kernel)
        self.grn = _GlobalResponseNorm(dim)

    def forward(self, x, keep):
        x = x + self.mix(self.mix_norm(x)) * keep
        h = self.hconv(self.hconv_norm(x))
        return x + self.grn(h, keep) * keep


class _AttentionBlock(nn.Module):
    def __init__(self, config, kernel):
        super().__init__()
        dim = config.d_model
        self.attn_norm = ZCRMSNorm(dim)
        self.self_attn = MultiHeadAttention(config)
        self.attn_gate = nn.Parameter(torch.zeros(1))
        self.post_attn_norm = ZCRMSNorm(dim)
        self.hconv_norm = ZCRMSNorm(dim)
        self.hconv = _HConvGLU(dim, kernel)

    def forward(self, x, keep, cos, sin):
        # Bidirectional: exclude padding keys for every query, then mask updates.
        mask = keep.reshape(1, 1, 1, -1)
        h = self.self_attn(self.attn_norm(x)[None], mask, cos, sin,
                           quant=False, kv_quant=False)[0]
        x = x + self.attn_gate.sigmoid() * self.post_attn_norm(h) * keep
        return x + self.hconv(self.hconv_norm(x)) * keep


class MirageEncoder(MiCoModel):
    """One letterboxed uint8 HWC image -> valid image cells in row-major order."""

    def __init__(self, config, canvas, stem, body_layers, hconv_kernel, mix_kernel, registers):
        super().__init__()
        dim = config.d_model
        patch = 1 << len(stem)
        if (len(stem) != 5 or min(stem) < 1 or stem[-1] != dim or dim & (dim - 1)
                or canvas <= 0 or canvas % patch or config.qk_head_dim % 4
                or config.qkv_conv_taps or config.num_layers <= 0 or body_layers < 0 or registers < 0
                or any(k < 1 or k % 2 == 0 for k in (mix_kernel, hconv_kernel))):
            raise ValueError('invalid Mirage encoder geometry')
        self.config = config
        self.canvas, self.grid = canvas, canvas // patch
        self.stem = _Stem(stem)
        self.body = nn.ModuleList(_BodyBlock(dim, hconv_kernel, mix_kernel, self.grid)
                                  for _ in range(body_layers))
        self.registers = nn.Parameter(torch.randn(registers, dim) * .02)
        cos, sin = _rope_2d(config, self.grid, registers)
        self.register_buffer('cos', cos, persistent=False)
        self.register_buffer('sin', sin, persistent=False)
        self.top = nn.ModuleList(_AttentionBlock(config, hconv_kernel)
                                 for _ in range(config.num_layers))
        self.enc_norm = ZCRMSNorm(dim)
        self.level_norms = nn.ModuleList(ZCRMSNorm(dim) for _ in self.top)
        self.level_gates = nn.Parameter(torch.zeros(config.num_layers, dim))
        self.n_layers = len(self.get_qlayers())

    @classmethod
    def from_archive(cls, archive: MirageArchive) -> 'MirageEncoder':
        # MirageArchive checks the pinned geometry. The shared header describes
        # the decoder; vision attention has different depths, heads and RoPE.
        m = archive.manifest
        if len(m) != 36 or m[0] != 4721:
            raise ValueError('expected a Mirage archive')
        stem = tuple(map(int, m[4:9]))
        body, hconv, mix, layers, heads, kv_heads, qk_dim, v_dim = map(int, m[10:18])
        cfg = NeedleConfig(d_model=stem[-1], num_layers=layers, num_heads=heads,
                           num_kv_heads=kv_heads, qk_head_dim=qk_dim, v_head_dim=v_dim,
                           rope_theta=m[18], qkv_conv_taps=0, act_bits=0, kv_bits=0,
                           engram_layers=(), head_codes=())

        def read(key):
            return torch.tensor(archive.f32(key), dtype=torch.float32)

        def conv(key, layer):
            # Flattened HWIO -> PyTorch OIHW. In particular, the first kernel
            # interleaves RGB, not all pixels of each channel in succession.
            out, inp, h, w = layer.weight.shape
            weight = read(key)
            if weight.shape != (h * w * inp, out):
                raise ValueError(f'invalid Mirage convolution shape for {key}')
            return weight.reshape(h, w, inp, out).permute(3, 2, 0, 1)

        registers = read('registers')
        model = cls(cfg, int(m[2]), stem, body, hconv, mix, registers.shape[0])
        state = {'registers': registers, 'level_gates': read('level_gates'),
                 'enc_norm.scale': read('enc_norm/scale'),
                 'stem.w0.weight': conv('stem/w0', model.stem.w0)}
        for i in range(len(stem)):
            state[f'stem.norm.{i}.scale'] = read(f'stem/norm_{i}/scale')
            if i:
                state[f'stem.dw.{i-1}.weight'] = conv(f'stem/dw_{i}', model.stem.dw[i-1])
                state[f'stem.pw.{i-1}.weight'] = read(f'stem/pw_{i}/kernel').T
        for i, layer in enumerate(model.body):
            dst, src = f'body.{i}.', f'body_{i}/'
            state[dst + 'mix_norm.scale'] = read(src + 'mix_norm/scale')
            for kind in ('value', 'gate', 'down'):
                dw = getattr(layer.mix, 'dw_' + kind)
                state[dst + f'mix.dw_{kind}.weight'] = conv(src + f'mix/dw_{kind}', dw)
                if dw.bias is not None:
                    state[dst + f'mix.dw_{kind}.bias'] = read(src + f'mix/b_{kind}')
            for key in ('gamma', 'beta'):
                state[dst + 'grn.' + key] = read(src + 'grn/' + key)
        for i in range(layers):
            dst, src = f'top.{i}.', f'top_{i}/'
            state[f'level_norms.{i}.scale'] = read(f'level_norm_{i}/scale')
            state[dst + 'attn_gate'] = read(src + 'attn_gate')
            for name in ('attn_norm', 'post_attn_norm', 'self_attn.q_norm', 'self_attn.k_norm'):
                state[dst + name + '.scale'] = read(src + name.replace('.', '/') + '/scale')
            for proj in ('q', 'k', 'v', 'gate', 'out'):
                # CQ projections are already [out, in].
                weight = read(src + f'self_attn/{proj}_proj/kernel')
                state[dst + f'self_attn.{proj}_proj.weight'] = weight
        for group in ('body', 'top'):
            for i, layer in enumerate(getattr(model, group)):
                dst, src = f'{group}.{i}.', f'{group}_{i}/'
                state[dst + 'hconv_norm.scale'] = read(src + 'hconv_norm/scale')
                for name, _ in layer.hconv.named_parameters():
                    state[dst + 'hconv.' + name] = read(src + 'hconv/' + name)
        model.load_state_dict(state, strict=True)
        return model

    def features(self, pixels: torch.Tensor, extent: tuple[int, int]) -> tuple[
            torch.Tensor, torch.Tensor, dict[int, torch.Tensor]]:
        """Return all cells [grid², D], validity [grid²] and SiLU stages [H, W, C]."""
        if (not isinstance(pixels, torch.Tensor) or pixels.dtype != torch.uint8
                or pixels.shape != (self.canvas, self.canvas, 3)):
            raise ValueError(f'expected uint8 RGB pixels [{self.canvas}, {self.canvas}, 3]')
        if (not isinstance(extent, tuple) or len(extent) != 2
                or any(type(v) is not int or not 0 < v <= self.canvas for v in extent)):
            raise ValueError('expected extent (height, width) within the Mirage canvas')
        x, valid, stages = self.stem(pixels, extent)
        keep = valid[:, None]
        for block in self.body:
            x = block(x, keep)
        cells = x.shape[0]
        x = torch.cat((x, self.registers))
        held = F.pad(keep, (0, 0, 0, self.registers.shape[0]), value=True)
        # Level memory uses each block's *input*, not its output. Accumulate it
        # on the fly so inference need not keep every intermediate activation.
        memory = 0
        for i, block in enumerate(self.top):
            memory = memory + self.level_norms[i](x[:cells]) * self.level_gates[i]
            x = block(x, held, self.cos, self.sin)
        enc = (self.enc_norm(x[:cells]) + memory) * keep
        return enc, valid, stages

    def forward(self, pixels: torch.Tensor, extent: tuple[int, int]) -> torch.Tensor:
        enc, valid, _ = self.features(pixels, extent)
        return enc[valid]
