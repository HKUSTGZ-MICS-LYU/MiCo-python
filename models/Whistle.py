"""Whistle audio encoder, independent of the Cactus SDK and JAX.

The archive supplies the mel bank and all CQ weights (dequantised by
WhistleArchive). See https://cactuscompute.com/blog/porting-whistle for the
engine's level gain and the difference between embed and decoder memory.
"""

from dataclasses import replace

import torch
from torch import nn
import torch.nn.functional as F

from MiCoCact import WhistleArchive
from MiCoModel import MiCoModel
from .Needle import (
    HadamardMLP, NeedleConfig, NeedleLayer, ZCRMSNorm, _aq, precompute_rope_freqs,
)


def _level(pcm: torch.Tensor) -> torch.Tensor:
    """The gain uses *complete* 20 ms blocks, but scales the tail as well."""
    pcm = torch.where(pcm.abs() < 65536, pcm, 0.0)  # also zeroes NaNs and infinities
    blocks = pcm.numel() // 320
    if not blocks:
        return pcm
    rms = pcm[:blocks * 320].reshape(blocks, 320).double().square().mean(1).sqrt()
    loud = rms.kthvalue(1 + 99 * (blocks - 1) // 100).values
    gain = 0.1 / torch.where(loud > 1e-6, loud, 0.1)
    return pcm * gain.float()


class WhistleFrontend(nn.Module):
    """Mono 16 kHz float32 PCM -> standardised [time, mel] log-power features."""

    def __init__(self, mel: torch.Tensor, win: int = 400, hop: int = 160, fft: int = 512):
        super().__init__()
        if mel.ndim != 2 or mel.shape[0] != fft // 2 + 1 or not 0 < hop <= win <= fft:
            raise ValueError('invalid Whistle mel or STFT geometry')
        self.win, self.hop, self.fft = win, hop, fft
        self.register_buffer('mel', mel.float())
        window = torch.hann_window(win, periodic=False, dtype=torch.float64, device=mel.device)
        self.register_buffer('window', window.float(), persistent=False)

    @classmethod
    def from_archive(cls, archive: WhistleArchive) -> 'WhistleFrontend':
        if len(archive.manifest) != 13 or archive.manifest[:2] != (3246, 1):
            raise ValueError('expected a Whistle v1 archive')
        rate, fft, win, hop = map(int, archive.manifest[9:])
        if rate != 16000:
            raise ValueError('Whistle expects 16 kHz audio')
        return cls(torch.tensor(archive.f32('mel')), win, hop, fft)

    def forward(self, pcm: torch.Tensor) -> torch.Tensor:
        if not isinstance(pcm, torch.Tensor) or pcm.ndim != 1 or pcm.dtype != torch.float32:
            raise ValueError('expected 1-D float32 PCM at 16 kHz')
        if pcm.numel() > 30 * 16000:
            raise ValueError('Whistle embedding audio limit is 30 s')
        # Unlike torch.stft(center=True), the engine uses zero padding, drops
        # the extra final frame, and retains at least two frames for the std.
        n = max(2, pcm.numel() // self.hop)
        left = self.win // 2
        right = max(0, (n - 1) * self.hop + self.win - left - pcm.numel())
        x = F.pad(_level(pcm), (left, right))
        frames = x.unfold(0, self.win, self.hop)[:n]
        z = torch.fft.rfft(frames * self.window, n=self.fft)
        power = z.real.square() + z.imag.square()
        log_mel = (power @ self.mel + 2.0 ** -24).log()
        std, mean = torch.std_mean(log_mel, dim=0, unbiased=True)
        return (log_mel - mean) / (std + 1e-5)


class _Stem(nn.Module):
    def __init__(self, mels, channels, stages, dim):
        super().__init__()
        self.w = nn.Conv2d(1, channels, 3, stride=2, padding=1, bias=False)
        self.dw = nn.ModuleList(nn.Conv2d(channels, channels, 3, stride=2, padding=1,
                                         groups=channels, bias=False) for _ in range(stages - 1))
        self.pw = nn.ModuleList(nn.Conv2d(channels, channels, 1, bias=False)
                                for _ in range(stages - 1))
        bands = (mels + 2**stages - 1) // 2**stages
        self.out = nn.Linear(channels * bands, dim, bias=False)

    def forward(self, features, quant):
        x = F.silu(self.w(features[None, None]))
        for dw, pw in zip(self.dw, self.pw):
            x = F.silu(pw(dw(x)))
        # NCTF -> NTCF: frequency is the fastest-changing index in each frame.
        return self.out(_aq(x.transpose(1, 2).flatten(2), quant))


class _EncoderLayer(NeedleLayer):
    """Reuse Needle's mHC lane mixing around Whistle's two half-step MLPs."""

    def __init__(self, config, lane, kernel):
        super().__init__(config, lane)
        dim = config.d_model
        self.pre_hada_0 = ZCRMSNorm(dim)
        self.hadamard_mlp_0 = HadamardMLP(config)
        for mlp in (self.hadamard_mlp_0, self.hadamard_mlp):
            nn.init.normal_(mlp.cond_v, std=0.02)
        self.conv_norm = ZCRMSNorm(dim)
        self.pw1 = nn.Linear(dim, 2 * dim, bias=False)
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim, bias=False)
        self.conv_out_norm = ZCRMSNorm(dim)
        self.pw2 = nn.Linear(dim, dim, bias=False)

    def _block(self, x, mask, cos, sin, site_flags, engram_kv, p1, p2, quant, kv_quant):
        x = x + 0.5 * self.hadamard_mlp_0(self.pre_hada_0(x), p1, p2)
        h = self.self_attn(self.norm_in(x), mask, cos, sin, quant, kv_quant)
        x = x + torch.sigmoid(self.attn_gate) * self.post_norm(h)
        h = F.glu(self.pw1(_aq(self.conv_norm(x), quant)), dim=-1)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        x = x + self.pw2(_aq(F.silu(self.conv_out_norm(h)), quant))
        return x + 0.5 * self.hadamard_mlp(self.pre_hada(x), p1, p2)


class WhistleEncoder(MiCoModel):
    """One unpadded clip -> [frames, d_model] (before decoder PE and memory A8).

    CQ widths are chosen by the archive, not by MiCo's uniform set_qscheme.
    The default forward simulates per-row A8 and per-head Q8/KV8 in float32.
    """

    def __init__(self, config, frontend, channels, stages, kernel):
        super().__init__()
        if config.kv_bits not in (0, 8) or config.qkv_conv_taps:
            raise ValueError('Whistle encoder requires float/8-bit KV and untapped Q/K/V')
        self.config = config
        self.frontend = frontend
        self.stem = _Stem(frontend.mel.shape[1], channels, stages, config.d_model)
        self.layers = nn.ModuleList(_EncoderLayer(config, i % config.mhc_lanes, kernel)
                                    for i in range(config.num_layers))
        self.final_norm = ZCRMSNorm(config.d_model)
        self.register_buffer('hada_p1', torch.arange(config.hada_n))
        self.register_buffer('hada_p2', torch.arange(config.hada_n))
        self.n_layers = len(self.get_qlayers())

    @classmethod
    def from_archive(cls, archive: WhistleArchive) -> 'WhistleEncoder':
        frontend = WhistleFrontend.from_archive(archive)
        layers, lanes, kernel, channels, stages = map(int, archive.manifest[3:8])
        # Header depth, taps and Engram sites describe the decoder only.
        cfg = replace(NeedleConfig.from_cact(archive.config), num_layers=layers,
                      mhc_lanes=lanes, qkv_conv_taps=0, engram_layers=(), head_codes=())
        model = cls(cfg, frontend, channels, stages, kernel)

        def read(name):
            return torch.tensor(archive.f32(name), dtype=torch.float32)

        state = {'frontend.mel': model.frontend.mel,
                 'final_norm.scale': read('encoder.final_norm'),
                 'stem.out.weight': read('stem.out')}
        for name in ('hada_p1', 'hada_p2'):
            perm = read(name)
            if not torch.equal(perm.sort().values, torch.arange(cfg.hada_n)):
                raise ValueError(f'{name} is not a permutation')
            state[name] = perm.long()
        # Flattened HWIO -> OIHW. The temporal kernel is likewise stored as [K, C].
        state['stem.w.weight'] = read('stem.w').T.reshape(channels, 1, 3, 3)
        for i in range(stages - 1):
            state[f'stem.dw.{i}.weight'] = read(f'stem.dw_{i+1}').T.reshape(channels, 1, 3, 3)
            state[f'stem.pw.{i}.weight'] = read(f'stem.pw_{i+1}')[:, :, None, None]
        for kind in ('pre', 'post', 'res'):
            alpha = read(f'encoder.mhc_a_{kind}')
            bias = read(f'encoder.mhc_b_{kind}')
            phi = read(f'encoder.mhc_phi_{kind}').reshape(layers, -1, lanes * cfg.d_model)
            for i in range(layers):
                state[f'layers.{i}.mhc.a_{kind}'] = alpha[i:i+1]
                state[f'layers.{i}.mhc.b_{kind}'] = bias[i]
                state[f'layers.{i}.mhc.phi_{kind}.weight'] = phi[i]
        for i, layer in enumerate(model.layers):
            dst, src = f'layers.{i}.', f'encoder{i:02d}.'
            for module, key in (('pre_hada_0', 'pre_hada_norm_0'), ('norm_in', 'ZCRMSNorm_0'),
                                ('post_norm', 'post_attn_norm'), ('pre_hada', 'pre_hada_norm'),
                                ('conv_norm', 'conv_norm'), ('conv_out_norm', 'conv_out_norm'),
                                ('self_attn.q_norm', 'q_norm'), ('self_attn.k_norm', 'k_norm')):
                state[dst + module + '.scale'] = read(src + key)
            for proj in ('q_proj', 'k_proj', 'v_proj', 'gate_proj', 'out_proj'):
                state[dst + 'self_attn.' + proj + '.weight'] = read(src + proj)
            state[dst + 'attn_gate'] = read(src + 'attn_gate')
            state[dst + 'pw1.weight'] = read(src + 'pw1')
            state[dst + 'pw2.weight'] = read(src + 'pw2')
            state[dst + 'dw.weight'] = read(src + 'dw').T[:, None, :]
            for mlp in ('hadamard_mlp_0.', 'hadamard_mlp.'):
                for name, _ in layer.hadamard_mlp.named_parameters():
                    state[dst + mlp + name] = read(src + mlp + name)
        model.load_state_dict(state, strict=True)
        return model

    def forward(self, pcm: torch.Tensor, quant: bool = True, kv_quant: bool = True) -> torch.Tensor:
        x = self.stem(self.frontend(pcm), quant)
        cfg = self.config
        cos, sin = precompute_rope_freqs(cfg.qk_head_dim, x.shape[1], cfg.rope_theta)
        cos, sin = cos.to(x.device), sin.to(x.device)
        stream = x.unsqueeze(2).expand(-1, -1, cfg.mhc_lanes, -1)
        # One unpadded clip needs neither a padding mask nor a causal mask.
        for layer in self.layers:
            stream = layer(stream, None, cos, sin, None, None, self.hada_p1, self.hada_p2,
                           quant, kv_quant)
        return self.final_norm(stream.mean(2))[0]
