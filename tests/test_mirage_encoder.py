"""Offline Mirage backbone tests. No SDK, image codec or download required."""

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from MiCoCact import MirageArchive
from models.Mirage import MirageEncoder
from needle_ref import _sigmoid, _silu, _softmax, apply_rope, zcrmsnorm


WEIGHTS = Path(__file__).resolve().parents[1] / 'data/cactus/mirage.cact'


def _tiny():
    # Two attention layers, a single KV head and a 3x3 grid with two registers.
    stem = (3, 4, 5, 6, 8)
    manifest = (4721, 8192, 96, 5, *stem, 0, 1, 5, 3, 2, 2, 1, 8, 4, 10000) + (0,) * 17
    rng = np.random.default_rng(385)
    tensors = {}

    def put(key, *shape):
        tensors[key] = rng.normal(0, .3, shape).astype(np.float32)

    put('stem/w0', 27, stem[0])
    for i, width in enumerate(stem):
        put(f'stem/norm_{i}/scale', width)
        if i:
            put(f'stem/dw_{i}', 9, stem[i-1])
            put(f'stem/pw_{i}/kernel', stem[i-1], width)
    for prefix in ('body_0/', 'top_0/', 'top_1/'):
        put(prefix + 'hconv_norm/scale', 8)
        put(prefix + 'hconv/gate_bias', 8)
        for kind in ('gate', 'value', 'out'):
            put(prefix + f'hconv/{kind}_conv', 8, 5)
    put('body_0/mix_norm/scale', 8)
    for kind in ('value', 'gate', 'down'):
        put('body_0/mix/dw_' + kind, 9, 8)
        if kind != 'down':
            put('body_0/mix/b_' + kind, 8)
    for key in ('gamma', 'beta'):
        put('body_0/grn/' + key, 8)
    for i in range(2):
        p = f'top_{i}/'
        put(f'level_norm_{i}/scale', 8)
        put(p + 'attn_gate', 1)
        for key in ('attn_norm', 'post_attn_norm', 'self_attn/q_norm', 'self_attn/k_norm'):
            put(p + key + '/scale', 8)
        for proj, width in (('q', 16), ('k', 8), ('v', 4), ('gate', 8), ('out', 8)):
            put(p + f'self_attn/{proj}_proj/kernel', width, 8)
    put('registers', 2, 8)
    put('enc_norm/scale', 8)
    put('level_gates', 2, 8)
    return SimpleNamespace(manifest=manifest, f32=tensors.__getitem__)


def _spatial(x, weight, stride=1, rgb=False):
    """Channels-last sum over individual 3x3 taps, not torch convolution."""
    n = len(x)
    padded = np.pad(x, ((1, 1), (1, 1), (0, 0)))
    total = 0
    for tap, w in enumerate(weight.reshape(9, -1, weight.shape[-1])):
        i, j = divmod(tap, 3)
        window = padded[i:i+n:stride, j:j+n:stride]
        total = total + (window @ w if rgb else window * w[0])
    return total


def _reference(archive, pixels, extent):
    """Independent NumPy oracle for the tiny and released single-KV-head models."""
    m = archive.manifest
    d, layers, heads, qk = (int(m[i]) for i in (8, 13, 14, 16))

    def read(name):
        # Accumulate dense products in double: their reduction order differs
        # from the butterflies, especially after 28 blocks on boundary cells.
        return archive.f32(name).astype(np.float64)

    def norm(x, name):
        return zcrmsnorm(x, read(name + '/scale'))

    # Sequency order is bit-reversed Gray code, not the ordinary Sylvester order.
    h = np.ones((1, 1), np.float64)
    while len(h) < d:
        h = np.block([[h, h], [h, -h]])
    bits = d.bit_length() - 1
    rows = [int(f'{i ^ (i >> 1):0{bits}b}'[::-1], 2) for i in range(d)]
    walsh = h[rows] * (d ** -.5)

    def hconv(x, p):
        def band(name):
            taps = read(p + 'hconv/' + name + '_conv')
            radius = taps.shape[1] // 2
            matrix = np.zeros((d, d), np.float64)
            for i in range(d):
                lo, hi = max(0, i-radius), min(d, i+radius+1)
                matrix[lo:hi, i] = taps[i, lo-i+radius:hi-i+radius]
            return matrix

        u = norm(x, p + 'hconv_norm') @ walsh
        g = u @ band('gate') + read(p + 'hconv/gate_bias')
        gelu = .5 * g * (1 + np.tanh(.7978845608 * (g + .044715 * g**3)))
        return (gelu * (u @ band('value'))) @ band('out') @ walsh

    x = pixels.astype(np.float32) / 127.5 - 1
    stages = {}
    for i in range(5):
        if i:
            x = _spatial(x, read(f'stem/dw_{i}'), 2) @ read(f'stem/pw_{i}/kernel')
        else:
            x = _spatial(x, read('stem/w0'), 2, rgb=True)
        stride = 2 ** (i + 1)
        valid = np.zeros(x.shape[:2], bool)
        height, width = ((n + stride - 1) // stride for n in extent)
        valid[:height, :width] = True
        x = _silu(norm(x, f'stem/norm_{i}')) * valid[..., None]
        if stride in (4, 8, 16):
            stages[stride] = x

    grid = len(x)
    x, valid = x.reshape(-1, d), valid.ravel()
    for i in range(int(m[10])):
        p = f'body_{i}/'
        z = norm(x, p + 'mix_norm').reshape(grid, grid, d)
        gate = _spatial(z, read(p + 'mix/dw_gate')) + read(p + 'mix/b_gate')
        value = _spatial(z, read(p + 'mix/dw_value')) + read(p + 'mix/b_value')
        x += _spatial(value * _silu(gate), read(p + 'mix/dw_down')).reshape(-1, d) * valid[:, None]
        h = hconv(x, p)
        spread = np.sqrt((h[valid] ** 2).sum(0) + 1e-6)
        response = spread / (spread.mean() + 1e-6)
        x[valid] += h[valid] * (1 + read(p + 'grn/gamma') * response) + read(p + 'grn/beta')

    # Remove padding keys and queries physically instead of broadcasting a mask.
    registers = read('registers')
    x = np.concatenate((x[valid], registers))
    rows, cols = np.nonzero(valid.reshape(grid, grid))
    f = np.float32(m[18]) ** (-np.arange(qk // 4, dtype=np.float32) / (qk // 4))
    angles = np.concatenate((np.outer(rows, f), np.outer(cols, f)), axis=1)
    angles = np.pad(angles.astype(np.float32), ((0, len(registers)), (0, 0)))
    levels = []
    for i in range(layers):
        levels.append(x[:len(rows)])
        p, a = f'top_{i}/', f'top_{i}/self_attn/'
        z = norm(x, p + 'attn_norm')
        q = (z @ read(a + 'q_proj/kernel').T).reshape(len(x), heads, qk).transpose(1, 0, 2)
        k = z @ read(a + 'k_proj/kernel').T
        v = z @ read(a + 'v_proj/kernel').T
        q = apply_rope(norm(q, a + 'q_norm'), np.cos(angles), np.sin(angles))
        k = apply_rope(norm(k, a + 'k_norm'), np.cos(angles), np.sin(angles))
        h = _softmax(q @ k.T / (qk ** .5)) @ v
        h = h.transpose(1, 0, 2).reshape(len(x), -1) * _sigmoid(z @ read(a + 'gate_proj/kernel').T)
        h = h @ read(a + 'out_proj/kernel').T
        x = x + _sigmoid(read(p + 'attn_gate')) * norm(h, p + 'post_attn_norm')
        x = x + hconv(x, p)
    gates = read('level_gates')
    result = norm(x[:len(rows)], 'enc_norm')
    result += sum(norm(level, f'level_norm_{i}') * gates[i] for i, level in enumerate(levels))
    return result, valid, stages


class TestMirageEncoder(unittest.TestCase):
    @torch.inference_mode()
    def _compare(self, archive, extent, atol):
        model = MirageEncoder.from_archive(archive).eval()
        height, width = extent
        pixels = np.full((model.canvas, model.canvas, 3), 128, np.uint8)
        rng = np.random.default_rng(42)
        pixels[:height, :width] = rng.integers(0, 256, (height, width, 3), np.uint8)
        expected, mask, refs = _reference(archive, pixels, extent)
        image = torch.from_numpy(pixels)
        enc, valid, stages = model.features(image, extent)
        self.assertEqual(model.config.num_layers, archive.manifest[13])
        self.assertEqual(valid.dtype, torch.bool)
        self.assertEqual(enc.dtype, torch.float32)
        np.testing.assert_array_equal(valid.numpy(), mask)
        self.assertEqual(enc[~valid].count_nonzero(), 0)
        self.assertEqual(set(stages), {4, 8, 16})
        for stride, stage in stages.items():
            np.testing.assert_allclose(stage.numpy(), refs[stride], atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(enc[valid].numpy(), expected, atol=atol, rtol=1e-5)
        torch.testing.assert_close(model(image, extent), enc[valid])

    def test_small_square_portrait_and_partial_row(self):
        for extent in ((96, 96), (96, 33), (1, 96)):
            with self.subTest(extent=extent):
                self._compare(_tiny(), extent, atol=2e-5)

    @unittest.skipUnless(WEIGHTS.is_file(), 'requires the cached Mirage archive')
    def test_published_encoder(self):
        self._compare(MirageArchive(WEIGHTS), (512, 257), atol=2e-4)

    def test_weights_are_model_state_and_grn_ignores_padding(self):
        archive = _tiny()
        model = MirageEncoder.from_archive(archive)
        archive.f32 = None
        # Restore into a fresh module, not one already carrying archive weights.
        copy = MirageEncoder(model.config, 96, (3, 4, 5, 6, 8), 1, 5, 3, 2).double()
        copy.load_state_dict(model.state_dict(), strict=True)
        self.assertEqual(copy.cos.dtype, torch.float64)
        self.assertEqual(copy.sin.dtype, torch.float64)
        self.assertEqual(model.n_layers, len(model.get_qlayers()))
        pixels = torch.full((96, 96, 3), 128, dtype=torch.uint8)
        y = model(pixels, (96, 32))
        torch.testing.assert_close(copy(pixels, (96, 32)).float(), y)
        y.square().sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))
        grn = model.body[0].grn
        x = torch.arange(16, dtype=torch.float32).reshape(2, 8)
        x[1, 0] = 1e4
        keep = torch.tensor([[True], [False]])
        torch.testing.assert_close(grn(x, keep)[0], grn(x[:1], keep[:1])[0])

    def test_rejects_invalid_inputs_and_kernel_layout(self):
        archive = _tiny()
        model = MirageEncoder.from_archive(archive)
        pixels = torch.zeros(96, 96, 3, dtype=torch.uint8)
        for image in (pixels.float(), pixels[None], pixels[:-1], pixels[..., :1], pixels.numpy()):
            with self.assertRaisesRegex(ValueError, 'pixels'):
                model(image, (96, 96))
        for extent in (None, [96, 96], (96,), (96, 96, 1), (0, 1), (1, -1), (97, 96),
                       (96, 97), (True, 1), (1, 96.0)):
            with self.assertRaisesRegex(ValueError, 'extent'):
                model.features(pixels, extent)
        archive.f32('stem/w0').shape = (3, 27)
        with self.assertRaisesRegex(ValueError, 'stem/w0'):
            MirageEncoder.from_archive(archive)
