"""Make two local Needle BOS groups for the Q8x1 experiment (not a model export).

    python -m deploy.vexii.rtl.cq_planes output/cq-test

The generated header contains actual weights and must stay local.
"""
import argparse
from pathlib import Path

import numpy as np

from deploy.cactus_vexii import _probe, _validate
from MiCoCact import CactArchive
from mico_cactus.artifacts import verify
from needle_ref import fake_quant_act, rms_unit


def _walsh(n):
    h = np.ones((1, 1), dtype=np.int32)
    while len(h) < n:
        h = np.block([[h, h], [h, -h]])
    return h


def _float(x):
    return float(np.float32(x)).hex() + 'f'


def _array(a, fmt=str):
    return '{' + ','.join(map(fmt, np.asarray(a).ravel())) + '}'


def _group(a, name, x):
    bits = a.record(name)['bits']
    indices, norms = a.cq_indices(name)
    levels = 1 << bits
    # First row, first group exercising every centroid, not a cherry-picked fit.
    groups = indices[0].reshape(-1, 128)
    g = next(i for i, group in enumerate(groups) if len(set(group)) == levels)
    idx = groups[g]
    packed = np.frombuffer(a.blob(name), np.uint8, count=16*bits, offset=g*16*bits)
    book = a.codebooks[levels-4:2*levels-4].astype(np.float64)
    if np.ptp(np.diff(book)) < 1e-4:
        raise ValueError('expected nonuniform CQ centroids')
    h = _walsh(levels)
    coeff = h @ book / levels
    np.testing.assert_allclose(coeff @ h, book, rtol=0, atol=1e-12)
    signs = h[1:, idx]
    planes = np.packbits(signs < 0, axis=1, bitorder='little').view(np.int8)

    # A8 is quantized over the entire row, before selecting the group. The
    # target independently computes FWHT(q), the signed split and all dots.
    sl = slice(128*g, 128*(g+1))
    scale = np.abs(x).max() / np.float32(127)
    q = np.rint(x[sl] / scale).astype(np.int32)
    u = q @ _walsh(128)
    lo = (u + 128) % 256 - 128
    hi = (u - lo) // 256
    dots = np.stack([lo, hi]) @ signs.T
    np.testing.assert_array_equal(dots[0] + 256*dots[1], signs @ u)
    norm = np.float16(norms[0, g])
    ref = a.f32(name)[0, sl] @ fake_quant_act(x)[sl]
    np.testing.assert_allclose((book[idx] @ u) * float(norm) * scale / np.sqrt(128.), ref,
                               atol=2e-7, rtol=2e-6)
    return f'''// {name}, row 0, group {g}
static PlaneCase cq{bits} = {{
    .bits = {bits}, .norm = {int(norm.view(np.uint16))}, .scale = {_float(scale)}, .ref = {_float(ref)},
    .q = {_array(q)}, .packed = {_array(packed)}, .planes = {_array(planes)},
    .book = {_array(book, _float)}, .coeff = {_array(coeff, _float)}, .dots = {_array(dots)}
}};
'''


def generate(out):
    archive = CactArchive(verify('needle3'))
    bos = _validate(archive).bos
    d = archive.config.d_model
    probe, _ = _probe(archive, bos)
    emb = archive.f32('embedding')[bos] * np.float32(np.sqrt(d))
    header = _group(archive, 'layer00.q_proj', np.frombuffer(probe, '<f4', count=d))
    header += _group(archive, 'mhc_phi_pre', rms_unit(np.tile(emb, 4)))
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'cq_fixture.h').open('x') as f:
        f.write(header)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path)
    generate(cli.parse_args().out)
