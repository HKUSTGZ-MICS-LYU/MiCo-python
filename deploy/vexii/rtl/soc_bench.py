"""Run matched RTL microbenchmarks, not a throughput estimate for a full model.

    python -m deploy.vexii.rtl.soc_bench output/soc-check qk planes tiny
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parents[3]
MAINS = {'qk': 'tests/cactus_qk_test', 'planes': 'tests/cactus_planes_test',
         'tiny': 'tests/needle_vexii_test'}


def measure(name, mode, log):
    """Check application results AND committed instructions before using cycles."""
    lines = log.splitlines()
    records = [line for line in lines if line.startswith('SOC_COMMITS ')]
    if len(records) != 1 or lines.count('CACTUS_SOC_RTL_PASS') != 1:
        raise ValueError('missing or duplicated RTL result')
    fields = dict(token.split('=') for token in records[0].split()[1:])
    if fields.pop('mode') != mode:
        raise ValueError('wrong RTL mode')
    counts = {k: int(v) for k, v in fields.items()}
    # CONFIG, LOAD, VDOT versus DOTP8x8, DOTP8x1. One warmup + five trials.
    # qk also includes a 4-byte-offset test (scalar CFU fallback).
    cfu, simd = {'qk': ((199, 2304, 1152), (4620, 0)),
                 'planes': ((12, 1944, 1728), (0, 6912)),
                 'tiny': ((60, 120, 60), (240, 0))}[name]
    expected = cfu + (0, 0) if mode == 'cfu' else (0, 0, 0) + simd
    if tuple(counts.get(k, 0) for k in ('CONFIG', 'LOAD', 'VDOT', 'DOTP8x8', 'DOTP8x1')) != expected:
        raise ValueError(f'unexpected committed instructions: {counts}')
    samples = {}
    if name == 'qk':
        if 'QK_PASS unaligned=62560' not in lines:
            raise ValueError('missing unaligned check')
        for batch in (1, 32):
            prefix = f'QK_CHECK K=48 rows=32 batch={batch} ref0=-84608 cycles '
            times, = [line[len(prefix):] for line in lines if line.startswith(prefix)]
            samples[f'batch{batch}'] = list(map(int, times.split()))
    elif name == 'planes':
        for bits, dots in ((2, 6), (4, 30)):
            if f'CQ{bits}_PASS dots={dots}' not in lines:
                raise ValueError(f'missing CQ{bits} result')
            rows = re.findall(rf'^CQ{bits} row=(\d+) plane=(\d+) matmul=(\d+)$', log, re.M)
            for i, part in enumerate(('row', 'plane', 'matmul')):
                samples[f'cq{bits}_{part}'] = [int(r[i]) for r in rows]
    elif 'CX_TINY_PASS steps=5 logits=640' not in lines:
        raise ValueError('missing tiny decoder result')
    if any(len(v) != 5 or min(v) <= 0 for v in samples.values()):
        raise ValueError('expected five positive cycle samples')
    return dict(commits=counts, samples=samples, median_cycles={k: median(v) for k, v in samples.items()})


def run(out, name, mode):
    b = out / mode / name
    b.mkdir(parents=True)
    elf = b / f'{name}.elf'
    flags = '-ffp-contract=off -fno-strict-aliasing'
    if name == 'planes':
        flags += f' -I{out}/input-planes'
    opt = mode if name == 'tiny' else mode + ' ref'
    cmd = ['make', '-j3', '-C', 'project', f'MAIN={MAINS[name]}', 'TARGET=vexii_soc',
           f'OPT={opt}', 'VLEN=128', 'SPRAM=1', 'MARCH=rv32imafc_zifencei', 'RAM_SIZE=256K',
           'SPARSE_RAM_SIZE=64M', 'STACK_SIZE=512K', 'HEAP_SIZE=0', f'EXTRA_CFLAGS={flags}',
           f'BUILD={b}', f'PROGRAM={b/name}', 'compile']
    with (b / 'build.log').open('x') as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)
    log = b / 'rtl.log'
    env = dict(os.environ, SOC_MODE=mode, RTL_WORK=str(out / 'rtl'))
    with log.open('x') as f:
        subprocess.run(['deploy/vexii/rtl/run.sh', elf], cwd=ROOT, env=env,
                       stdout=f, stderr=subprocess.STDOUT, check=True)
    return dict(elf_sha256=hashlib.sha256(elf.read_bytes()).hexdigest(), **measure(name, mode, log.read_text()))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('out', type=Path, help='fresh output directory without spaces')
    cli.add_argument('tests', nargs='+', choices=MAINS)
    args = cli.parse_args()
    out = args.out.resolve()
    if any(c.isspace() for c in str(out)) or len(set(args.tests)) != len(args.tests):
        cli.error('use distinct tests and a path without whitespace')
    out.mkdir(parents=True)
    if 'planes' in args.tests:
        from deploy.vexii.rtl.cq_planes import generate
        generate(out / 'input-planes')
    results = {}
    for mode in ('cfu', 'simd'):
        results[mode] = {}
        for name in args.tests:
            print(f'{mode} {name}: logs in {out / mode / name}', flush=True)
            result = results[mode][name] = run(out, name, mode)
            print(result['median_cycles'] or result['commits'], flush=True)
    (out / 'bench.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
