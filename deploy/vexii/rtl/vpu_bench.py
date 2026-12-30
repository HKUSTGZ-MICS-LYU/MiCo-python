"""Run the same Q8 ELFs on selectable MiCo VPU implementations (64-bit GETs)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess


ROOT = Path(__file__).resolve().parents[3]
RTL = ROOT / 'deploy/vexii/rtl'
MODES = ('legacy', 'async', 'score', 'chain', 'both')
CASES = ((32, 48, 96, 0), (65, 64, 120, 0), (32, 128, 128, 1))


def expected(length, schedule):
    """Mirror the shape/alignment contract, not the assembled instruction stream."""
    block = length // 8
    # Eight boundary checks and the three timed cases (warmup plus five).
    # The zero-row call does not configure. Misaligned and zero-K calls do.
    checks = [(3, 0, 0, 0), (1, 17, 17, 0), (5, 0, 72, 0), (5, 64, 73, 0),
              (7, 71, 80, 0), (3, 19, 19, 1), (1, 128, 128, 1), (27, 103, 104, 0)]
    loads = dots = 0
    work = checks + list(CASES) * 6
    for n, k, stride, mat in work:
        parts = k // block
        if mat and schedule == 0:
            aligned = sum((i*k | j*k) % 8 == 0 for i in range(2) for j in range(n))
            loads += 2 * aligned * parts
            dots += aligned * parts
        elif n == 1 or stride % 8 == 0:
            queries = (n + 7) // 8 if parts > 1 and n >= 24 else 1
            loads += (1 + mat) * (n + queries) * parts
            dots += (1 + mat) * n * parts
    return (len(work), loads, dots, 0)


def record(log, profile, length, width, schedule):
    if (log.splitlines().count('VPU_SCHEDULE_PASS') != 1 or 'VPU_BAD' in log or
            log.splitlines().count('CACTUS_SOC_RTL_PASS') != 1):
        raise ValueError('missing or failed VPU check')

    def fields(prefix):
        line, = [s[len(prefix):] for s in log.splitlines() if s.startswith(prefix)]
        return {k: int(v) for k, v in (w.split('=') for w in line.split())}

    commits = fields('SOC_COMMITS mode=cfu ')
    trace = fields(f'VPU_TRACE mode={profile} ')
    if tuple(commits[k] for k in ('CONFIG', 'LOAD', 'VDOT', 'DOTP8x8')) != expected(length, schedule):
        raise ValueError(f'unexpected committed instruction counts: {commits}')
    if (trace['gets'] != commits['LOAD'] * (length // 64) or
            trace['slices'] != commits['VDOT'] * (length // width) or
            trace['early'] != (0 if profile == 'legacy' else commits['LOAD']) or
            trace['peak'] != (2 if profile in ('score', 'both') else 1) or
            min(trace['chained'], trace['independent']) < 0 or
            trace['chained'] + trace['independent'] > trace['slices'] or
            (trace['chained'] and (profile not in ('chain', 'both') or width == length)) or
            (trace['independent'] and (schedule != 2 or profile not in ('score', 'both', 'chain')))):
        raise ValueError(f'inconsistent overlap trace: {trace}')
    samples = {}
    for n, k, stride, mat in CASES:
        pattern = rf'^VPU_CASE rows={n} dim={k} stride={stride} mat={mat} cycles ([0-9 ]+)$'
        times, = re.findall(pattern, log, re.M)
        values = list(map(int, times.split()))
        if len(values) != 5 or min(values) <= 0:
            raise ValueError('need five positive samples')
        samples[f'{1+mat}x{n}x{k}'] = values
    return dict(commits=commits, trace=trace, samples=samples,
                median_cycles={k: median(v) for k, v in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--vlen', type=int, choices=(128, 256, 512), default=512)
    parser.add_argument('--mac', type=int, choices=(32, 64, 128, 256, 512), default=128)
    parser.add_argument('--regs', type=int, choices=(2, 4, 8), default=4)
    parser.add_argument('--pipe', action='store_true', help='register the MAC inputs')
    parser.add_argument('--schedules', type=int, choices=(0, 1, 2), nargs='+', default=[1, 2])
    parser.add_argument('--modes', choices=MODES, nargs='+', default=MODES)
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes) or len(set(args.schedules)) != len(args.schedules):
        parser.error('each mode and schedule must be unique')
    if args.mac > args.vlen or (args.regs == 2 and 2 in args.schedules):
        parser.error('MAC must fit the vector and schedule 2 needs at least 4 registers')
    out = args.out.resolve()
    out.mkdir(parents=True)
    classes = subprocess.check_output([RTL/'vpu-classes.sh'], cwd=ROOT, text=True).strip()
    env = dict(os.environ, SOC_MODE='cfu', VPU_CLASSES=classes, VPU_VLEN=str(args.vlen),
               VPU_MAC=str(args.mac), VPU_REGS=str(args.regs), VPU_PIPE=str(int(args.pipe)),
               VPU_MONITOR='1', RTL_WORK=str(out/'rtl'))
    results = dict(vlen=args.vlen, mac=args.mac, regs=args.regs, bus=64, pipe=args.pipe, classes=classes, schedules={})
    for s in args.schedules:
        d = out/f's{s}'
        d.mkdir()
        cmd = ['make', '-C', 'project', '-j3', 'MAIN=tests/vpu_schedule_test', 'TARGET=vexii_soc',
               'OPT=cfu ref', f'VPU_SCHEDULE={s}', 'MARCH=rv32imafc_zifencei', f'VLEN={args.vlen}',
               'SPRAM=1', 'RAM_SIZE=256K', 'SPARSE_RAM_SIZE=64M', f'BUILD={d}/obj', f'PROGRAM={d}/test', 'compile']
        for name, extra in [('commands', ['-n']), ('build', [])]:
            with (d/f'{name}.log').open('x') as f:
                subprocess.run(cmd+extra, cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT)
        elf = d/'test.elf'
        cases = results['schedules'][s] = dict(sha256=hashlib.sha256(elf.read_bytes()).hexdigest(), modes={})
        for mode in args.modes:
            log = d/f'{mode}.log'
            print('Running', log, flush=True)
            with log.open('x') as f:
                subprocess.run([RTL/'run.sh', elf], cwd=ROOT, env=dict(env, VPU_MODE=mode),
                               stdout=f, stderr=subprocess.STDOUT, check=True, timeout=600)
            rec = cases['modes'][mode] = record(log.read_text(), mode, args.vlen, args.mac, s)
            print(rec['median_cycles'], rec['trace'], flush=True)
    (out/'results.json').write_text(json.dumps(results, indent=2)+'\n')


if __name__ == '__main__':
    main()
