"""Vivado out-of-context area and timing for a single 64-bit-bus VpuCfu.

    python -m deploy.vexii.rtl.vpu_ppa VpuCfu.v output/vpu-route

Default part and 4 ns period match VexiiMico's SoC script. The clock is *not*
relaxed after routing. An OOC result is not a system clock or a board Fmax.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess


def read_metrics(out, stage):
    log = (out / 'console.log').read_text(errors='replace')
    if log.splitlines().count(f'VPU_OOC_DONE stage={stage}') != 1 or re.search(r'^ERROR:', log, re.M):
        raise ValueError(f'incomplete Vivado run: {out}')
    timing = dict(line.split('\t', 1) for line in (out / 'timing.tsv').read_text().splitlines())
    timing['clocked_cells'] = int(timing['clocked_cells'])
    for key in ('period_ns', 'setup_ns', 'hold_ns', 'reg_to_reg_setup_ns'):
        timing[key] = float(timing[key])
        if not math.isfinite(timing[key]):
            raise ValueError(f'missing timing value: {key}')
    # Fully constrained does not imply timing closure; retain negative slack.
    timing['setup_hold_met'] = min(timing['setup_ns'], timing['hold_ns']) >= 0
    coverage = (out / 'coverage.rpt').read_text()
    checks = re.findall(r'^\d+\. checking (\w+) \((\d+)\)', coverage, re.M)
    required = {'no_clock', 'unconstrained_internal_endpoints', 'no_input_delay', 'no_output_delay'}
    if not required.issubset(dict(checks)) or any(int(val) for _, val in checks):
        raise ValueError(f'missing or failed timing coverage: {out / "coverage.rpt"}')
    rows = (out / 'utilization.rpt').read_text().splitlines()
    values = {}
    for key, label in [('lut', 'CLB LUTs'), ('lut_memory', 'LUT as Memory'),
                       ('ff', 'Register as Flip Flop'), ('dsp', 'DSPs'), ('bram_tiles', 'Block RAM Tile')]:
        # Routed CLB logic and CLB distribution tables both include LUT as Memory.
        matches = {s.split('|')[2].strip() for s in rows
                   if s.startswith('|') and s.split('|')[1].strip().rstrip('*') == label}
        if len(matches) != 1:
            raise ValueError(f'missing or inconsistent utilization: {label}')
        value = matches.pop()
        values[key] = float(value) if key == 'bram_tiles' else int(value)
    return {'timing': timing, 'resources': values,
            'critical_warnings': len(re.findall(r'^CRITICAL WARNING:', log, re.M))}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('verilog', type=Path, help='single-file Verilog with top VpuCfu')
    cli.add_argument('output', type=Path, help='new directory; never reuse a previous run')
    cli.add_argument('--clock', default='clk', help='input clock port, e.g. socCtrl_systemClk')
    cli.add_argument('--period-ns', type=float, default=4.0)
    cli.add_argument('--part', default='xcau25p-sfvb784-1-i')
    cli.add_argument('--threads', type=int, choices=(2, 3, 4), default=2)
    cli.add_argument('--stage', choices=('synth', 'route'), default='route')
    args = cli.parse_args()
    if not args.verilog.is_file() or not re.fullmatch(r'[a-zA-Z_][a-zA-Z_0-9]*', args.clock):
        cli.error('provide a single Verilog file and a simple clock port name')
    if not math.isfinite(args.period_ns) or args.period_ns <= 0:
        cli.error('period must be finite and positive')
    rtl, out = args.verilog.resolve(), args.output.resolve()
    tcl = Path(__file__).resolve().with_suffix('.tcl')
    out.mkdir(parents=True)
    home, tmp = out / 'home', out / 'tmp'
    home.mkdir()
    tmp.mkdir()
    env = dict(os.environ, HOME=str(home), TMPDIR=str(tmp), XILINX_LOCAL_USER_DATA=str(home))
    cmd = ['vivado', '-mode', 'batch', '-source', str(tcl), '-tclargs', str(rtl), args.part,
           args.clock, str(args.period_ns), str(args.threads), args.stage]
    digest = hashlib.sha256(rtl.read_bytes()).hexdigest()
    with (out / 'console.log').open('x') as log:
        subprocess.run(cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if hashlib.sha256(rtl.read_bytes()).hexdigest() != digest:
        raise ValueError('RTL changed while running Vivado')
    result = dict(top='VpuCfu', stage=args.stage, part=args.part, clock=args.clock,
                  rtl_sha256=digest, command=cmd, **read_metrics(out, args.stage))
    text = json.dumps(result, indent=2)
    (out / 'metrics.json').write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
