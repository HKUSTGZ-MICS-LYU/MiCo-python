"""Offline Needle 3 terminal: one independent request per line, no tool execution."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from .artifacts import check_host, verify
from .official import run_official


def smart_home(weights):
    check_host()
    library = verify('engine')
    from cactus.environments import smart_home as suite

    tools = [tool._cactus_tool for tool in suite.TOOLS]

    def reply(text):
        payload = {'text': text, 'tools': tools, 'system': suite.SYSTEM}
        result = run_official('needle3', 'complete', weights=weights, library=library, payload=payload)['result']
        if not result.get('success') or result.get('error_code') == 'truncated':
            raise ValueError(result.get('error') or result.get('error_code') or 'generation failed')
        return json.dumps(result['function_calls'], ensure_ascii=False)

    return reply


def raw_host(weights):
    # Use the unmodified MiCo ROW kernel, without replacing project/needle.elf.
    root = Path(__file__).resolve().parents[1]
    out = root / 'output/needle-interactive'
    elf = out / 'needle.elf'
    subprocess.run(['make', '-C', str(root / 'project'), '-j4', 'MAIN=needle', 'TARGET=host', 'OPT=ref',
                    f'BUILD={out}/obj', f'PROGRAM={out}/needle', f'NEEDLE_CACT={weights.resolve()}',
                    'EXTRA_CFLAGS=-ffp-contract=off -fno-strict-aliasing', str(elf)],
                   check=True, stdout=subprocess.DEVNULL)

    def reply(text):
        if len(text.encode()) > 1024:
            raise ValueError('Input too long for the host tokenizer')
        proc = subprocess.run([elf, '--prompt', text, '--max-new', '32', '--dump-ids'],
                              stdout=subprocess.PIPE, encoding='utf-8', errors='replace')
        _, marker, answer = proc.stdout.partition('\ngen_text:')
        if proc.returncode or not marker:
            raise ValueError('Host generation failed; try a shorter prompt')
        return answer.strip() or '(empty)'

    return reply


def interact(reply):
    tty = sys.stdin.isatty()
    while True:
        try:
            text = input('You> ' if tty else '').strip()
        except EOFError:
            return
        if text in ('/quit', '/exit'):
            return
        if not text:
            continue
        try:
            print(('Needle> ' if tty else '') + reply(text), flush=True)
        except (ValueError, RuntimeError, OSError) as exc:
            print(f'Needle: {exc}', file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', action='store_true', help='MiCo host C raw continuation instead of SDK smart home')
    args = parser.parse_args()
    weights = verify('needle3')
    reply = raw_host(weights) if args.raw else smart_home(weights)
    if sys.stdin.isatty():
        mode = 'MiCo host C · raw completion (32 tokens)' if args.raw else 'Smart home · proposals only, no execution'
        print(f'Needle 3 · {mode} · /quit to exit')
        print('Try: Turn on the kitchen lights.')
    interact(reply)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Needle: {exc}')
