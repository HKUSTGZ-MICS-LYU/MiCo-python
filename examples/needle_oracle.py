#!/usr/bin/env python3
"""Capture reference outputs from the prebuilt Needle 3 engine.

The engine is the only oracle that needs neither JAX nor the master checkpoint,
and its end-to-end JSON is the comparison a user of the port actually cares
about (see ``doc/NEEDLE_PORT.md``).  This script records, for a fixed prompt
set and tool schema, the engine's response with the timing-dependent fields
normalised out, so a C or Python port can be diffed against it offline.

    python examples/needle_fetch.py --with-engine
    python examples/needle_oracle.py                 # capture + write fixtures
    python examples/needle_oracle.py --list          # show the prompt set
    python examples/needle_oracle.py --check out.json  # diff a port's output

Artifacts are written under ``project/tests/data/needle/`` so the MiCo-SW
submodule carries them next to the fixtures the C tests consume.
"""

import argparse
import json
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
DEFAULT_ENGINE = os.path.join(REPO, "data", "needle", "linux-x86_64", "needle")
DEFAULT_MODEL = os.path.join(REPO, "data", "needle", "needle3.cact")
OUT_DIR = os.path.join(REPO, "project", "tests", "data", "needle")

# Timing / machine dependent fields the port cannot and should not reproduce.
VOLATILE = ("prefill_tps", "decode_tps", "peak_ram_mb")

#: A two-tool smart-home surface, kept small because Needle is trained on small
#: tool sets and accuracy falls once the prefix grows past roughly two dozen.
TOOLS = [
    {
        "name": "set_lights",
        "description": "Turn a room's lights on or off and set brightness",
        "parameters": {
            "type": "object",
            "properties": {
                "room": {"type": "string"},
                "on": {"type": "boolean"},
                "brightness": {"type": "integer", "minimum": 0, "maximum": 100},
            },
            "required": ["room", "on"],
        },
    },
    {
        "name": "set_thermostat",
        "description": "Set the thermostat temperature and mode",
        "parameters": {
            "type": "object",
            "properties": {
                "temperature": {"type": "integer", "minimum": 5, "maximum": 35},
                "mode": {"type": "string", "enum": ["heat", "cool", "auto"]},
            },
            "required": ["temperature"],
        },
    },
]

#: name -> (prompt, system, max_new_tokens, note)
PROMPTS = [
    ("single_call", "turn on the kitchen lights", None, 128,
     "one tool, one argument derived from the request verb"),
    ("two_calls", "turn off the bedroom lights and set the temperature to 21", None, 192,
     "two calls in request order"),
    ("refusal", "what is the capital of France", None, 128,
     "off-topic input must return an empty function_calls list, not a guess"),
    ("brightness", "dim the living room to 30 percent", None, 128,
     "numeric argument taken from the request"),
    ("enum_arg", "set the thermostat to 22 degrees in heat mode", None, 128,
     "enum argument constrained by the schema"),
    ("implicit_room", "make it brighter in the study", None, 128,
     "optional argument omitted when the request does not evidence it"),
    (
        "long_context",
        "The activation code for the north wing is ZEBRA-42. "
        + "Report the current status of each sensor in the building. "
        + " ".join(
            f"Sensor {i} reports nominal readings with no deviation from the "
            f"rolling baseline recorded over the previous maintenance cycle."
            for i in range(1, 40)
        )
        + " Now turn on the north wing lights.",
        "device: gateway-7; battery: 88",
        128,
        "well past the 256-token kv_window; probes whether the window bounds the cache",
    ),
]


def normalise(obj: dict) -> dict:
    return {k: v for k, v in obj.items() if k not in VOLATILE}


def run_engine(engine, model, prompt, tools_path, system=None, max_new=128,
               depth=None, threads=2):
    cmd = [engine, "--model", model, "--tools", tools_path, "--prompt", prompt,
           "--max", str(max_new), "--threads", str(threads)]
    if system:
        path = os.path.join("/tmp", "needle_oracle_system.txt")
        with open(path, "w") as fh:
            fh.write(system)
        cmd += ["--system", path]
    if depth:
        cmd += ["--depth", str(depth)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0:
        raise RuntimeError(f"engine failed ({proc.returncode}): {proc.stderr[:400]}")
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            return normalise(json.loads(line))
    raise RuntimeError(f"engine produced no JSON: {proc.stdout[:400]!r}")


def capture(engine, model, depth=None, out_name="oracle.json", slice_depth=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    tools_path = os.path.join(OUT_DIR, "tools.json")
    with open(tools_path, "w") as fh:
        json.dump(TOOLS, fh, indent=2)
        fh.write("\n")

    cases = []
    for name, prompt, system, max_new, note in PROMPTS:
        out = run_engine(engine, model, prompt, tools_path, system, max_new, depth)
        cases.append({
            "name": name,
            "prompt": prompt,
            "system": system,
            "max_new_tokens": max_new,
            "note": note,
            "expected": out,
        })
        calls = out.get("function_calls") or []
        print(f"  {name:14s} calls={len(calls)} confidence={out.get('confidence')} "
              f"reasoning={str(out.get('reasoning'))[:48]!r}")

    payload = {
        "engine": os.path.basename(engine),
        "model": os.path.basename(model),
        "depth": depth,
        "slice_depth": slice_depth,
        "volatile_fields_removed": list(VOLATILE),
        "tools": TOOLS,
        "cases": cases,
    }
    out_path = os.path.join(OUT_DIR, out_name)
    with open(out_path, "w") as fh:
        json.dump(payload, fh, indent=2, sort_keys=False)
        fh.write("\n")
    print(f"wrote {out_path} ({len(cases)} cases, {os.path.getsize(out_path)} bytes)")
    return out_path


def check(engine, model, oracle_path, depth=None):
    with open(oracle_path) as fh:
        payload = json.load(fh)
    tools_path = os.path.join(os.path.dirname(oracle_path), "tools.json")
    if not os.path.exists(tools_path):
        with open(tools_path, "w") as fh:
            json.dump(payload["tools"], fh, indent=2)
    bad = 0
    for case in payload["cases"]:
        got = run_engine(engine, model, case["prompt"], tools_path, case["system"],
                         case["max_new_tokens"], depth or payload.get("depth"))
        if got != case["expected"]:
            bad += 1
            print(f"  MISMATCH {case['name']}")
            for key in sorted(set(got) | set(case["expected"])):
                if got.get(key) != case["expected"].get(key):
                    print(f"    {key}: got={got.get(key)!r} want={case['expected'].get(key)!r}")
        else:
            print(f"  ok       {case['name']}")
    print(f"{len(payload['cases']) - bad}/{len(payload['cases'])} cases match")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=DEFAULT_ENGINE)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--depth", type=int, default=None,
                    help="ladder depth; note it does NOT reduce compute in this "
                         "engine build, see doc/NEEDLE_PORT.md")
    ap.add_argument("--slice-depth", type=int, default=None, metavar="N",
                    help="slice the archive to N layers first and capture against "
                         "the sliced file; rungs are the bare-metal footprint target")
    ap.add_argument("--list", action="store_true", help="show the prompt set")
    ap.add_argument("--check", metavar="ORACLE_JSON", default=None,
                    help="re-run the engine and diff against a captured oracle")
    args = ap.parse_args()

    if args.list:
        for name, prompt, system, max_new, note in PROMPTS:
            print(f"{name:14s} max_new={max_new:4d}  {note}")
            print(f"               prompt: {prompt[:88]}{'...' if len(prompt) > 88 else ''}")
        return 0

    if not os.path.exists(args.engine):
        print(f"engine not found: {args.engine}\n"
              f"run: python examples/needle_fetch.py --with-engine", file=sys.stderr)
        return 1
    if not os.path.exists(args.model):
        print(f"model not found: {args.model}\n"
              f"run: python examples/needle_fetch.py", file=sys.stderr)
        return 1

    if args.check:
        return check(args.engine, args.model, args.check, args.depth)

    model = args.model
    out_name = "oracle.json"
    if args.slice_depth:
        from MiCoCact import slice_archive

        model = os.path.join("/tmp", f"needle_l{args.slice_depth}.cact")
        info = slice_archive(args.model, args.slice_depth, model)
        out_name = f"oracle_l{args.slice_depth}.json"
        print(f"sliced to depth {args.slice_depth}: {info['bytes'] / 1e6:.2f} MB, "
              f"kept {info['kept_layers']}, sites {info['engram_sites']}, "
              f"global {info['global_layers']}")

    print(f"capturing {len(PROMPTS)} cases with {args.engine}")
    capture(args.engine, model, args.depth, out_name, args.slice_depth)
    return 0


if __name__ == "__main__":
    sys.exit(main())
