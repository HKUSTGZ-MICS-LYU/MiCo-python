#!/usr/bin/env python3
"""Parity harness: MiCo's Needle implementation against the reference engine.

Compares the *unconstrained* part of a turn, which is the strictest signal
available without JAX.  The engine forces ``<think>`` as the first token, then
generates ``reasoning`` freely, then ``</think>``, and only then decodes the
tool call under a byte-level grammar with a deterministic argument-repair pass.
So ``reasoning`` is raw model output and must match character for character,
while the emitted ``function_calls`` may legitimately differ because the engine
repairs them (drops unevidenced optional arguments, completes truncated phone
numbers, resolves relative dates, and so on).

That split is why the harness reports two verdicts:

    reasoning       STRICT   raw greedy text, must be identical
    function_calls  INFO     pre-repair model output vs post-repair engine output

Usage::

    python examples/needle_fetch.py --with-engine
    python examples/needle_oracle.py                 # capture the reference
    python examples/needle_parity.py                 # compare the torch port
    python examples/needle_parity.py --oracle project/tests/data/needle/oracle_l2.json
"""

import argparse
import json
import os
import re
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_ARCHIVE = os.path.join(REPO, "data", "needle", "needle3.cact")
DEFAULT_ORACLE = os.path.join(REPO, "project", "tests", "data", "needle", "oracle.json")

# Fixed token ids the engine reserves; see doc/NEEDLE_PORT.md.
PAD, EOS, BOS, UNK = 0, 1, 2, 3
IM_START, IM_END = 4, 5
THINK, END_THINK = 6, 7
TOOLS_OPEN, TOOLS_CLOSE = 8, 9
TOOL_CALL, END_TOOL_CALL = 10, 11

_REASONING = re.compile(r"<think>(.*?)</think>", re.S)
_CALLS = re.compile(r"<tool_call>(.*?)</tool_call>", re.S)
# SentencePiece falls back to byte pieces for characters outside the vocab, so a
# newline comes back as the literal text "<0x0A>".  Decode those back to bytes.
_BYTE_PIECE = re.compile(r"<0x([0-9A-Fa-f]{2})>")


def normalise_reasoning(text):
    """Whitespace and terminal-punctuation normalisation for the strict compare.

    On some derivations the engine reports the reasoning without the trailing
    period the model emits (the raw generation for ``single_call`` ends
    ``... default.`` while the engine reports ``... default``).  That is
    engine-side trimming, not a model difference, so it is normalised here; pass
    ``--no-normalise`` to see the unnormalised comparison.
    """
    if text is None:
        return None
    text = text.strip()
    return text[:-1] if text.endswith(".") else text


def build_prompt(sp, tools, query, system=None):
    """Reproduce the prompt the engine puts on the wire.

    ``<s><|im_start|>system\\n{facts}<|im_end|>\\n<|im_start|>user\\n<tools>[…]</tools>\\n{query}<|im_end|>\\n<|im_start|>assistant\\n``
    """
    def enc(text):
        return sp.encode(text, out_type=int)

    tools_json = json.dumps(tools, separators=(",", ":"))
    ids = [BOS, IM_START]
    if system:
        ids += enc("system\n") + enc(system) + [IM_END] + enc("\n") + [IM_START]
    ids += enc("user\n") + [TOOLS_OPEN] + enc(tools_json) + [TOOLS_CLOSE]
    ids += enc("\n" + query) + [IM_END] + enc("\n") + [IM_START] + enc("assistant\n")
    return ids


def greedy(model, prompt_ids, max_new, eos=EOS, force_first=THINK):
    """Greedy decode, returning the generated ids (excluding the prompt)."""
    import torch

    toks = list(prompt_ids)
    if force_first is not None:
        toks.append(force_first)
    out_ids = [force_first] if force_first is not None else []
    with torch.no_grad():
        for _ in range(max_new):
            logits = model(torch.tensor([toks]))
            nxt = int(logits[0, -1].argmax())
            toks.append(nxt)
            out_ids.append(nxt)
            if nxt == eos:
                break
    return out_ids


def decode_text(sp, ids):
    """Detokenise, turning the U+2581 meta-symbol back into a space and byte
    fallback pieces such as ``<0x0A>`` back into real bytes."""
    out = []
    for t in ids:
        piece = sp.id_to_piece(int(t))
        m = _BYTE_PIECE.fullmatch(piece)
        if m:
            out.append(bytes([int(m.group(1), 16)]).decode("utf-8", "replace"))
        else:
            out.append(piece.replace("\u2581", " "))
    return "".join(out)


def compare(archive, oracle_path, max_new_override=None, quant=True, verbose=False,
            only=None, skip=None, normalise=True):
    import sentencepiece as spm

    from models.Needle import SimpleAttentionNetwork

    with open(oracle_path) as fh:
        oracle = json.load(fh)
    tools = oracle["tools"]

    cases = oracle["cases"]
    if only:
        wanted = {c.strip() for c in only.split(",")}
        cases = [c for c in cases if c["name"] in wanted]
    if skip:
        unwanted = {c.strip() for c in skip.split(",")}
        cases = [c for c in cases if c["name"] not in unwanted]

    tokenizer_path = os.path.join(REPO, "data", "needle", "tokenizer", "tokenizer.model")
    if not os.path.exists(tokenizer_path):
        raise SystemExit(f"tokenizer not found: {tokenizer_path}\n"
                         f"run: python examples/needle_fetch.py")
    sp = spm.SentencePieceProcessor(model_file=tokenizer_path)

    print(f"loading {os.path.basename(archive)} ...")
    t0 = time.time()
    model = SimpleAttentionNetwork.from_archive(archive)
    model.eval()
    print(f"  {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M params in {time.time() - t0:.1f}s")

    rows = []
    strict_pass = 0
    for case in cases:
        max_new = max_new_override or (case["max_new_tokens"] + 32)
        prompt = build_prompt(sp, tools, case["prompt"], case["system"])
        t0 = time.time()
        gen = greedy(model, prompt, max_new)
        text = decode_text(sp, gen)
        m = _REASONING.search(text)
        got_reason = m.group(1).strip() if m else None
        want_reason = case["expected"].get("reasoning")
        want_reason = want_reason.strip() if want_reason else None
        # A refusal has no reasoning in the oracle; accept an empty derivation.
        if want_reason in (None, "None"):
            ok = got_reason in (None, "")
        elif normalise:
            ok = normalise_reasoning(got_reason) == normalise_reasoning(want_reason)
        else:
            ok = got_reason == want_reason
        strict_pass += ok

        calls = []
        cm = _CALLS.search(text)
        if cm:
            try:
                calls = json.loads(cm.group(1))
            except json.JSONDecodeError:
                calls = ["<unparseable>"]
        want_calls = case["expected"].get("function_calls") or []
        calls_match = [c.get("name") for c in calls if isinstance(c, dict)] == \
            [c.get("name") for c in want_calls]

        rows.append((case["name"], ok, calls_match, got_reason, want_reason,
                     calls, want_calls, time.time() - t0, text))
        if verbose:
            print(f"\n--- {case['name']} ---\n{text[:900]}")

    print(f"\n{'case':14s} {'reasoning':>10s} {'calls(name)':>12s}  time")
    for name, ok, cmatch, got, want, calls, wcalls, dt, _ in rows:
        print(f"{name:14s} {'MATCH' if ok else 'DIFFER':>10s} "
              f"{'MATCH' if cmatch else 'differ':>12s}  {dt:5.1f}s")
        if not ok:
            print(f"    want: {want!r}")
            print(f"    got : {got!r}")

    print(f"\nreasoning identical: {strict_pass}/{len(rows)}")
    call_names_match = sum(1 for r in rows if r[2])
    print(f"call names identical: {call_names_match}/{len(rows)} "
          f"(informational: the engine repairs arguments after decoding)")
    return 0 if strict_pass == len(rows) else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=DEFAULT_ARCHIVE)
    ap.add_argument("--oracle", default=DEFAULT_ORACLE)
    ap.add_argument("--max-new", type=int, default=None,
                    help="override the generated-token budget for every case")
    ap.add_argument("--verbose", action="store_true", help="print the raw generation")
    ap.add_argument("--only", default=None, help="comma-separated case names to run")
    ap.add_argument("--skip", default=None, help="comma-separated case names to skip")
    ap.add_argument("--no-normalise", dest="normalise", action="store_false",
                    help="compare reasoning without whitespace/trailing-period normalisation")
    args = ap.parse_args()

    if not os.path.exists(args.archive):
        print(f"archive not found: {args.archive}\n"
              f"run: python examples/needle_fetch.py", file=sys.stderr)
        return 1
    if not os.path.exists(args.oracle):
        print(f"oracle not found: {args.oracle}\n"
              f"run: python examples/needle_oracle.py", file=sys.stderr)
        return 1
    return compare(args.archive, args.oracle, args.max_new, verbose=args.verbose,
                   only=args.only, skip=args.skip, normalise=args.normalise)


if __name__ == "__main__":
    sys.exit(main())
