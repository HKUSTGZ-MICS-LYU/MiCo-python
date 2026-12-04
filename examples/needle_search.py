#!/usr/bin/env python3
"""Coarse Cactus-Quants bitwidth allocation for Needle 3.

A Cactus-Quants model keeps int8 activations everywhere, so the only searchable
axis is *weight* width per matrix, and the widths are constrained to the widths
the container has codebooks for: 2, 3 and 4.  That makes this a small discrete
allocation problem over a coarse knob set rather than the 171-dimensional
per-matrix one, which is what ``DimTransform.NeedleInBlockTransformer`` exists
for.

The knob set is deliberately aligned with what a ``.cact`` archive can actually
express: the mHC lane maps are a *single* archive tensor holding every layer's
rows, so they necessarily share one width, whereas each block's five attention
projections and the engram projections are separate tensors.

Two cost signals are used:

* **size** — ``MiCoNeedleGen.cq_size_report``, exact and cheap enough for an
  inner loop because it uses the container's byte formula without building blobs.
* **accuracy** — the logit cosine against the source archive on a calibration
  token batch, evaluated by re-applying ``set_qscheme(..., cq=True,
  codebook_bits=...)`` to a fresh model.  Optional (``--accuracy``) because it
  costs one forward per candidate.

Usage::

    python examples/needle_search.py --report
    python examples/needle_search.py --accuracy --budget-frac 0.9
    python examples/needle_search.py --out /tmp/needle_mixed.cact
"""

import argparse
import json
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

DEFAULT_ARCHIVE = os.path.join(REPO, "data", "needle", "needle3.cact")
DEFAULT_TOKENS = "1,5,9,17,23"
WIDTHS = (2, 3, 4)


def knob_of_archive_tensor(name: str) -> str:
    """Map an archive tensor name onto the coarse knob that controls its width.

    The granularity is exactly what a ``.cact`` archive can express: the mHC lane
    maps are a single tensor holding every layer's rows, so they must share one
    width, while each block's five projections, the per-site engram tables and
    projections, the embedding and the probe head are independent.
    """
    if name == "embedding":
        return "embedding"
    if name.startswith("mhc_phi_"):
        return "mhc"
    if name.startswith("engram") and name.endswith(
            ("tables", "key_proj", "value_proj")):
        return name.split(".")[0]
    if name.startswith("confidence_head."):
        return "head"
    if name.startswith("layer") and name.endswith(
            ("q_proj", "k_proj", "v_proj", "gate_proj", "out_proj")):
        return "block" + name[5:7]
    return "other:" + name


def knob_of_qlayer(name: str) -> str:
    """Map a quantisable-layer module path onto the same coarse knob space."""
    parts = name.split(".")
    if parts[0] == "layers" and len(parts) > 3:
        if parts[2] == "self_attn" and parts[3].endswith("_proj"):
            return "block" + f"{int(parts[1]):02d}"
        if parts[2] == "mhc" and parts[3].startswith("phi_"):
            return "mhc"
    if parts[0] == "engrams" and len(parts) > 1:
        return f"engram{parts[1]}"
    if "head" in name:
        return "head"
    return "other:" + name


def qlayer_order(model):
    """Module paths of the quantisable layers, in ``get_qlayers()`` order.

    ``list_quantize_layers`` recurses ``named_children()`` and returns modules
    without names, so recover the names by identity.  Sharing would make that
    ambiguous, hence the explicit check.
    """
    by_id = {}
    for name, mod in model.named_modules():
        if id(mod) in by_id:
            raise RuntimeError(
                f"module {name} is shared with {by_id[id(mod)]}; the qlayer order "
                f"cannot be recovered by identity")
        by_id[id(mod)] = name
    order = [by_id[id(m)] for m in model.get_qlayers()]
    if len(set(order)) != len(order):
        raise RuntimeError("duplicate qlayer paths; the coarse map would be wrong")
    return order


def build_knobs(archive, model):
    """Return (knob_names, archive_map, qlayer_map, source_bits, stray)."""
    a_map, source_bits = {}, {}
    for name in archive.names:
        rec = archive.record(name)
        if rec["dtype"] != 3:  # only Cactus-Quants tensors are searchable
            continue
        a_map.setdefault(knob_of_archive_tensor(name), []).append(name)
        source_bits[name] = int(rec["bits"])

    q_map = {"__order__": qlayer_order(model)}
    for name in q_map["__order__"]:
        q_map.setdefault(knob_of_qlayer(name), []).append(name)

    knobs = sorted(set(a_map) | set(k for k in q_map if k != "__order__"))
    stray = [k for k in knobs if k.startswith("other:")]
    return knobs, a_map, q_map, source_bits, stray


def per_tensor_bits(scheme, knobs, a_map):
    out = {}
    for knob in knobs:
        for name in a_map.get(knob, ()):
            out[name] = scheme[knob]
    return out


def activation_group_size(d_model: int) -> int:
    """Group size MiCo's BitLinear will accept for this width.

    ``BitLinear`` reuses ``group_size`` for activation grouping and asserts
    divisibility, so a small test model needs a smaller group than the 128 the
    shipped model uses.
    """
    return 128 if d_model % 128 == 0 else max(1, d_model)


def logit_cosine(model, scheme, q_map, tokens, reference_logits):
    """Logit cosine of a re-quantised copy against the source archive."""
    import torch

    fresh = type(model).from_archive(model._archive_path)
    order = q_map["__order__"]
    bits = [scheme[knob_of_qlayer(n)] for n in order]
    fresh.set_qscheme(fresh.cq_qscheme(),
                      group_size=activation_group_size(fresh.config.d_model),
                      cq=True, codebook_bits=bits)
    fresh.eval()
    with torch.no_grad():
        logits = fresh(torch.tensor([tokens]), quant=True)[0].float()
    ref = reference_logits.float()
    cos = torch.nn.functional.cosine_similarity(
        logits.reshape(-1), ref.reshape(-1), dim=0)
    return float(cos)


def report(archive, model):
    from MiCoNeedleGen import archive_bit_map, cq_size_report

    knobs, a_map, q_map, source_bits, stray = build_knobs(archive, model)
    print(f"archive: {os.path.basename(archive.path)} "
          f"({archive.size / 1e6:.2f} MB), {len(source_bits)} CQ tensors")
    print(f"knobs: {len(knobs)}  -> " + ", ".join(
        f"{k}({len(a_map.get(k, ()))})" for k in knobs))
    if stray:
        print(f"  WARNING unmapped knobs: {stray}")

    src_scheme = {k: max(source_bits[n] for n in a_map.get(k, [""]) if n in source_bits)
                  for k in knobs if a_map.get(k)}
    rows = [("source policy", src_scheme)]
    for w in WIDTHS:
        rows.append((f"uniform {w}-bit", {k: w for k in knobs}))

    print(f"\n{'policy':18s} {'total MB':>10s} {'vs source':>10s}  by width (MB)")
    base = None
    for label, scheme in rows:
        rep = cq_size_report(model, per_tensor_bits=per_tensor_bits(scheme, knobs, a_map))
        mb = rep["total_bytes"] / 1e6
        if base is None:
            base = mb
        by_w = " ".join(f"{w}:{b / 1e6:.2f}" for w, b in sorted(rep["by_width"].items()))
        print(f"{label:18s} {mb:10.2f} {mb / base:9.1%}  {by_w}")
    return knobs, a_map, q_map, source_bits, src_scheme


def greedy_allocate(archive, model, knobs, a_map, q_map, source_bits, src_scheme,
                    tokens, budget_frac, max_steps=8, verbose=True):
    """Spend a size budget on widening the knob that most helps logit cosine.

    Starts from every knob at the narrowest legal width and repeatedly upgrades
    the single knob with the best cosine gain per byte, which is the same
    greedy shape MiCo's searchers fall back to when the evaluator is expensive.
    """
    import torch
    from MiCoNeedleGen import cq_size_report

    ref_logits = None
    if tokens:
        with torch.no_grad():
            ref_logits = model(torch.tensor([tokens]), quant=True)[0].float()

    scheme = {k: WIDTHS[0] for k in knobs}
    cur = cq_size_report(model, per_tensor_bits=per_tensor_bits(scheme, knobs, a_map))
    budget = cur["total_bytes"] / budget_frac
    if verbose:
        print(f"\ngreedy: start {cur['total_bytes'] / 1e6:.2f} MB, "
              f"budget {budget / 1e6:.2f} MB")
    cur_cos = logit_cosine(model, scheme, q_map, tokens, ref_logits) if tokens else None
    history = [(dict(scheme), cur["total_bytes"], cur_cos)]

    for _step in range(max_steps):
        best = None
        for k in knobs:
            if scheme[k] >= WIDTHS[-1]:
                continue
            cand = dict(scheme)
            cand[k] = WIDTHS[WIDTHS.index(scheme[k]) + 1]
            rep = cq_size_report(model, per_tensor_bits=per_tensor_bits(cand, knobs, a_map))
            if rep["total_bytes"] > budget:
                continue
            cos = logit_cosine(model, cand, q_map, tokens, ref_logits) if tokens else \
                rep["total_bytes"]
            gain = (cos - cur_cos) if tokens else 1.0
            cost = rep["total_bytes"] - cur["total_bytes"]
            score = gain / cost if cost > 0 else float("inf")
            if best is None or score > best[0]:
                best = (score, k, cand, rep, cos)
        if best is None:
            break
        _, k, cand, rep, cos = best
        if tokens and cos <= cur_cos:
            break  # no further cosine gain available within the budget
        scheme, cur, cur_cos = cand, rep, cos
        history.append((dict(scheme), rep["total_bytes"], cos))
        if verbose:
            print(f"  widen {k:10s} -> {scheme[k]}   {rep['total_bytes'] / 1e6:7.2f} MB"
                  + (f"   cosine {cos:.6f}" if cos is not None else ""))
    return scheme, history


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", default=DEFAULT_ARCHIVE)
    ap.add_argument("--tokens", default=DEFAULT_TOKENS,
                    help="calibration token ids (default: the tiny fixture's)")
    ap.add_argument("--accuracy", action="store_true",
                    help="evaluate logit cosine per candidate (one forward each)")
    ap.add_argument("--budget-frac", type=float, default=0.0,
                    help="size budget as a fraction of the all-2-bit archive")
    ap.add_argument("--report", action="store_true",
                    help="print the knob set and baseline sizes, then stop")
    ap.add_argument("--max-steps", type=int, default=8,
                    help="greedy upgrade steps; each costs one forward per knob")
    ap.add_argument("--out", default=None, help="export the chosen scheme as .cact")
    args = ap.parse_args()

    if not os.path.exists(args.archive):
        print(f"archive not found: {args.archive}\n"
              f"run: python examples/needle_fetch.py", file=sys.stderr)
        return 1

    from MiCoCact import CactArchive
    from models.Needle import SimpleAttentionNetwork

    archive = CactArchive(args.archive)
    model = SimpleAttentionNetwork.from_archive(args.archive).eval()
    model._archive_path = args.archive

    knobs, a_map, q_map, source_bits, src_scheme = report(archive, model)
    if args.report:
        return 0

    order = q_map["__order__"]
    tokens = [int(t) for t in args.tokens.split(",") if t.strip()]

    t0 = time.time()
    run = greedy_allocate if (args.accuracy and args.budget_frac > 0) else None
    if run is None:
        print("\n(no --accuracy --budget-frac given: reporting baselines only)")
        return 0
    scheme, history = greedy_allocate(
        archive, model, knobs, a_map, q_map, source_bits, src_scheme,
        tokens if args.accuracy else None, args.budget_frac,
        max_steps=args.max_steps)
    print(f"\nsearch took {time.time() - t0:.1f}s, {len(history)} accepted steps")

    if args.out:
        from MiCoNeedleGen import export_cact
        info = export_cact(model, args.out,
                           per_tensor_bits=per_tensor_bits(scheme, knobs, a_map),
                           tokenizer=archive.blob("tokenizer"))
        print(f"wrote {args.out} ({info['bytes'] / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
