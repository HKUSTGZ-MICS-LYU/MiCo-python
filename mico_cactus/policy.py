"""CQ2/CQ4 controls and full-file budgets for a fixed archive geometry."""

from __future__ import annotations

import math
import random
import re
from numbers import Integral
from typing import Callable

from MiCoCact import ALIGN, CQ, RAW, CactArchive, MirageArchive, WhistleArchive
from MiCoCQ import CQ_GROUP_SIZE, row_layout


def _knob(name: str) -> str | None:
    if name == "embedding":
        return name
    if name in ("mhc_phi_pre", "mhc_phi_post", "mhc_phi_res"):
        return "mhc"
    if re.fullmatch(r"confidence_head\.(probes|query|proj)", name):
        return "head"
    if match := re.fullmatch(r"layer(\d+)\.(q|k|v|gate|out)_proj", name):
        return "block" + match[1]
    if match := re.fullmatch(r"(engram\d+)\.(tables|key_proj|value_proj)", name):
        return match[1]
    return None


def _aligned(n: int) -> int:
    return n + (-n % ALIGN)


def _cq_span(record: dict, bits: int) -> int:
    rows, columns = record["shape"]
    _, packed, norms = row_layout(columns, bits, record["group"])
    return _aligned(rows * (packed + 2 * norms))


class _ArchivePolicy:
    """Only group recognized CQ records. Split already mixed groups to preserve the input."""

    def __init__(self, archive, group):
        problems = archive.check()
        if problems:
            raise ValueError(problems[0])
        records = archive.records
        if not records or records[-1]["dtype"] != RAW:
            raise ValueError("expected a final RAW tokenizer")
        # The checked first offset includes header, codebooks, directory and
        # initial padding. Every blob except the last takes an aligned span.
        self._base = records[0]["offset"] + records[-1]["nbytes"]
        self.frozen = {}
        groups = {}
        for name, record in zip(archive.names[:-1], records[:-1]):
            if record["dtype"] != CQ:
                self._base += _aligned(record["nbytes"])
                continue
            if record["group"] != CQ_GROUP_SIZE or record["bits"] not in (2, 4):
                raise ValueError(f"{name}: expected CQ2/CQ4 with group {CQ_GROUP_SIZE}")
            knob = group(name)
            if knob is None:
                self.frozen[name] = record["bits"]
                self._base += _aligned(record["nbytes"])
                continue
            groups.setdefault(knob, {})[name] = record

        self._groups = {}
        for knob, members in groups.items():
            if len({r["bits"] for r in members.values()}) == 1:
                self._groups[knob] = members
            else:
                for name, record in members.items():
                    self._groups[name] = {name: record}
        self.knobs = tuple(self._groups)
        self.source = tuple(next(iter(g.values()))["bits"] for g in self._groups.values())
        self._extra = []
        for members in self._groups.values():
            low = sum(_cq_span(r, 2) for r in members.values())
            high = sum(_cq_span(r, 4) for r in members.values())
            self._base += low
            self._extra.append(high - low)
        if self.size(self.source) != archive.size:
            raise ValueError("archive length does not match its tensor layout")

    def _validate(self, scheme) -> tuple[int, ...]:
        if isinstance(scheme, (dict, set, frozenset)):
            raise ValueError("expected an ordered sequence of CQ widths")
        try:
            values = tuple(scheme)
        except TypeError as exc:
            raise ValueError("expected a sequence of CQ widths") from exc
        if len(values) != len(self.knobs):
            raise ValueError(f"expected {len(self.knobs)} widths, got {len(values)}")
        if any(not isinstance(b, Integral) or b not in (2, 4) for b in values):
            raise ValueError("expected integer CQ widths 2 or 4")
        return tuple(map(int, values))

    def bits(self, scheme) -> dict[str, int]:
        """Expand a control vector to all physical CQ records, including embedding."""
        widths = dict(self.frozen)
        for group, width in zip(self._groups.values(), self._validate(scheme)):
            widths.update(dict.fromkeys(group, width))
        return widths

    def size(self, scheme) -> int:
        """Exact bytes of a re-export, including tokenizer but no end padding."""
        return self._base + sum(cost for b, cost in zip(self._validate(scheme), self._extra)
                                if b == 4)

    def _candidates(self, budget: int, seed: int):
        """Try random CQ4 promotions from CQ2, stopping at a bounded pool size."""
        if not isinstance(budget, Integral) or budget < self._base:
            raise ValueError(f"expected an integer budget of at least the minimum {self._base} bytes")
        minimum = (2,) * len(self.knobs)
        rng = random.Random(seed)
        pool = dict.fromkeys([minimum, self.source])
        # A near-release policy can be very unlikely under random promotions
        # (e.g. a 16 MiB Whistle with a CQ4 embedding and both mHC groups CQ2).
        if self.size(self.source) > budget:
            for reverse in (False, True):
                anchor = list(self.source)
                for i in sorted(range(len(anchor)), key=self._extra.__getitem__, reverse=reverse):
                    anchor[i] = 2
                    if self.size(anchor) <= budget:
                        pool[tuple(anchor)] = None
                        break
        for _ in range(256):
            candidate = list(minimum)
            remaining = int(budget) - self._base
            for i in rng.sample(range(len(minimum)), rng.randint(0, len(minimum))):
                if self._extra[i] <= remaining:
                    candidate[i] = 4
                    remaining -= self._extra[i]
            pool[tuple(candidate)] = None
        return [list(s) for s in pool if self.size(s) <= budget]


class NeedlePolicy(_ArchivePolicy):
    """The confidence probe is not on the logits path: freeze it for KL search."""

    def __init__(self, archive: CactArchive, *, freeze_head=False):
        def group(name):
            key = _knob(name)
            return None if freeze_head and key == 'head' else key

        super().__init__(archive, group)


def _decoder_knob(name):
    if match := re.fullmatch(r'layer(\d+)\.cross\.(?:[qkv]|gate|out)_proj', name):
        return 'cross' + match[1]
    return _knob(name)


class WhistlePolicy(_ArchivePolicy):
    """Feature-only scoring cannot observe decoder or cross-attention changes."""

    def __init__(self, archive: WhistleArchive, *, encoder_only=False):
        def group(name):
            if name.startswith('stem.'):
                return 'stem'
            if name.startswith('encoder.mhc_phi_'):
                return 'encoder_mhc'
            if match := re.fullmatch(r'(encoder\d+)\.(?:[qkv]_proj|gate_proj|out_proj|pw[12])', name):
                return match[1]
            return None if encoder_only else _decoder_knob(name)

        super().__init__(archive, group)


class MiragePolicy(_ArchivePolicy):
    """Encoder cosine observes only the grid. OCR does not feed the decoder."""

    def __init__(self, archive: MirageArchive, *, encoder_only=False):
        def group(name):
            if name.startswith('top_'):
                return name.split('/')[0]
            if encoder_only or name.startswith('reader/'):
                return None
            if name == 'slot_pool/kernel':
                return 'slot_pool'
            return _decoder_knob(name)

        super().__init__(archive, group)


class CactusEvaluator:
    """Scalar MiCoSearcher adapter. Make a new instance per scoring context."""

    def __init__(self, policy: _ArchivePolicy, scorer: Callable[[dict[str, int]], float]):
        self.policy = policy
        self.scorer = scorer
        self.n_layers = self.dim = len(policy.knobs)
        self.scores = {}

    def set_eval(self, target):
        if target != "score":
            raise ValueError("expected objective 'score'")

    def set_constraint(self, constraint):
        if constraint != "size":
            raise ValueError("expected constraint 'size' (archive bytes)")

    def constr(self, scheme) -> int:
        return self.policy.size(scheme)

    def eval(self, scheme) -> float:
        key = self.policy._validate(scheme)
        if key not in self.scores:
            score = float(self.scorer(self.policy.bits(key)))
            if not math.isfinite(score):
                raise ValueError("expected a finite score")
            self.scores[key] = score
        return self.scores[key]

    def best_feasible(self, budget: int) -> tuple[tuple[int, ...], float]:
        """Recheck every evaluated scheme, including initialization; prefer smaller ties."""
        valid = [s for s in self.scores if self.constr(s) <= budget]
        if not valid:
            raise ValueError(f"no scored scheme fits {budget} bytes")
        best = max(valid, key=lambda s: (self.scores[s], -self.constr(s)))
        return best, self.scores[best]

    def search(self, budget: int, n_iter: int = 5, n_inits: int = 5, seed: int = 0):
        """Run a small seeded RF search without W/A pairing or infeasible initial samples."""
        if not isinstance(n_inits, Integral) or not isinstance(n_iter, Integral) or n_inits < 1 or n_iter < 0:
            raise ValueError("n_inits must be positive and n_iter nonnegative")
        # A bounded pool avoids rejection loops when only a handful of points fit.
        feasible = self.policy._candidates(budget, seed)
        initial, candidates = feasible[:n_inits], feasible[n_inits:]
        if not candidates or not n_iter:
            for scheme in initial:
                self.eval(scheme)
        else:
            from searchers.MiCoSearcher import MiCoSearcher

            class BudgetSearcher(MiCoSearcher):
                def initial(self, n_samples):
                    return initial

                def sample(self, n_samples):
                    return candidates

            searcher = BudgetSearcher(self, n_inits=len(initial), qtypes=[2, 4],
                                      feature_en=False, dim_trans=None, rf_random_state=seed)
            searcher.search(min(n_iter, len(candidates)), "score", "size", budget)
        return self.best_feasible(budget)
