"""Offline native MiCo PTQ with unlabeled calibration and an optional digits audit."""

import argparse
import contextlib
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from MiCoDistill import DistillBatch
from MiCoEval import MiCoEval
from MiCoModel import from_torch
from searchers import MiCoSearcher


def inputs(objective):
    if objective == 'kl':
        return torch.randn(8, 8)  # [B, features] -> [B, classes]
    lengths = torch.tensor([5, 3, 4])
    mask = torch.arange(5)[None, :] < lengths[:, None]
    return [DistillBatch(torch.randn(3, 5, 8), mask=mask)]  # 12 valid frames


def _digits():
    """Fit a separate teacher on 1200 images before discarding the training set."""
    from sklearn.datasets import load_digits

    x, y = load_digits(return_X_y=True)
    order = torch.randperm(len(y))
    x = torch.tensor(x, dtype=torch.float32)[order] / 16
    y = torch.tensor(y, dtype=torch.long)[order]
    net = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 10))
    opt = torch.optim.Adam(net.parameters(), lr=.01)
    for _ in range(75):
        opt.zero_grad()
        nn.functional.cross_entropy(net(x[:1200]), y[:1200]).backward()
        opt.step()
    # The next 128 images enter search WITHOUT their labels. Reserve the
    # remaining 469 (and only their labels) for a post-selection audit.
    calibration = [DistillBatch(batch) for batch in x[1200:1328].split(32)]
    return from_torch(net.eval()), calibration, x[1328:], y[1328:]


def _search(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.digits:
        model, calibration, holdout, labels = _digits()
    else:
        # No checkpoint or training: use the PyTorch initialization as teacher.
        model = from_torch(nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4)))
        calibration = inputs(args.objective)
        holdout = inputs(args.objective)
    evaluator = MiCoEval(model, objective=args.objective, calibration=calibration)
    budget = int(evaluator.eval_bops([8] * evaluator.dim) * .5)
    searcher = MiCoSearcher(evaluator, n_inits=4, qtypes=[2, 4, 8], rf_random_state=args.seed)
    scheme, score = searcher.search(6 if args.digits else 4, args.objective, 'bops', budget)

    # Only evaluate the selected scheme on a fresh input set, outside search.
    check = MiCoEval(model, objective=args.objective, calibration=holdout)
    report = {
        'objective': args.objective, 'seed': args.seed, 'scheme': scheme, 'score': score,
        'bops': int(evaluator.eval_bops(scheme)), 'budget': budget,
        'calibration': evaluator.distill_metrics(scheme),
        'holdout': check.distill_metrics(scheme),
    }
    if args.digits:
        with torch.inference_mode():
            report['digits'] = {key: int((net(holdout).argmax(-1) == labels).sum())
                                for key, net in [('teacher_correct', model), ('student_correct', check.model)]}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--objective', choices=['kl', 'cosine'], default='kl')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--digits', action='store_true', help='fit and audit a local sklearn digits teacher')
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        report = _search(args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
