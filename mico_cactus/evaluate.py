"""Task-level scoring and a budgeted Needle CQ re-encoding experiment."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .artifacts import ENGINE_VERSION, PINS, file_sha256
from .official import run_official


def smart_home(weights, library, split='all'):
    """Score ordered tool calls and arguments. No real tools are ever passed in.

    The split is fixed before the search. Unlike the upstream demo harness this
    checks raw calls strictly, without case-folding or reordering parallel calls.
    """
    if split not in ('calibration', 'holdout', 'all'):
        raise ValueError(f'unknown evaluation split: {split}')
    from cactus.environments import smart_home as suite

    tools = [tool._cactus_tool for tool in suite.TOOLS]
    failed, critical, truncated, elapsed = [], [], [], []
    for i, case in enumerate(suite.TEST_CASES):
        if split != 'all' and (i % 4 == 3) != (split == 'holdout'):
            continue
        payload = {'tools': tools, 'text': case['query'], 'system': suite.SYSTEM}
        run = run_official('needle3', 'complete', weights=weights, library=library, payload=payload)
        result = run['result']
        # A decoder running out of tokens is a task failure, including on a
        # refusal example. Do not confuse its empty output with a correct [].
        if result.get('error_code') == 'truncated':
            truncated.append(i)
        elif not result.get('success') or not isinstance(result.get('function_calls'), list):
            raise RuntimeError(f"smart_home[{i}] failed: {result.get('error')}")
        elapsed.append(run['elapsed_ms'])
        if i in truncated or json.dumps(result['function_calls'], sort_keys=True) != json.dumps(case['calls'], sort_keys=True):
            failed.append(i)
            if case.get('critical'):
                critical.append(i)
    count = len(elapsed)
    if not count:
        raise ValueError('empty smart_home evaluation split')
    return {'task': 'smart_home', 'split': split, 'samples': count,
            'matched': count - len(failed), 'accuracy': 1 - len(failed) / count,
            'failed_ids': failed, 'critical_failed_ids': critical, 'truncated_ids': truncated,
            'elapsed_ms': sum(elapsed)}


def _score_in_worker(python, cache, path, split):
    # Each candidate needs a fresh engine. The SDK and MiCo can use completely
    # different Python installations (notably huggingface_hub 1+ vs 0.x).
    command = [str(python), '-m', 'mico_cactus', '--cache', str(cache), 'smart-home',
               '--archive', str(path), '--sha256', file_sha256(path), '--split', split]
    worker = subprocess.run(command, stdout=subprocess.PIPE, text=True,
                            env={**os.environ, 'HF_HUB_OFFLINE': '1', 'CACTUS_TELEMETRY': '0'})
    if worker.returncode:
        raise RuntimeError(f'Cactus scoring worker exited {worker.returncode} for {path.name}')
    return json.loads(worker.stdout)


def search_needle(source, out, *, depth, budget, sdk_python, cache,
                  n_inits=3, n_iter=5, seed=0):
    """Compare measured task scores, not synthetic bitwidth or logit proxies."""
    from MiCoCact import CactArchive, slice_archive
    from MiCoNeedleGen import archive_bit_map, export_cact
    from models.Needle import SimpleAttentionNetwork
    from .policy import CactusEvaluator, NeedlePolicy

    out = Path(out)
    if out.exists():
        raise FileExistsError(f'output already exists: {out}')
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as workdir:
        rung = Path(workdir) / 'rung.cact'
        info = slice_archive(source, depth, rung)
        archive = CactArchive(rung)
        policy = NeedlePolicy(archive)
        model = SimpleAttentionNetwork.from_archive(archive, device='cpu').eval()
        candidate = Path(workdir) / 'candidate.cact'
        trials = []

        def export(bits):
            export_cact(model, candidate, per_tensor_bits=bits, source_archive=archive)
            if archive_bit_map(candidate) != bits:
                raise RuntimeError('export did not apply every physical CQ width')

        def score(bits):
            export(bits)
            size = candidate.stat().st_size
            if size > budget:
                raise RuntimeError(f'candidate exceeds budget: {size} > {budget}')
            result = _score_in_worker(sdk_python, cache, candidate, 'calibration')
            trials.append({'bytes': size, 'sha256': result['sha256'],
                           'accuracy': result['accuracy'], 'failed_ids': result['failed_ids'],
                           'critical_failed_ids': result['critical_failed_ids'],
                           'truncated_ids': result['truncated_ids']})
            return result['accuracy']

        evaluator = CactusEvaluator(policy, score)
        with contextlib.redirect_stdout(sys.stderr):  # keep the report valid JSON
            best, accuracy = evaluator.search(budget, n_iter=n_iter, n_inits=n_inits, seed=seed)
        for trial, scheme in zip(trials, evaluator.scores, strict=True):
            if trial['bytes'] != policy.size(scheme):
                raise RuntimeError('predicted and exported archive sizes differ')
            trial['widths'] = scheme
        export(policy.bits(best))
        if file_sha256(candidate) != trials[list(evaluator.scores).index(best)]['sha256']:
            raise RuntimeError('winning archive was not reproducible')
        holdout = _score_in_worker(sdk_python, cache, candidate, 'holdout')
        os.link(candidate, out)  # publish only a reloaded, scored file, no clobber
    return {'backend': 'mico-export/cactus-official', 'engine': ENGINE_VERSION,
            'source_sha256': file_sha256(source), 'engine_revision': PINS['engine'].revision,
            'mode': 'CQ re-encoding (not master weights)', 'depth': depth,
            'kept_layers': info['kept_layers'], 'budget_bytes': budget, 'seed': seed,
            'knobs': policy.knobs, 'source_widths': policy.source, 'source_bytes': archive.size,
            'trials': trials, 'winner': dict(zip(policy.knobs, best)),
            'calibration_accuracy': accuracy, 'holdout': holdout, 'output': str(out),
            'bytes': out.stat().st_size, 'sha256': holdout['sha256']}
