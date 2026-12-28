"""Budgeted CQ search with a task score or label-free teacher targets."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from .artifacts import DEFAULT_CACHE, ENGINE_VERSION, PINS, file_sha256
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
    """Original SDK smart-home search entry point."""
    return search_cq(source, out, family='needle3', depth=depth, budget=budget,
                     sdk_python=sdk_python, cache=cache, n_inits=n_inits, n_iter=n_iter, seed=seed)


def search_cq(source, out, *, family, budget, depth=None, objective='accuracy',
              checkpoint=None, teacher='release', calibration=None, holdout=None,
              temperature=1., max_new=None, n_inits=3, n_iter=5, seed=0,
              sdk_python=sys.executable, cache=DEFAULT_CACHE, language=None):
    """Search an exact file budget. Holdout scores are computed only for the winner."""
    from MiCoCact import CactArchive, MirageArchive, WhistleArchive, slice_archive
    from .policy import CactusEvaluator, MiragePolicy, NeedlePolicy, WhistlePolicy
    from .variants import MirageMaster, VariantBank, WhistleMaster

    out = Path(out)
    if out.exists():
        raise FileExistsError(f'output already exists: {out}')
    if family not in ('needle3', 'whistle', 'mirage') or objective not in ('accuracy', 'kl', 'cosine'):
        raise ValueError('unsupported family or search objective')
    if n_inits < 1 or n_iter < 0:
        raise ValueError('n_inits must be positive and n_iter nonnegative')
    if language is not None and (family, objective) != ('mirage', 'kl'):
        raise ValueError('language prompts apply only to Mirage KL')
    task = objective == 'accuracy'
    if task and (family != 'needle3' or calibration or holdout or max_new is not None
                 or teacher != 'release' or temperature != 1.):
        raise ValueError('accuracy uses the built-in Needle smart-home suite, not teacher inputs')
    if not task and not calibration:
        raise ValueError('unlabeled search requires --calibration <inputs.jsonl>')
    if teacher not in ('release', 'master') or (teacher == 'master' and checkpoint is None):
        raise ValueError('use --master with --teacher master')
    if family != 'needle3' and depth is not None:
        raise ValueError(f'{family.title()} search keeps encoder and decoder depth fixed; omit --depth')
    if family == 'needle3' and objective == 'cosine':
        raise ValueError('use kl for Needle token distributions')
    out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        workdir = Path(tmp)
        if family == 'needle3':
            full = CactArchive(source)
            depth = full.config.num_layers if depth is None else depth
            info = slice_archive(source, depth, workdir / 'rung.cact')
            archive = CactArchive(workdir / 'rung.cact')
            policy = NeedlePolicy(archive, freeze_head=not task)
        else:
            archive_cls, policy_cls, master_cls = {
                'whistle': (WhistleArchive, WhistlePolicy, WhistleMaster),
                'mirage': (MirageArchive, MiragePolicy, MirageMaster),
            }[family]
            full = archive = archive_cls(source)
            policy = policy_cls(archive, encoder_only=objective == 'cosine')
            depth = archive.config.num_layers
            info = {'kept_layers': list(range(depth))}
        minimum = policy.size([2] * len(policy.knobs))
        if budget < minimum:
            raise ValueError(f'budget below minimum {minimum} bytes with fixed records')
        master = None
        if checkpoint is not None:
            if family == 'needle3':
                from .master import load_master
                master = load_master(checkpoint, full)
            else:
                master = master_cls(source, checkpoint)
        if not task:
            from .distill import Distillation
            distill = Distillation(full, objective, calibration, holdout=holdout,
                                   master_teacher=master if teacher == 'master' else None,
                                   temperature=temperature, max_new=max_new, language=language)
        variants = VariantBank(archive, policy, workdir, master=master, full=full)
        candidate = workdir / 'candidate.cact'
        trials = []

        def score(bits):
            student = variants.export(candidate, bits)
            size = student.size
            if size > budget:
                raise RuntimeError(f'candidate exceeds budget: {size} > {budget}')
            if not task:
                metrics = distill.score(student)
                trials.append({'bytes': size, 'sha256': file_sha256(candidate), **metrics})
                return -metrics['loss']  # MiCoSearcher maximizes; reports keep positive distances.
            result = _score_in_worker(sdk_python, cache, candidate, 'calibration')
            trials.append({'bytes': size, 'sha256': result['sha256'],
                           'accuracy': result['accuracy'], 'failed_ids': result['failed_ids'],
                           'critical_failed_ids': result['critical_failed_ids'],
                           'truncated_ids': result['truncated_ids']})
            return result['accuracy']

        evaluator = CactusEvaluator(policy, score)
        with contextlib.redirect_stdout(sys.stderr):  # keep the report valid JSON
            best, value = evaluator.search(budget, n_iter=n_iter, n_inits=n_inits, seed=seed)
        for trial, scheme in zip(trials, evaluator.scores, strict=True):
            if trial['bytes'] != policy.size(scheme):
                raise RuntimeError('predicted and exported archive sizes differ')
            trial['widths'] = scheme
        winner = trials[list(evaluator.scores).index(best)]
        student = variants.export(candidate, policy.bits(best))
        digest = file_sha256(candidate)
        if digest != winner['sha256']:
            raise RuntimeError('winning archive was not reproducible')
        if task:
            details = {'backend': 'mico-export/cactus-official', 'engine': ENGINE_VERSION,
                       'engine_revision': PINS['engine'].revision, 'objective': objective,
                       'calibration_accuracy': value,
                       'holdout': _score_in_worker(sdk_python, cache, candidate, 'holdout')}
        else:
            backend = 'mico-torch/A8/KV8'
            if family == 'mirage':
                backend = 'mico-torch/vision-f32' + ('/decoder-A8-KV8' if objective == 'kl' else '')
            details = {'backend': backend, 'teacher': teacher,
                       'calibration_loss': winner['loss'], **distill.metadata(),
                       'holdout': distill.score(student, 'holdout') if holdout else None}
        report = {'family': family, 'source_sha256': file_sha256(source),
                  'master_sha256': file_sha256(checkpoint) if checkpoint else None,
                  'mode': 'master CQ quantization' if checkpoint else 'CQ re-encoding (not master weights)',
                  'depth': depth, 'kept_layers': info['kept_layers'], 'budget_bytes': budget,
                  'minimum_bytes': minimum, 'seed': seed, 'inits': n_inits, 'iterations': n_iter,
                  'knobs': policy.knobs,
                  'frozen_cq_records': len(policy.frozen), 'source_widths': policy.source,
                  'source_bytes': archive.size, 'trials': trials, 'winner': dict(zip(policy.knobs, best)),
                  'output': str(out), 'bytes': student.size, 'sha256': digest, **details}
        json.dumps(report, allow_nan=False)
        os.link(candidate, out)  # publish only a reloaded, scored file, no clobber
    return report
