"""Label-free, teacher-forced MPQ objectives. No training or SDK calls.

One reference distribution per scored prefix, or one feature vector per valid
frame. Cache on CPU within a single search only; split identity includes the
actual token stream or decoded PCM rather than just the manifest filename.
"""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from .audio import load_pcm
from .tokenizer import RawTokenizer


def _inputs(path, archive, tokenizer):
    path = Path(path)
    items = {}
    with path.open(encoding='utf-8') as stream:
        for line, raw in enumerate(stream, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            if not isinstance(row, dict) or len(row) != 1:
                raise ValueError(f'{path}:{line}: supply one unlabeled input per line')
            key, value = next(iter(row.items()))
            if archive.family == 'whistle':
                if key != 'audio' or not isinstance(value, str) or not value.strip():
                    raise ValueError(f'{path}:{line}: expected an audio WAV path')
                data = load_pcm(path.parent / value)
            else:
                if key == 'text' and isinstance(value, str) and value.strip():
                    ids = tokenizer.encode(value)
                elif key == 'tokens' and isinstance(value, list):
                    ids = value
                else:
                    raise ValueError(f'{path}:{line}: expected text or a list of tokens')
                cfg = archive.config
                invalid = any(type(i) is not int or not 0 <= i < cfg.vocab_size or i == tokenizer.pad
                              for i in ids)
                if not 0 < len(ids) <= cfg.max_seq_len or invalid:
                    raise ValueError(f'{path}:{line}: expected valid, unpadded tokens within context')
                data = torch.tensor([ids], dtype=torch.long)
            digest = hashlib.sha256(data.numpy().tobytes()).hexdigest()
            if digest in items:
                raise ValueError(f'{path}:{line}: duplicate calibration or holdout input')
            items[digest] = data
    if not items:
        raise ValueError(f'empty input set: {path}')
    return items


def _model(archive, objective):
    if archive.family == 'needle3':
        from models.Needle import SimpleAttentionNetwork
        return None, SimpleAttentionNetwork.from_archive(archive, device='cpu').eval()
    from models.Whistle import WhistleEncoder
    encoder = WhistleEncoder.from_archive(archive).eval()
    if objective == 'cosine':
        return encoder, None
    from models.WhistleDecoder import WhistleDecoder
    return encoder, WhistleDecoder.from_archive(archive).eval()


def _log_probs(logits, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    result = F.log_softmax(logits.double() / temperature, dim=-1)
    if not torch.isfinite(result).all():
        raise ValueError('non-finite token distribution')
    return result


def _distances(target, prediction, objective, temperature):
    """Unreduced distances. For KL, target is already log_softmax(teacher/T)."""
    if target.ndim != 2 or target.shape != prediction.shape or not target.numel():
        raise ValueError('expected aligned nonempty [positions, channels] tensors')
    if not torch.isfinite(target).all() or not torch.isfinite(prediction).all():
        raise ValueError('non-finite model outputs')
    if objective == 'kl':
        student = _log_probs(prediction, temperature)
        return F.kl_div(student, target, log_target=True, reduction='none').sum(-1).clamp_min(0)
    if objective != 'cosine':
        raise ValueError('expected kl or cosine')
    a, b = target.double(), prediction.double()
    similarity = F.cosine_similarity(a, b, dim=-1).clamp(-1, 1)
    # Two zero rows agree; a zero vs nonzero row has similarity zero.
    identical = (a == b).all(dim=-1)
    return torch.where(identical, 0.0, 1.0 - similarity)


@dataclass
class _Reference:
    pcm: torch.Tensor | None
    tokens: torch.Tensor | None
    target: torch.Tensor
    truncated: bool = False


class Distillation:
    """One frozen full-depth teacher. Students never generate their own prefixes."""

    def __init__(self, source, objective, calibration, *, holdout=None, master_teacher=None,
                 temperature=1.0, max_new=None):
        self.objective, self.temperature = objective, temperature
        if objective not in ('kl', 'cosine') or (objective == 'cosine' and source.family != 'whistle'):
            raise ValueError('cosine is for Whistle features; use kl for token distributions')
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be finite and positive')
        if objective == 'cosine' and (temperature != 1.0 or max_new is not None):
            raise ValueError('temperature and generation apply only to KL')
        self.family = source.family
        speech_kl = self.family == 'whistle' and objective == 'kl'
        default_limit = min(64, source.config.max_seq_len - 2) if speech_kl else 0
        self.max_new = default_limit if max_new is None else max_new
        if type(self.max_new) is not int or self.max_new < 0 or (
                speech_kl and not 1 <= self.max_new <= source.config.max_seq_len - 2):
            raise ValueError('invalid teacher generation budget')
        self.raw_tokenizer = source.blob('tokenizer')
        self.tokenizer = RawTokenizer(self.raw_tokenizer)
        self.stop_ids = {self.tokenizer.eos}
        if '<|im_end|>' in self.tokenizer.pieces:
            self.stop_ids.add(self.tokenizer.pieces.index('<|im_end|>'))
        self.inputs = {'calibration': _inputs(calibration, source, self.tokenizer)}
        if holdout is not None:
            self.inputs['holdout'] = _inputs(holdout, source, self.tokenizer)
            if self.inputs['calibration'].keys() & self.inputs['holdout'].keys():
                raise ValueError('calibration and holdout overlap after tokenization or WAV decoding')
        if master_teacher is not None and self.family == 'needle3':
            self.teacher = None, master_teacher.eval()
        else:
            self.teacher = _model(source if master_teacher is None else master_teacher, objective)
        self.cache = {}

    def _reference(self, item):
        encoder, decoder = self.teacher
        if encoder is not None:
            memory = encoder(item)
            if self.objective == 'cosine':
                return _Reference(item, None, memory)
            if not torch.count_nonzero(item):
                raise ValueError('digital silence bypasses the ASR decoder; use non-silent audio for KL')
            ids = decoder.generate(memory, max_new_tokens=self.max_new)
            # The last output (EOS or a capped token) is a target, not an input.
            tokens = torch.tensor([[decoder.bos] + ids[:-1]], dtype=torch.long)
            logits = decoder(tokens, memory)[0]
            return _Reference(item, tokens, _log_probs(logits, self.temperature), ids[-1] != decoder.eos)

        tokens = item
        offset = 0
        truncated = False
        if self.max_new:
            offset = item.shape[1] - 1
            if offset + self.max_new > decoder.config.max_seq_len:
                raise ValueError('prompt and teacher rollout exceed the model context')
            for step in range(self.max_new):
                logits = decoder(tokens, quant=True, kv_quant=True)[0]
                token = logits[-1].argmax()
                if token.item() in self.stop_ids:
                    break
                if step + 1 == self.max_new:
                    truncated = True
                    break
                tokens = torch.cat([tokens, token.view(1, 1)], dim=1)
        else:
            logits = decoder(tokens, quant=True, kv_quant=True)[0]
        return _Reference(None, tokens, _log_probs(logits[offset:], self.temperature), truncated)

    @torch.inference_mode()
    def score(self, archive, split='calibration'):
        if archive.family != self.family or split not in self.inputs:
            raise ValueError('incompatible student or split')
        if self.objective == 'kl' and archive.blob('tokenizer') != self.raw_tokenizer:
            raise ValueError('teacher and student require the same tokenizer for KL')
        if split not in self.cache:
            self.cache[split] = [self._reference(x) for x in self.inputs[split].values()]
        refs = self.cache[split]
        encoder, decoder = _model(archive, self.objective)
        total, positions, agreed, worst = 0., 0, 0, 0.
        for ref in refs:
            if encoder is None:
                logits = decoder(ref.tokens, quant=True, kv_quant=True)[0]
                prediction = logits[-len(ref.target):]
            else:
                memory = encoder(ref.pcm)
                prediction = memory if decoder is None else decoder(ref.tokens, memory)[0]
            distances = _distances(ref.target, prediction, self.objective, self.temperature)
            positions += len(distances)
            total += distances.sum().item()
            worst = max(worst, distances.max().item())
            if self.objective == 'kl':
                agreed += (ref.target.argmax(-1) == prediction.argmax(-1)).sum().item()
        loss = total / positions
        if not math.isfinite(loss):
            raise ValueError('non-finite distillation loss')
        result = {'loss': loss, 'positions': positions, 'samples': len(refs)}
        if self.objective == 'kl':
            result.update(kl=loss, top1_agreement=agreed / positions,
                          teacher_truncated=sum(ref.truncated for ref in refs))
        else:
            result.update(cosine=1 - loss, worst_frame_cosine=1 - worst)
        return result

    def metadata(self):
        fingerprints = {k: hashlib.sha256(''.join(rows).encode('ascii')).hexdigest()
                        for k, rows in self.inputs.items()}
        encoder, decoder = self.teacher
        model = encoder if decoder is None else decoder
        return {'objective': self.objective, 'direction': 'minimize loss',
                'temperature': self.temperature if self.objective == 'kl' else None,
                'max_new': self.max_new, 'input_sha256': fingerprints,
                'teacher_depth': model.config.num_layers}
