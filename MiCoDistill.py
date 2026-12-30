"""Label-free PTQ scoring. Only PyTorch is required for the shared metrics."""

from dataclasses import dataclass, field
import math

import torch
import torch.nn.functional as F


DISTILL_OBJECTIVES = ('kl', 'cosine')


def log_probs(logits, temperature):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('temperature must be finite and positive')
    result = F.log_softmax(logits.double() / temperature, dim=-1)
    if not torch.isfinite(result).all():
        raise ValueError('non-finite token distribution')
    return result


def distances(target, prediction, objective, temperature):
    """Return one distance per position; KL target is log_softmax(teacher/T)."""
    if target.ndim != 2 or target.shape != prediction.shape or not target.numel():
        raise ValueError('expected aligned nonempty [positions, channels] tensors')
    if not torch.isfinite(target).all() or not torch.isfinite(prediction).all():
        raise ValueError('non-finite model outputs')
    if objective == 'kl':
        student = log_probs(prediction, temperature)
        return F.kl_div(student, target, log_target=True, reduction='none').sum(-1).clamp_min(0)
    if objective != 'cosine':
        raise ValueError('expected kl or cosine')
    a, b = target.double(), prediction.double()
    similarity = F.cosine_similarity(a, b, dim=-1).clamp(-1, 1)
    # Two zero rows agree; a zero vs nonzero row has similarity zero.
    identical = (a == b).all(dim=-1)
    return torch.where(identical, 0.0, 1.0 - similarity)


class DistillationMetrics:
    """Accumulate over valid positions, not means of variable-length batches."""

    def __init__(self, objective, temperature=1.0):
        if objective not in DISTILL_OBJECTIVES:
            raise ValueError('expected kl or cosine')
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be finite and positive')
        if objective == 'cosine' and temperature != 1.0:
            raise ValueError('temperature applies only to KL')
        self.objective, self.temperature = objective, temperature
        self.total = self.worst = 0.0
        self.positions = self.samples = self.agreed = 0

    def update(self, target, prediction, samples=1):
        values = distances(target, prediction, self.objective, self.temperature)
        self.samples += samples
        self.positions += len(values)
        self.total += values.sum().item()
        if self.objective == 'kl':
            self.agreed += (target.argmax(-1) == prediction.argmax(-1)).sum().item()
        else:
            self.worst = max(self.worst, values.max().item())

    def result(self):
        if not self.positions:
            raise ValueError('no valid positions to score')
        loss = self.total / self.positions
        if not math.isfinite(loss):
            raise ValueError('non-finite distillation loss')
        result = {'loss': loss, 'positions': self.positions, 'samples': self.samples}
        if self.objective == 'kl':
            result.update(kl=loss, top1_agreement=self.agreed / self.positions)
        else:
            result.update(cosine=1 - loss, worst_frame_cosine=1 - self.worst)
        return result


@dataclass(frozen=True)
class DistillBatch:
    """One batched input. A scoring mask is explicit, never a positional label."""

    inputs: torch.Tensor
    mask: torch.Tensor | None = field(default=None, kw_only=True)

    def copy_to(self, device):
        # A model or adapter may mutate an input even under inference_mode().
        mask = None if self.mask is None else self.mask.detach().to(device, copy=True)
        return DistillBatch(self.inputs.detach().to(device, copy=True), mask=mask)


def _freeze(batch):
    if not isinstance(batch, DistillBatch):
        raise TypeError('wrap each unlabeled batch in DistillBatch; do not pass (inputs, labels)')
    if not isinstance(batch.inputs, torch.Tensor) or not batch.inputs.ndim or not batch.inputs.numel():
        raise ValueError('expected a nonempty batched input tensor')
    mask = batch.mask
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                             or mask.ndim != 2 or len(mask) != len(batch.inputs) or not mask.any()):
        raise ValueError('expected a boolean [B,T] mask with valid positions')
    return batch.copy_to('cpu')


class Distillation:
    """Fixed calibration inputs and a private eval-mode teacher, scoped to one evaluator."""

    def __init__(self, teacher, calibration, *, forward_fn=None, temperature=1.0, cache_teacher=True):
        if isinstance(calibration, torch.Tensor):
            calibration = DistillBatch(calibration)
        if isinstance(calibration, DistillBatch):
            calibration = (calibration,)
        self._batches = tuple(_freeze(batch) for batch in calibration)
        if not self._batches:
            raise ValueError('empty calibration set')
        self._teacher = teacher
        self._forward_fn = forward_fn
        self._temperature = temperature
        self._cache = {} if cache_teacher else None

    def _forward(self, model, batch):
        param = next(model.parameters(), None)
        if param is None:
            param = next(model.buffers(), None)
        local = batch.copy_to(param.device if param is not None else 'cpu')
        output = model(local.inputs) if self._forward_fn is None else self._forward_fn(model, local)
        if (not isinstance(output, torch.Tensor) or not output.is_floating_point() or output.ndim not in (2, 3)
                or not output.numel() or len(output) != len(batch.inputs)):
            raise ValueError('expected floating [B,C] or [B,T,C] outputs; use forward_fn to adapt them')
        if batch.mask is None:
            rows = output.reshape(-1, output.shape[-1])
        else:
            if output.shape[:-1] != batch.mask.shape:
                raise ValueError('mask must match [B,T] of the model output')
            rows = output[batch.mask.to(output.device)]
        return output.shape, rows

    def _reference(self, batch, objective):
        shape, target = self._forward(self._teacher, batch)
        if objective == 'kl':
            target = log_probs(target, self._temperature)
        if self._cache is not None:
            target = target.to('cpu', copy=True)
        return shape, target

    @torch.inference_mode()
    def score(self, student, objective):
        metrics = DistillationMetrics(objective, self._temperature)
        for i, batch in enumerate(self._batches):
            key = (objective, i)
            if self._cache is not None and key in self._cache:
                shape, target = self._cache[key]
            else:
                shape, target = self._reference(batch, objective)
                if self._cache is not None:
                    self._cache[key] = shape, target
            student_shape, prediction = self._forward(student, batch)
            if shape != student_shape:
                raise ValueError('teacher and student outputs must have the same shape')
            metrics.update(target.to(prediction.device), prediction, samples=len(batch.inputs))
        return metrics.result()
