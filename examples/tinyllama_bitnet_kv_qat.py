import argparse
import copy
import os
import sys

import torch
import torch.nn.functional as F
from tqdm import tqdm

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

EXAMPLES_DIR = os.path.dirname(__file__)
if EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, EXAMPLES_DIR)

from attention_quant_test import (  # noqa: E402
    load_checkpoint_if_available,
    load_model_and_loader,
    maybe_limit_loader,
    parse_int_dim,
    test_model,
)
from MiCoUtils import replace_quantize_attn_layers  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="QAT/distillation for TinyLLaMa BitNet K/V attention.")
    parser.add_argument("model_name", type=str, default="tinyllama_3m")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="output/ckpt")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--input-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--distill-alpha", type=float, default=0.5)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--train-scope", choices=["attn", "attn_norm", "all"], default="attn_norm")
    parser.add_argument("--q-quant", type=str, default="int8")
    parser.add_argument("--bitnet-scale", type=str, default="max", choices=["max", "mean"])
    parser.add_argument("--bitnet-group-size", type=int, default=None)
    parser.add_argument("--bitnet-group-dim", type=int, default=-1)
    parser.add_argument("--bitnet-clip", type=float, default=None)
    parser.add_argument("--int-dim-k", type=str, default="-2")
    parser.add_argument("--int-dim-v", type=str, default="-1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save", type=str, default=None)
    return parser.parse_args()


def set_train_scope(model, scope):
    for param in model.parameters():
        param.requires_grad = scope == "all"
    if scope == "all":
        return
    train_tokens = ["attention.wq", "attention.wk", "attention.wv", "attention.wo"]
    if scope == "attn_norm":
        train_tokens += ["attention_norm", "ffn_norm", "norm", "output"]
    for name, param in model.named_parameters():
        if any(token in name for token in train_tokens):
            param.requires_grad = True


def apply_bitnet_kv(model, args):
    n_attn = model.n_attn_layers
    replace_quantize_attn_layers(
        model,
        {
            "q": [args.q_quant] * n_attn,
            "k": ["bitnet"] * n_attn,
            "v": ["bitnet"] * n_attn,
            "score": ["none"] * n_attn,
        },
        bitnet_scale=args.bitnet_scale,
        bitnet_group_size=args.bitnet_group_size,
        bitnet_group_dim=args.bitnet_group_dim,
        bitnet_clip=args.bitnet_clip,
        int_dim_k=parse_int_dim(args.int_dim_k),
        int_dim_v=parse_int_dim(args.int_dim_v),
        quantize_score=False,
    )


def distill_loss(student_logits, teacher_logits, labels, alpha, temperature):
    ce = F.cross_entropy(
        student_logits.view(-1, student_logits.size(-1)),
        labels.view(-1),
        ignore_index=-1,
    )
    if alpha <= 0:
        return ce, ce.detach(), torch.tensor(0.0, device=student_logits.device)
    s = F.log_softmax(student_logits / temperature, dim=-1)
    t = F.softmax(teacher_logits / temperature, dim=-1)
    kl = F.kl_div(s, t, reduction="batchmean") * (temperature ** 2)
    return (1.0 - alpha) * ce + alpha * kl, ce.detach(), kl.detach()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, train_loader, test_loader = load_model_and_loader(args, device)
    if args.batches is not None:
        train_loader = maybe_limit_loader(train_loader, args.batches)
    test_loader = maybe_limit_loader(test_loader, args.eval_batches)
    checkpoint_status = load_checkpoint_if_available(model, args, device)

    teacher = copy.deepcopy(model).to(device).eval()
    for param in teacher.parameters():
        param.requires_grad = False

    apply_bitnet_kv(model, args)
    set_train_scope(model, args.train_scope)
    model.train()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.steps - args.warmup_steps),
    )

    print(f"Model: {args.model_name}")
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_status}")
    print(f"Train scope: {args.train_scope}")
    print(f"Trainable params: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    iterator = iter(train_loader)
    progress = tqdm(range(args.steps))
    for step in progress:
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            x, y = next(iterator)
        x = x.to(device)
        y = y.to(device)

        with torch.no_grad():
            teacher_logits = teacher(x, y)
        student_logits = model(x, y)
        loss, ce, kl = distill_loss(
            student_logits,
            teacher_logits,
            y,
            alpha=args.distill_alpha,
            temperature=args.temperature,
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step < args.warmup_steps:
            lr = args.lr * float(step + 1) / float(max(1, args.warmup_steps))
            for group in optimizer.param_groups:
                group["lr"] = lr
        else:
            scheduler.step()

        progress.set_description(
            f"loss={loss.item():.4f} ce={ce.item():.4f} kl={kl.item():.4f}"
        )

    result = test_model(model, test_loader, device)
    print(f"Final: {result}")
    if args.save is not None:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        torch.save({"model": model.state_dict(), "args": vars(args), "result": result}, args.save)
        print(f"Saved {args.save}")


if __name__ == "__main__":
    main()
