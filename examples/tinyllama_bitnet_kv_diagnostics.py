import argparse
import os
import sys

import torch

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
)
from MiCoQLayers import BitLLaMaAttention  # noqa: E402
from MiCoUtils import replace_quantize_attn_layers  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Collect BitNet KV quantization diagnostics for TinyLLaMa attention.")
    parser.add_argument("model_name", type=str, default="tinyllama_3m")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="output/ckpt")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--input-len", type=int, default=256)
    parser.add_argument("--bitnet-scale", type=str, default="mean", choices=["max", "mean"])
    parser.add_argument("--bitnet-group-size", type=int, default=None)
    parser.add_argument("--bitnet-group-dim", type=int, default=-1)
    parser.add_argument("--bitnet-clip", type=float, default=None)
    parser.add_argument("--int-dim-k", type=str, default="-2")
    parser.add_argument("--int-dim-v", type=str, default="-1")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def tensor_stats(original, quantized):
    return {
        "nonzero": float((quantized != 0).float().mean().item()),
        "rel_l2": float(((quantized - original).norm() / original.norm().clamp(min=1e-12)).item()),
        "mse": float(((quantized - original) ** 2).mean().item()),
        "abs_mean": float(original.abs().mean().item()),
        "abs_max": float(original.abs().max().item()),
    }


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    model, _calib_loader, test_loader = load_model_and_loader(args, device)
    test_loader = maybe_limit_loader(test_loader, args.batches)
    checkpoint_status = load_checkpoint_if_available(model, args, device)

    n_attn = model.n_attn_layers
    replace_quantize_attn_layers(
        model,
        {
            "q": ["none"] * n_attn,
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
        quantize_q=False,
        quantize_score=False,
    )
    model.eval()

    records = {}
    for idx, module in enumerate(m for m in model.modules() if isinstance(m, BitLLaMaAttention)):
        original_forward = module.forward

        def make_wrapped(layer_idx, mod, old_forward):
            def wrapped(q, k, v):
                kq = mod._quantize_k(k)
                vq = mod._quantize_v(v)
                records[layer_idx] = {
                    "k": tensor_stats(k, kq),
                    "v": tensor_stats(v, vq),
                }
                return old_forward(q, k, v)
            return wrapped

        module.forward = make_wrapped(idx, module, original_forward)

    with torch.no_grad():
        for x, y in test_loader:
            x = x.to(device)
            y = y.to(device)
            model(x, y)
            break

    print(f"Model: {args.model_name}")
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_status}")
    print(f"BitNet scale={args.bitnet_scale}, group={args.bitnet_group_size}, clip={args.bitnet_clip}")
    print(f"K dim={args.int_dim_k}, V dim={args.int_dim_v}")
    print()
    print(f"{'Layer':>5} {'K_nz':>8} {'K_rel':>8} {'V_nz':>8} {'V_rel':>8} {'K_mse':>10} {'V_mse':>10}")
    for idx in sorted(records):
        k = records[idx]["k"]
        v = records[idx]["v"]
        print(
            f"{idx:>5} {k['nonzero']:>8.4f} {k['rel_l2']:>8.4f} "
            f"{v['nonzero']:>8.4f} {v['rel_l2']:>8.4f} "
            f"{k['mse']:>10.6f} {v['mse']:>10.6f}"
        )


if __name__ == "__main__":
    main()
