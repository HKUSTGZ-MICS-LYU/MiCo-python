import argparse
import csv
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
    apply_smoothquant_if_enabled,
    load_checkpoint_if_available,
    load_model_and_loader,
    maybe_limit_loader,
    parse_int_dim,
    test_model,
)
from MiCoUtils import replace_quantize_attn_layers  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="PTQ sweep for TinyLLaMa BitNet K/V attention.")
    parser.add_argument("model_name", type=str, default="tinyllama_3m")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="output/ckpt")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--no-checkpoint", action="store_true")
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--input-len", type=int, default=256)
    parser.add_argument("--weight-q", type=int, default=8)
    parser.add_argument("--act-q", type=int, default=8)
    parser.add_argument("--q-quant", type=str, default="int8")
    parser.add_argument("--score-quant", type=str, default="none")
    parser.add_argument("--bitnet-scales", nargs="+", default=["mean", "max"], choices=["mean", "max"])
    parser.add_argument("--k-dims", nargs="+", default=["-2", "-1", "none"])
    parser.add_argument("--v-dims", nargs="+", default=["-1", "-2", "none"])
    parser.add_argument("--group-sizes", nargs="+", default=["none", "16", "32"])
    parser.add_argument("--bitnet-clips", nargs="+", default=["none", "2.0", "3.0"])
    parser.add_argument("--smoothquant", action="store_true")
    parser.add_argument("--smoothquant-alpha", type=float, default=0.5)
    parser.add_argument("--smoothquant-batches", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-csv", type=str, default="output/tinyllama_bitnet_kv_sweep.csv")
    return parser.parse_args()


def parse_optional_int(value):
    if str(value).lower() in ["none", "null", ""]:
        return None
    return int(value)


def parse_optional_float(value):
    if str(value).lower() in ["none", "null", ""]:
        return None
    return float(value)


def apply_linear_qscheme(model, weight_q, act_q):
    qscheme = [[weight_q] * model.n_layers, [act_q] * model.n_layers]
    if model.n_layers > 0:
        qscheme[0][-1] = 8
        qscheme[1][-1] = 8
    model.set_qscheme(qscheme)


def eval_config(base_model, loader, device, args, config):
    import copy

    model = copy.deepcopy(base_model).to(device)
    apply_linear_qscheme(model, args.weight_q, args.act_q)
    n_attn = model.n_attn_layers
    replace_quantize_attn_layers(
        model,
        {
            "q": [args.q_quant] * n_attn,
            "k": ["bitnet"] * n_attn,
            "v": ["bitnet"] * n_attn,
            "score": [args.score_quant] * n_attn,
        },
        bitnet_scale=config["bitnet_scale"],
        bitnet_group_size=config["group_size"],
        bitnet_group_dim=-1,
        bitnet_clip=config["bitnet_clip"],
        int_dim_k=config["int_dim_k"],
        int_dim_v=config["int_dim_v"],
        quantize_score=args.score_quant != "none",
    )
    return test_model(model, loader, device)


def write_csv(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(
        args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    base_model, calib_loader, test_loader = load_model_and_loader(args, device)
    test_loader = maybe_limit_loader(test_loader, args.batches)
    checkpoint_status = load_checkpoint_if_available(base_model, args, device)
    smooth_status = apply_smoothquant_if_enabled(base_model, calib_loader, args, device) if args.smoothquant else "disabled"

    print(f"Model: {args.model_name}")
    print(f"Device: {device}")
    print(f"Checkpoint: {checkpoint_status}")
    print(f"SmoothQuant: {smooth_status}")
    print(f"Attention layers: {base_model.n_attn_layers}")

    baseline = test_model(base_model, test_loader, device)
    print(f"Baseline: {baseline}")

    rows = []
    for scale in args.bitnet_scales:
        for k_dim in args.k_dims:
            for v_dim in args.v_dims:
                for group_size in args.group_sizes:
                    for clip in args.bitnet_clips:
                        config = {
                            "bitnet_scale": scale,
                            "int_dim_k": parse_int_dim(k_dim),
                            "int_dim_v": parse_int_dim(v_dim),
                            "group_size": parse_optional_int(group_size),
                            "bitnet_clip": parse_optional_float(clip),
                        }
                        result = eval_config(base_model, test_loader, device, args, config)
                        row = {
                            "Scale": scale,
                            "KDim": k_dim,
                            "VDim": v_dim,
                            "GroupSize": group_size,
                            "Clip": clip,
                            "TestLoss": result["TestLoss"],
                            "TestAcc": result["TestAcc"],
                            "LossIncrease": result["TestLoss"] - baseline["TestLoss"],
                            "AccDrop": baseline["TestAcc"] - result["TestAcc"],
                        }
                        rows.append(row)
                        print(
                            f"scale={scale:<4} k={k_dim:<4} v={v_dim:<4} group={group_size:<4} clip={clip:<4} "
                            f"loss={row['TestLoss']:.6f} acc={row['TestAcc']:.6f}"
                        )

    rows.sort(key=lambda r: (r["TestLoss"], -r["TestAcc"]))
    write_csv(args.output_csv, rows)
    print(f"\nBest configs")
    for row in rows[:10]:
        print(row)
    print(f"\nWrote {args.output_csv}")


if __name__ == "__main__":
    main()
