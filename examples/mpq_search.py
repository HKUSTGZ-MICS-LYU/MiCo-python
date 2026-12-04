import json
import copy
import torch
import argparse
import random
import numpy as np
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from matplotlib import pyplot as plt

from MiCoEval import MiCoEval

from models import model_zoo

from tqdm import tqdm

from searchers import (
    RegressionSearcher, BayesSearcher, 
    NLPSearcher, HAQSearcher, MiCoSearcher,
    BayesianBitsSearcher, HAWQSearcher, SimpleSearcher,
)

argsparse = argparse.ArgumentParser()
argsparse.add_argument("model_name", type=str)
argsparse.add_argument("--init", type=int , default=16)
argsparse.add_argument("--methods", type=str, default="nlp,haq,bo,mico")
argsparse.add_argument("-n", "--n-search", type=int, default=16)
argsparse.add_argument("-c", "--constraint-factor", type=float, default=0.5)
argsparse.add_argument("-ctype", "--constraint", type=str, default="bops")
argsparse.add_argument("-t", "--trails", type=int, default=1)
argsparse.add_argument("-m", "--mode", type=str, default="ptq_acc")
argsparse.add_argument("-e", "--epochs", type=int, default=1)
argsparse.add_argument("--output-json", type=str, default=None)
argsparse.add_argument("--qtypes", type=str, default=None,
                       help="Comma-separated bitwidth search space, e.g. 1,2,4,8 or 4,5,6,7,8")
argsparse.add_argument("--pruning", action="store_true",
                       help="Add structured channel pruning ratios to MiCo search")
argsparse.add_argument("--pruning-types", type=str, default="0,0.125,0.25,0.375,0.5",
                       help="Comma-separated channel pruning ratios")
argsparse.add_argument("--attention-pruning", action="store_true",
                       help="Add attention head/group pruning ratios to MiCo search")
argsparse.add_argument("--attention-pruning-types", type=str, default="0,0.25,0.5,0.75",
                       help="Comma-separated attention head/group pruning ratios")
argsparse.add_argument("--bb-mu", type=float, default=None,
                       help="Single BayesianBits regularization strength. Overrides --bb-mu-grid when set.")
argsparse.add_argument("--bb-mu-grid", type=str, default="0.01,0.03,0.05")
argsparse.add_argument("--bb-lr", type=float, default=1e-3)
argsparse.add_argument("--bb-gamma-init", type=str, default="0.0",
                       help="Scalar or comma-separated gate initialization, e.g. 6.0 or 0,0,-1,-1")
argsparse.add_argument("--bb-objective", type=str, default="constrained",
                       choices=["constrained", "pareto", "target"],
                       help="target pulls expected BOP toward the center of a small band below the constraint")
argsparse.add_argument("--bb-constraint-lambda", type=float, default=10.0)
argsparse.add_argument("--bb-constraint-margin", type=float, default=1.0,
                       help="Multiplier on target constraint for constrained BB; <1 is stricter")
argsparse.add_argument("--bb-target-under", type=float, default=0.1,
                       help="For --bb-objective target, set the below-target band width; 0.1 targets 0.95x constraint")
argsparse.add_argument("--bb-decode", type=str, default="hard",
                       choices=["hard", "expected_floor", "expected_nearest"],
                       help="Decode learned BayesianBits gates into a discrete MiCo scheme")
argsparse.add_argument("--bb-select", type=str, default="best_acc",
                       choices=["best_acc", "closest_feasible", "closest"],
                       help="Select BayesianBits candidates by feasible accuracy or constraint closeness")
argsparse.add_argument("--bb-max-batches", type=int, default=None)
argsparse.add_argument("--bb-train-weights", type=str, default="auto",
                       choices=["auto", "yes", "no"])
argsparse.add_argument("--hawq-trace-samples", type=int, default=8,
                       help="Number of Hutchinson samples for HAWQ Hessian trace estimation")
argsparse.add_argument("--hawq-max-batches", type=int, default=4,
                       help="Maximum calibration batches cycled during HAWQ Hessian trace estimation")
argsparse.add_argument("--hawq-cache", type=str, default=None,
                       help="Optional JSON cache path for HAWQ trace and sensitivity tables")
argsparse.add_argument("--hawq-force-refresh", action="store_true",
                       help="Recompute HAWQ trace and sensitivity even if cache exists")
argsparse.add_argument("--hawq-no-fix-first-last", action="store_true",
                       help="Disable HAWQ default behavior of fixing first/last layers to high bitwidth")
argsparse.add_argument("--hawq-first-last-bit", type=int, default=None,
                       help="Bitwidth for fixed first/last layers; defaults to max(qtypes)")
argsparse.add_argument("--simple-fix-first-last", action="store_true",
                       help="For SimpleSearcher, keep first/last layers at max(qtypes) and quantize middle layers uniformly")
argsparse.add_argument("--batch-size", type=int, default=32)
argsparse.add_argument("--num-workers", type=int, default=None,
                       help="Override model_zoo.NUM_WORKERS for local smoke tests or constrained environments")
argsparse.add_argument("--num-samples", type=int, default=None,
                       help="Override MiCoSearcher.NUM_SAMPLES (near-constraint sampling pool); useful for small-budget smoke runs")
argsparse.add_argument("--val-size", type=int, default=0,
                       help="Carve this many samples from the official train split as the search objective set. "
                            "0 keeps the previous behavior of searching on the evaluation loader.")
argsparse.add_argument("--record-json", type=str, default=None,
                       help="Append one JSON record per (method, seed) run with best scheme, realized cost and test accuracy")
argsparse.add_argument("--tag", type=str, default="",
                       help="Filename infix for figures/traces/records, e.g. bw, bwp or p. Empty keeps legacy names.")

args = argsparse.parse_args()


def parse_ratio_list(raw_value: str):
    values = [float(value) for value in raw_value.split(",") if value.strip()]
    if not values:
        raise ValueError("pruning ratio search space cannot be empty")
    if any(value < 0.0 or value >= 1.0 for value in values):
        raise ValueError("pruning ratios must be in [0, 1)")
    return values


def parse_bb_gamma_init(raw_value: str, bitwidths: list):
    gate_transitions = list(zip(bitwidths[:-1], bitwidths[1:]))
    n_gates = len(gate_transitions)
    if "," not in raw_value:
        return float(raw_value)
    values = [float(x) for x in raw_value.split(",") if x]
    if len(values) != n_gates:
        raise ValueError(
            f"--bb-gamma-init has {len(values)} values, but qtypes={bitwidths} "
            f"requires {n_gates} gates for transitions {gate_transitions}"
        )
    return values


CIFAR_STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": (
        (0.5070751592371323, 0.48654887331495095, 0.4409178433670343),
        (0.2673342858792401, 0.2564384629170883, 0.27615047132568404),
    ),
}


def build_val_loader(model_name: str, val_size: int, batch_size: int, num_workers: int):
    """Held-out validation split carved from the official train split."""

    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    dataset_name = None
    for candidate in ("cifar100", "cifar10"):
        if model_name.endswith(candidate):
            dataset_name = candidate
            break
    if dataset_name is None:
        raise ValueError(
            f"--val-size only supports *_cifar10/*_cifar100 models, got {model_name!r}"
        )
    dataset_cls = datasets.CIFAR100 if dataset_name == "cifar100" else datasets.CIFAR10
    mean, std = CIFAR_STATS[dataset_name]
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean, std)]
    )
    dataset = dataset_cls(root="data", train=True, download=False, transform=transform)
    total = len(dataset)
    start = max(0, total - int(val_size))
    return DataLoader(
        Subset(dataset, range(start, total)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )


def append_record(path: str, record: dict):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    records = []
    if os.path.exists(path):
        with open(path) as handle:
            records = json.load(handle)
    records.append(record)
    with open(path, "w") as handle:
        json.dump(records, handle, indent=2)
    print(f"Appended record to {path}")

model_name = args.model_name
N_INIT = args.init
N_SEARCH = args.n_search
CONSTR_RATIO = args.constraint_factor
CONSTR_TYPE = args.constraint
METHODS = args.methods.split(",")
TRAILS = args.trails
MODE = args.mode
EPOCHS = args.epochs # required for QAT search, ignored for PTQ search
OUTPUT_JSON = args.output_json or f"output/json/{model_name}_search.json"
QTYPES = None if args.qtypes is None else [int(x) for x in args.qtypes.split(",") if x]
PRUNING_TYPES = parse_ratio_list(args.pruning_types)
ATTENTION_PRUNING_TYPES = parse_ratio_list(args.attention_pruning_types)
if args.bb_mu is not None:
    BB_MU_GRID = [args.bb_mu]
else:
    BB_MU_GRID = [float(x) for x in args.bb_mu_grid.split(",") if x]

if __name__ == "__main__":

    if QTYPES is not None:
        bitwidths = QTYPES
    elif MODE == "ptq_acc":
        bitwidths = [4, 5, 6, 7, 8]
    elif MODE == "qat_acc":
        bitwidths = [1, 2, 4, 8]
    else:
        bitwidths = [4, 5, 6, 7, 8]
    BB_GAMMA_INIT = parse_bb_gamma_init(args.bb_gamma_init, bitwidths)
    if "bb" in METHODS:
        print("BB Gate Transitions:", list(zip(bitwidths[:-1], bitwidths[1:])))

    if args.num_workers is not None:
        model_zoo.NUM_WORKERS = args.num_workers
    model, train_loader, test_loader = model_zoo.from_zoo(model_name, batch_size=args.batch_size)

    eval_loader = test_loader
    if args.val_size > 0:
        eval_loader = build_val_loader(
            model_name, args.val_size, args.batch_size, model_zoo.NUM_WORKERS
        )
        print(
            f"Search objective uses a {args.val_size}-sample validation split; "
            f"the official test split is reserved for the final record."
        )

    evaluator = MiCoEval(
        model,
        EPOCHS,
        train_loader,
        eval_loader,
        f"output/ckpt/{model_name}.pth",
        output_json=OUTPUT_JSON,
        pruning_mode="structured" if args.pruning else "none",
        pruning_types=PRUNING_TYPES if args.pruning else None,
        attention_pruning_mode="heads" if args.attention_pruning else "none",
        attention_pruning_types=ATTENTION_PRUNING_TYPES if args.attention_pruning else None,
    )

    dim = evaluator.dim
    if (args.pruning or args.attention_pruning) and any(method != "mico" for method in METHODS):
        raise ValueError(
            "--pruning/--attention-pruning currently extends only MiCoSearcher; use --methods mico"
        )

    evaluator.set_constraint(CONSTR_TYPE)

    dense_scheme = [max(bitwidths)] * (evaluator.n_layers * 2)
    dense_scheme += [0.0] * (evaluator.pruning_dim + evaluator.attention_pruning_dim)
    max_c = evaluator.constr(dense_scheme)
    print("Maximum Constraints (dense INT8):", max_c)
    min_scheme = [min(bitwidths)] * (evaluator.n_layers * 2)
    # Respect per-dimension choices: protected layers (e.g. the classifier
    # output or residual-coupled widths) only allow ratio 0.
    min_scheme += [max(choices) for choices in evaluator.pruning_choices_by_dim]
    min_scheme += [
        max(choices) for choices in evaluator.attention_pruning_choices_by_dim
    ]
    min_c = evaluator.constr(min_scheme)
    print("Minimum Constraints:", min_c)

    print(f"Target Constraints: {max_c*CONSTR_RATIO} ({CONSTR_RATIO:.2%} of max)")
    res_data = {}

    methods = METHODS

    test_evaluator = None
    if args.record_json and args.val_size > 0:
        test_evaluator = MiCoEval(
            copy.deepcopy(model),
            EPOCHS,
            train_loader,
            test_loader,
            f"output/ckpt/{model_name}.pth",
            output_json=f"{OUTPUT_JSON}.test.json",
            pruning_mode="structured" if args.pruning else "none",
            pruning_types=PRUNING_TYPES if args.pruning else None,
            attention_pruning_mode="heads" if args.attention_pruning else "none",
            attention_pruning_types=ATTENTION_PRUNING_TYPES if args.attention_pruning else None,
        )

    for seed in range(TRAILS):
        
        for method in methods:
            
            if method not in res_data:
                res_data[method] = []

            random.seed(seed)
            np.random.seed(seed)
            torch.random.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.random.manual_seed(seed)

            print("Model Type:", method)
            search_start = time.time()
            if method == "bo":
                searcher = BayesSearcher(
                    evaluator, n_inits=N_INIT, qtypes=bitwidths)
            elif method == "nlp":
                searcher = NLPSearcher(
                    evaluator, n_inits=N_INIT, qtypes=bitwidths, use_sos=(MODE=="qat_acc")
                )
            elif method == "mico":
                searcher = MiCoSearcher(
                    evaluator,
                    n_inits=N_INIT,
                    qtypes=bitwidths,
                    pruning_types=PRUNING_TYPES if args.pruning else None,
                    attention_pruning_types=(
                        ATTENTION_PRUNING_TYPES if args.attention_pruning else None
                    ),
                )
                if args.num_samples is not None:
                    searcher.NUM_SAMPLES = args.num_samples
            elif method == "haq":
                searcher = HAQSearcher(
                    evaluator, n_inits=N_INIT, qtypes=bitwidths
                    )
            elif method == "bb":
                searcher = BayesianBitsSearcher(
                    evaluator, n_inits=N_INIT, qtypes=bitwidths,
                    mu_grid=BB_MU_GRID, lr=args.bb_lr,
                    gamma_init=BB_GAMMA_INIT,
                    max_batches=args.bb_max_batches,
                    train_weights=args.bb_train_weights,
                    objective=args.bb_objective,
                    constraint_lambda=args.bb_constraint_lambda,
                    constraint_margin=args.bb_constraint_margin,
                    decode_mode=args.bb_decode,
                    select_mode=args.bb_select,
                    target_under=args.bb_target_under,
                )
            elif method == "hawq":
                searcher = HAWQSearcher(
                    evaluator, n_inits=N_INIT, qtypes=bitwidths,
                    trace_samples=args.hawq_trace_samples,
                    max_batches=args.hawq_max_batches,
                    cache_path=args.hawq_cache,
                    force_refresh=args.hawq_force_refresh,
                    fix_first_last=not args.hawq_no_fix_first_last,
                    first_last_bit=args.hawq_first_last_bit,
                )
            elif method == "simple":
                searcher = SimpleSearcher(
                    evaluator, n_inits=N_INIT, qtypes=bitwidths,
                    fix_first_last=args.simple_fix_first_last,
                )
            else:
                searcher = RegressionSearcher(
                    evaluator, n_inits=N_INIT, qtypes=bitwidths,
                    model_type=method)

            if (method in ["nlp", "simple", "hawq"]) \
                and (len(res_data[method]) > 0):
                # NLP gives fixed solution
                continue

            res_x, res_y = searcher.search(
                N_SEARCH, MODE, CONSTR_TYPE, max_c*CONSTR_RATIO)

            print(f"Best Scheme: {res_x}")
            print(f"Best Accuracy: {res_y}")
            print(f"Accuracy Drop: {evaluator.baseline_acc - res_y:.4f}" )
            print(f"Search Time:", time.time() - search_start)
            res = evaluator.constr(res_x)
            print(f"MPQ Real Constraint: {res} ({res / max_c:.2%})")
            if MODE == "qat_acc":
                # Final Fine-tuning and evaluation
                print("Starting QAT fine-tuning...")
                final_acc = evaluator.eval_qat(res_x, EPOCHS*2)
                print(f"Final QAT Accuracy: {final_acc}")
                searcher.best_trace.append(final_acc)
            if args.record_json:
                record = {
                    "model": model_name,
                    "method": method,
                    "space": args.tag or ("bwp" if args.pruning else "bw"),
                    "factor": CONSTR_RATIO,
                    "seed": seed,
                    "mode": MODE,
                    "constraint_type": CONSTR_TYPE,
                    "n_inits": N_INIT,
                    "n_iter": N_SEARCH,
                    "num_samples": searcher.NUM_SAMPLES,
                    "qtypes": list(bitwidths),
                    "pruning_types": PRUNING_TYPES if args.pruning else None,
                    "n_layers": evaluator.n_layers,
                    "pruning_dim": evaluator.pruning_dim,
                    "max_constraint": float(max_c),
                    "target_constraint": float(max_c * CONSTR_RATIO),
                    "best_scheme": [float(value) for value in res_x],
                    "best_val_acc": float(res_y),
                    "realized_bops": float(res),
                    "bops_ratio": float(res) / float(max_c),
                    "realized_size": float(evaluator.eval_size(res_x)),
                    "search_seconds": time.time() - search_start,
                    "fp_val_acc": float(evaluator.fp_acc),
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                if test_evaluator is not None:
                    record["best_test_acc"] = float(test_evaluator.eval_ptq(res_x))
                    record["fp_test_acc"] = float(test_evaluator.fp_acc)
                append_record(args.record_json, record)
            res_data[method].append(searcher.best_trace)

    final_res = {}
    final_trace = {}
    # Plot Average Results
    for method in res_data.keys():
        avg_trace = np.mean(res_data[method], axis=0)
        final_res[method] = avg_trace[-1]
        final_trace[method] = avg_trace.tolist()
        plt.plot(avg_trace, label=method)

    plt.legend()
    os.makedirs("output/figs", exist_ok=True)
    os.makedirs("output/txt", exist_ok=True)
    os.makedirs("output/json", exist_ok=True)
    tag_infix = f"_{args.tag}" if args.tag else ""
    plt.savefig(f"output/figs/{model_name}{tag_infix}_search_{CONSTR_RATIO}_{MODE}.pdf")

    with open(f"output/txt/{model_name}{tag_infix}_search_{CONSTR_RATIO}_{MODE}.txt", "w") as f:
        for method in final_res.keys():
            f.write(f"{method}: {final_res[method]}\n")

    with open(f"output/json/{model_name}{tag_infix}_search_{CONSTR_RATIO}_{MODE}_trace.json", "w") as f:
        json.dump(final_trace, f)

    # plt.show()
