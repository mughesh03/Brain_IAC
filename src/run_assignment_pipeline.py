"""Run assignment tasks 1–4: extract, linear probe, SimCLR adapt, evaluate."""

import argparse
import subprocess
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent


def run_module(script, args_list):
    cmd = [sys.executable, str(SRC_DIR / script), *args_list]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=SRC_DIR)


def parse_args():
    parser = argparse.ArgumentParser(description="Run BrainIAC assignment pipeline (tasks 1–4)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--skip-finetune",
        action="store_true",
        help="Skip task 3 if checkpoints/BrainIAC_simclr_finetuned.ckpt already exists",
    )
    parser.add_argument(
        "--finetune-epochs",
        type=int,
        default=50,
        help="Epochs for task 3 (SimCLR adaptation)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device_args = []
    if args.device:
        device_args = ["--device", args.device]

    pretrained_ckpt = SRC_DIR / "checkpoints" / "BrainIAC.ckpt"
    adapted_ckpt = SRC_DIR / "checkpoints" / "BrainIAC_simclr_finetuned.ckpt"
    for path in (pretrained_ckpt,):
        if not path.is_file():
            raise SystemExit(f"Missing {path}. Download checkpoints (see README).")

    # Task 1 — pretrained feature extraction (frozen encoder)
    run_module(
        "extract_features.py",
        [
            "--checkpoint",
            str(pretrained_ckpt),
            "--output",
            "features/pretrained.npz",
            "--batch-size",
            str(args.batch_size),
            "--val-fraction",
            str(args.val_fraction),
            "--seed",
            str(args.seed),
            *device_args,
        ],
    )

    # Task 2 — linear probing on pretrained features
    run_module(
        "linear_probe.py",
        [
            "--features",
            "features/pretrained.npz",
            "--output-dir",
            "results/pretrained",
            "--seed",
            str(args.seed),
        ],
    )

    # Task 3 — SimCLR fine-tuning on training MRI only (test held out)
    if args.skip_finetune and adapted_ckpt.is_file():
        print(f"Skipping finetune; using existing {adapted_ckpt}", flush=True)
    else:
        finetune_args = [
            "--epochs",
            str(args.finetune_epochs),
            "--batch-size",
            "8",
            "--lr",
            "0.0001",
            "--weight-decay",
            "0.00003",
            "--temperature",
            "0.1",
            "--warmup-epochs",
            "5",
            "--val-fraction",
            str(args.val_fraction),
            "--seed",
            str(args.seed),
            *device_args,
        ]
        run_module("finetune_simclr.py", finetune_args)

    if not adapted_ckpt.is_file():
        raise SystemExit(f"Missing adapted checkpoint: {adapted_ckpt}")

    # Task 4a — frozen adapted encoder feature extraction
    run_module(
        "extract_features.py",
        [
            "--checkpoint",
            str(adapted_ckpt),
            "--output",
            "features/adapted.npz",
            "--batch-size",
            str(args.batch_size),
            "--val-fraction",
            str(args.val_fraction),
            "--seed",
            str(args.seed),
            *device_args,
        ],
    )

    # Task 4b — linear probing on adapted features
    run_module(
        "linear_probe.py",
        [
            "--features",
            "features/adapted.npz",
            "--output-dir",
            "results/adapted",
            "--seed",
            str(args.seed),
        ],
    )

    run_module("compare_results.py", [])
    print("Pipeline complete. See results/pretrained/ and results/adapted/.", flush=True)


if __name__ == "__main__":
    main()