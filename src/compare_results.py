"""Compare pretrained vs SimCLR-adapted linear-probe metrics (assignment reporting)."""

import argparse
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
DEFAULT_PRETRAINED = SRC_DIR / "results" / "pretrained" / "metrics.txt"
DEFAULT_ADAPTED = SRC_DIR / "results" / "adapted" / "metrics.txt"

METRIC_KEYS = ("accuracy", "precision", "recall", "f1", "auroc")


def parse_metrics_file(path):
    text = Path(path).read_text(encoding="utf-8")
    blocks = {}
    current = None
    for line in text.splitlines():
        line = line.strip()
        if line in ("val", "test"):
            current = line
            blocks[current] = {}
            continue
        if current and ":" in line and not line.startswith("["):
            key, value = line.split(":", 1)
            key = key.strip()
            value = value.strip()
            if key in METRIC_KEYS:
                blocks[current][key] = float(value)
    if "test" not in blocks:
        raise ValueError(f"Could not parse test metrics from {path}")
    return blocks


def delta(pre, post):
    return post - pre


def format_table(pretrained, adapted):
    rows = []
    for split in ("val", "test"):
        for key in METRIC_KEYS:
            p = pretrained[split][key]
            a = adapted[split][key]
            d = delta(p, a)
            rows.append((split, key, p, a, d))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Print side-by-side metrics for pretrained vs adapted encoders"
    )
    parser.add_argument("--pretrained", type=str, default=str(DEFAULT_PRETRAINED))
    parser.add_argument("--adapted", type=str, default=str(DEFAULT_ADAPTED))
    args = parser.parse_args()

    pre = parse_metrics_file(args.pretrained)
    adp = parse_metrics_file(args.adapted)
    rows = format_table(pre, adp)

    print("CN/MCI/AD linear probe: pretrained BrainIAC vs SimCLR-adapted encoder")
    print(f"pretrained metrics: {args.pretrained}")
    print(f"adapted metrics:    {args.adapted}")
    print()
    header = f"{'split':<6} {'metric':<10} {'pretrained':>12} {'adapted':>12} {'delta':>10}"
    print(header)
    print("-" * len(header))
    for split, key, p, a, d in rows:
        print(f"{split:<6} {key:<10} {p:12.4f} {a:12.4f} {d:+10.4f}")

    test_gain = delta(pre["test"]["accuracy"], adp["test"]["accuracy"])
    print()
    if test_gain > 0:
        print(
            f"Test accuracy improved by {test_gain:.4f} after continued contrastive learning "
            "(SimCLR adaptation on training MRI only)."
        )
    elif test_gain < 0:
        print(
            f"Test accuracy decreased by {-test_gain:.4f} after SimCLR adaptation "
            "(see val/test metrics and confusion matrices for details)."
        )
    else:
        print("Test accuracy unchanged between pretrained and adapted encoders.")


if __name__ == "__main__":
    main()