#!/usr/bin/env python3
"""
compare_runs.py
----------------
Reads multiple eval summary.json files and prints a ranked comparison table.
Useful for comparing different pruning ratios or runs side by side.

Usage:
  python src/compare_runs.py \
      data/output/run_ratio10/eval_results/summary.json \
      data/output/run_ratio20/eval_results/summary.json \
      data/output/run_ratio30/eval_results/summary.json

  # Auto-discover all summaries under a directory
  python src/compare_runs.py --scan data/output/sweep_01
"""

import argparse
import json
import os
import glob


METRICS = [
    ("rouge_l_mean",          "ROUGE-L",   "{:.4f}"),
    ("f1_mean",               "Token F1",  "{:.4f}"),
    ("bleu1_mean",            "BLEU-1",    "{:.4f}"),
    ("yaml_valid_mean",       "YAML Valid","{:.1%}"),
    ("play_structure_mean",   "Playbook",  "{:.4f}"),
    ("task_blocks_mean",      "TaskBlocks","{:.4f}"),
    ("fqcn_compliance_mean",  "FQCN",      "{:.4f}"),
    ("tokens_per_second",     "Tok/s",     "{:.1f}"),
    ("avg_latency_s",         "Latency(s)",":{:.3f}"),
]


def load_summary(path: str) -> dict:
    with open(path) as f:
        s = json.load(f)
    # Use the directory name two levels up as the run label
    label = os.path.basename(os.path.dirname(os.path.dirname(path)))
    s["_label"] = label
    s["_path"]  = path
    return s


def print_table(summaries: list[dict], sort_by: str = "rouge_l_mean"):
    summaries.sort(key=lambda x: x.get(sort_by, 0), reverse=True)

    col_w = 12
    label_w = 28

    # Header
    header = f"  {'Run':<{label_w}}"
    for _, col_name, _ in METRICS:
        header += f"  {col_name:>{col_w}}"
    print(f"\n{'='*80}")
    print("  Eval Comparison — Ranked by ROUGE-L")
    print(f"{'='*80}")
    print(header)
    print(f"  {'─'*(label_w + (col_w+2)*len(METRICS))}")

    for s in summaries:
        row = f"  {s['_label']:<{label_w}}"
        for key, _, fmt in METRICS:
            val = s.get(key)
            if val is None:
                row += f"  {'—':>{col_w}}"
            else:
                # Strip leading colon from format strings that have it
                clean_fmt = fmt.lstrip(":")
                try:
                    row += f"  {format(val, clean_fmt):>{col_w}}"
                except Exception:
                    row += f"  {str(val):>{col_w}}"
        print(row)

    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*",  help="Paths to summary.json files")
    ap.add_argument("--scan", default=None, help="Directory to auto-discover summary.json files")
    ap.add_argument("--sort", default="rouge_l_mean", help="Metric to sort by")
    args = ap.parse_args()

    paths = list(args.paths)
    if args.scan:
        found = glob.glob(os.path.join(args.scan, "**/summary.json"), recursive=True)
        paths += found
        print(f"  Found {len(found)} summary files under {args.scan}")

    if not paths:
        print("No summary files provided. Use positional args or --scan <dir>")
        return

    summaries = []
    for p in paths:
        if not os.path.exists(p):
            print(f"  ⚠  Not found: {p}")
            continue
        summaries.append(load_summary(p))

    if not summaries:
        print("No valid summary files loaded.")
        return

    print_table(summaries, sort_by=args.sort)


if __name__ == "__main__":
    main()
