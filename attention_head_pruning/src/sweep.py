#!/usr/bin/env python3
"""
sweep.py
---------
Runs the pruning pipeline across a grid of head_prune_ratio and alpha values.
Collects eval metrics for each and prints a ranked comparison table.

Usage:
  CUDA_VISIBLE_DEVICES=1 python src/sweep.py \
      --model unsloth/gpt-oss-20b \
      --calib_jsonl data/input/ansible_train_80.jsonl \
      --eval_jsonl  data/input/ansible_test_20.jsonl \
      --out_dir     data/output/sweep_01

  # Dry run (print configs only)
  python src/sweep.py --dry_run ...
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from itertools import product

_SRC = os.path.dirname(os.path.abspath(__file__))

# ── Grid ──────────────────────────────────────────────────────────────────────
PRUNE_RATIOS = [0.10, 0.20, 0.30, 0.40]   # fraction of heads to zero out
ALPHAS       = [0.7]                        # grad_norm weight; add 0.5 to sweep


def tag(ratio: float, alpha: float) -> str:
    return f"ratio{int(ratio*100):02d}_alpha{int(alpha*10)}"


def run_experiment(model, calib, eval_jsonl, out_dir, ratio, alpha,
                   torch_dtype, max_samples, max_new_tokens, dry_run) -> dict:
    exp_tag = tag(ratio, alpha)
    exp_out = os.path.join(out_dir, exp_tag)

    print(f"\n{'─'*60}")
    print(f"  [{exp_tag}]  ratio={ratio}  alpha={alpha}")

    if dry_run:
        print("  [DRY RUN — skipping]")
        return {"tag": exp_tag, "ratio": ratio, "alpha": alpha, "status": "dry_run"}

    cmd = [
        sys.executable, os.path.join(_SRC, "run_pipeline.py"),
        "--model",            model,
        "--calib_jsonl",      calib,
        "--eval_jsonl",       eval_jsonl,
        "--out_dir",          exp_out,
        "--head_prune_ratio", str(ratio),
        "--alpha",            str(alpha),
        "--torch_dtype",      torch_dtype,
        "--max_samples",      str(max_samples),
        "--max_new_tokens",   str(max_new_tokens),
    ]

    result = subprocess.run(cmd)
    status = "success" if result.returncode == 0 else f"failed(rc={result.returncode})"

    # Read summary
    summary_path = os.path.join(exp_out, "eval_results", "summary.json")
    metrics = {}
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            metrics = json.load(f)

    return {
        "tag":              exp_tag,
        "ratio":            ratio,
        "alpha":            alpha,
        "status":           status,
        "rouge_l":          metrics.get("rouge_l_mean"),
        "f1":               metrics.get("f1_mean"),
        "yaml_valid":       metrics.get("yaml_valid_mean"),
        "fqcn_compliance":  metrics.get("fqcn_compliance_mean"),
        "tokens_per_second":metrics.get("tokens_per_second"),
    }


def print_table(results: list[dict]):
    print(f"\n{'='*80}")
    print("  Sweep Results — Ranked by ROUGE-L")
    print(f"{'='*80}")
    header = f"  {'Tag':<22} {'Ratio':>6} {'ROUGE-L':>8} {'F1':>8} {'YAML%':>7} {'FQCN':>7} {'Tok/s':>8}"
    print(header)
    print(f"  {'─'*70}")
    ranked = [r for r in results if r.get("rouge_l") is not None]
    ranked.sort(key=lambda x: x["rouge_l"], reverse=True)
    for r in ranked:
        print(
            f"  {r['tag']:<22} {r['ratio']:>6.0%} "
            f"{r['rouge_l']:>8.4f} {r['f1']:>8.4f} "
            f"{r['yaml_valid']*100:>6.1f}% {r['fqcn_compliance']:>7.4f} "
            f"{r['tokens_per_second']:>8.1f}"
        )
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",          required=True)
    ap.add_argument("--calib_jsonl",    required=True)
    ap.add_argument("--eval_jsonl",     required=True)
    ap.add_argument("--out_dir",        required=True)
    ap.add_argument("--torch_dtype",    default="bf16", choices=["bf16","fp16","fp32"])
    ap.add_argument("--max_samples",    type=int, default=256)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--dry_run",        action="store_true")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    combos = list(product(PRUNE_RATIOS, ALPHAS))

    print(f"\n  Pruning Sweep — {len(combos)} experiments")
    print(f"  Ratios : {PRUNE_RATIOS}")
    print(f"  Alphas : {ALPHAS}")

    results = []
    for i, (ratio, alpha) in enumerate(combos, 1):
        print(f"\n[{i}/{len(combos)}]")
        r = run_experiment(
            model=args.model, calib=args.calib_jsonl, eval_jsonl=args.eval_jsonl,
            out_dir=args.out_dir, ratio=ratio, alpha=alpha,
            torch_dtype=args.torch_dtype, max_samples=args.max_samples,
            max_new_tokens=args.max_new_tokens, dry_run=args.dry_run,
        )
        results.append(r)

    # Save sweep summary
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(args.out_dir, f"sweep_summary_{ts}.json")
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Sweep summary saved → {summary_path}")

    if not args.dry_run:
        print_table(results)


if __name__ == "__main__":
    main()
