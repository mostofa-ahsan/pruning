#!/usr/bin/env python3
"""
run_pipeline.py
----------------
Orchestrates the full pruning pipeline in a single command:
  Step 1 — Prune attention heads using Ansible calibration data
  Step 2 — Evaluate the pruned model on the eval split
  Step 3 — Print a side-by-side comparison summary

Usage:
  # Default run (30% pruning ratio)
  CUDA_VISIBLE_DEVICES=1 python src/run_pipeline.py \
      --model unsloth/gpt-oss-20b \
      --calib_jsonl data/input/ansible_train_80.jsonl \
      --eval_jsonl  data/input/ansible_test_20.jsonl \
      --out_dir     data/output/run_01

  # Custom pruning ratio
  CUDA_VISIBLE_DEVICES=1 python src/run_pipeline.py \
      --model unsloth/gpt-oss-20b \
      --calib_jsonl data/input/ansible_train_80.jsonl \
      --eval_jsonl  data/input/ansible_test_20.jsonl \
      --out_dir     data/output/run_ratio20 \
      --head_prune_ratio 0.20
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime

_SRC = os.path.dirname(os.path.abspath(__file__))


def run(cmd: list[str], label: str) -> int:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print("  " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n  ✗ {label} failed (rc={result.returncode})")
    else:
        print(f"\n  ✓ {label} complete")
    return result.returncode


def print_summary(prune_out: str, eval_out: str):
    spec_path    = os.path.join(prune_out, "head_prune_spec.json")
    summary_path = os.path.join(eval_out,  "summary.json")

    print(f"\n{'='*60}")
    print("  Pipeline Summary")
    print(f"{'='*60}")

    if os.path.exists(spec_path):
        with open(spec_path) as f:
            spec = json.load(f)
        total = spec["n_layers"] * spec["n_heads"]
        pruned = sum(len(v) for v in spec["prune_map"].values())
        print(f"  Pruning ratio   : {spec['head_prune_ratio']*100:.0f}%")
        print(f"  Heads pruned    : {pruned}/{total}")
        print(f"  Alpha (grad wt) : {spec['alpha']}")
        print(f"  Entropy used    : {spec['entropy_used']}")

    if os.path.exists(summary_path):
        with open(summary_path) as f:
            s = json.load(f)
        print(f"\n  Eval rows       : {s['n']}")
        print(f"  Tokens/sec      : {s['tokens_per_second']:.2f}")
        print(f"  BLEU-1          : {s['bleu1_mean']:.4f}")
        print(f"  Token F1        : {s['f1_mean']:.4f}")
        print(f"  ROUGE-L         : {s['rouge_l_mean']:.4f}")
        print(f"  YAML valid      : {s['yaml_valid_mean']*100:.1f}%")
        print(f"  Playbook struct : {s['play_structure_mean']:.4f}")
        print(f"  Task blocks     : {s['task_blocks_mean']:.4f}")
        print(f"  FQCN compliance : {s['fqcn_compliance_mean']:.4f}")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",            required=True)
    ap.add_argument("--calib_jsonl",      required=True,  help="Calibration data for pruning")
    ap.add_argument("--eval_jsonl",       required=True,  help="Evaluation data")
    ap.add_argument("--out_dir",          required=True,  help="Root output directory")
    ap.add_argument("--head_prune_ratio", type=float, default=0.30)
    ap.add_argument("--alpha",            type=float, default=0.70)
    ap.add_argument("--max_samples",      type=int,   default=256)
    ap.add_argument("--max_new_tokens",   type=int,   default=512)
    ap.add_argument("--torch_dtype",      default="bf16", choices=["bf16","fp16","fp32"])
    ap.add_argument("--device_map",       default=None)
    ap.add_argument("--skip_prune",       action="store_true", help="Skip pruning, only run eval")
    ap.add_argument("--skip_eval",        action="store_true", help="Skip eval, only run pruning")
    args = ap.parse_args()

    prune_out = os.path.join(args.out_dir, "pruned_model")
    eval_out  = os.path.join(args.out_dir, "eval_results")
    os.makedirs(prune_out, exist_ok=True)
    os.makedirs(eval_out,  exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"\n  Pruning Pipeline  [{timestamp}]")
    print(f"  Model   : {args.model}")
    print(f"  Ratio   : {args.head_prune_ratio*100:.0f}%")
    print(f"  Calib   : {args.calib_jsonl}")
    print(f"  Eval    : {args.eval_jsonl}")
    print(f"  Output  : {args.out_dir}")

    # Step 1 — Prune
    if not args.skip_prune:
        prune_cmd = [
            sys.executable, os.path.join(_SRC, "prune.py"),
            "--model",            args.model,
            "--eval_jsonl",       args.calib_jsonl,
            "--out_dir",          prune_out,
            "--head_prune_ratio", str(args.head_prune_ratio),
            "--alpha",            str(args.alpha),
            "--max_samples",      str(args.max_samples),
            "--torch_dtype",      args.torch_dtype,
            "--attn_implementation", "eager",
        ]
        if args.device_map:
            prune_cmd += ["--device_map", args.device_map]

        rc = run(prune_cmd, "Step 1 — Attention Head Pruning")
        if rc != 0:
            sys.exit(rc)

    # Step 2 — Eval
    if not args.skip_eval:
        eval_cmd = [
            sys.executable, os.path.join(_SRC, "eval.py"),
            "--model_dir",      prune_out,
            "--eval_jsonl",     args.eval_jsonl,
            "--out_dir",        eval_out,
            "--max_new_tokens", str(args.max_new_tokens),
            "--torch_dtype",    args.torch_dtype,
        ]
        rc = run(eval_cmd, "Step 2 — Evaluation")
        if rc != 0:
            sys.exit(rc)

    print_summary(prune_out, eval_out)


if __name__ == "__main__":
    main()
