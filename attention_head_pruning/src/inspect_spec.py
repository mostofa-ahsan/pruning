#!/usr/bin/env python3
"""
inspect_spec.py
----------------
Reads a head_prune_spec.json and prints a human-readable breakdown
of which heads were pruned per layer, with per-layer statistics.

Usage:
  python src/inspect_spec.py --spec data/output/run_01/pruned_model/head_prune_spec.json
  python src/inspect_spec.py --spec data/output/run_01/pruned_model/head_prune_spec.json --heatmap
"""

import argparse
import json
import os


def bar(n: int, total: int, width: int = 30) -> str:
    filled = int(round(n / max(total, 1) * width))
    return "█" * filled + "░" * (width - filled)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec",    required=True, help="Path to head_prune_spec.json")
    ap.add_argument("--heatmap", action="store_true", help="Print ASCII heatmap of pruned heads")
    args = ap.parse_args()

    if not os.path.exists(args.spec):
        raise FileNotFoundError(f"Spec not found: {args.spec}")

    with open(args.spec) as f:
        spec = json.load(f)

    n_layers  = spec["n_layers"]
    n_heads   = spec["n_heads"]
    ratio     = spec["head_prune_ratio"]
    alpha     = spec["alpha"]
    prune_map = {int(k): v for k, v in spec["prune_map"].items()}

    total_heads  = n_layers * n_heads
    total_pruned = sum(len(v) for v in prune_map.values())

    print(f"\n{'='*60}")
    print(f"  Head Pruning Spec Inspector")
    print(f"{'='*60}")
    print(f"  Model          : {spec.get('model', 'unknown')}")
    print(f"  Layers         : {n_layers}")
    print(f"  Heads/layer    : {n_heads}")
    print(f"  Head dim       : {spec.get('head_dim', 'unknown')}")
    print(f"  Prune ratio    : {ratio*100:.0f}%")
    print(f"  Alpha (grad wt): {alpha}")
    print(f"  Entropy used   : {spec.get('entropy_used', 'unknown')}")
    print(f"  Total pruned   : {total_pruned}/{total_heads}  ({100*total_pruned/total_heads:.1f}%)")

    print(f"\n── Per-Layer Breakdown {'─'*37}")
    print(f"  {'Layer':>5}  {'Pruned':>6}  {'Bar':<32}  Pruned heads")
    print(f"  {'─'*70}")
    for li in range(n_layers):
        pruned = prune_map.get(li, [])
        b = bar(len(pruned), n_heads)
        heads_str = str(pruned) if pruned else "—"
        print(f"  {li:>5}  {len(pruned):>6}/{n_heads}  {b}  {heads_str}")

    if args.heatmap:
        print(f"\n── Head Heatmap (X = pruned) {'─'*32}")
        head_labels = "".join(f"{h:>2}" for h in range(n_heads))
        print(f"  Layer  {head_labels}")
        print(f"  {'─'*60}")
        for li in range(n_layers):
            pruned = set(prune_map.get(li, []))
            row = "".join(" X" if h in pruned else " ." for h in range(n_heads))
            print(f"  {li:>5}  {row}")

    print()


if __name__ == "__main__":
    main()
