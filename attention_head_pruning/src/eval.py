#!/usr/bin/env python3
"""Evaluate a *pruned* Granite model (saved via ansible_attention_head_prune_*.py) on Ansible-only eval JSONL.

Input JSONL schema (your ansible_test_20.jsonl):
- prompt  : instruction
- chosen  : reference YAML playbook

Outputs:
- out_dir/detailed.csv
- out_dir/summary.json

Metrics:
- latency + tokens/sec
- BLEU-1 (simple)
- token F1
- ROUGE-L
- YAML validity
- playbook structure heuristics
- task blocks heuristic
- task name overlap
- FQCN compliance ratio in tasks
"""

import argparse
import csv
import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


def _tokenize_ws(s: str) -> List[str]:
    return [t for t in re.split(r"\s+", (s or "").strip()) if t]


def f1_token(pred: str, ref: str) -> float:
    p = _tokenize_ws(pred)
    r = _tokenize_ws(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    from collections import Counter

    cp, cr = Counter(p), Counter(r)
    inter = sum((cp & cr).values())
    precision = inter / max(len(p), 1)
    recall = inter / max(len(r), 1)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def lcs_len(a: List[str], b: List[str]) -> int:
    n, m = len(a), len(b)
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def rouge_l(pred: str, ref: str) -> float:
    p = _tokenize_ws(pred)
    r = _tokenize_ws(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    lcs = lcs_len(p, r)
    prec = lcs / max(len(p), 1)
    rec = lcs / max(len(r), 1)
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def bleu1(pred: str, ref: str) -> float:
    p = _tokenize_ws(pred)
    r = _tokenize_ws(ref)
    if not p and not r:
        return 1.0
    if not p or not r:
        return 0.0
    from collections import Counter

    cp, cr = Counter(p), Counter(r)
    match = sum(min(cp[w], cr.get(w, 0)) for w in cp)
    precision = match / max(len(p), 1)
    bp = 1.0
    if len(p) < len(r):
        bp = torch.exp(torch.tensor(1 - len(r) / max(len(p), 1.0))).item()
    return bp * precision


def yaml_is_valid(text: str) -> bool:
    try:
        import yaml  # type: ignore
    except Exception:
        return False
    try:
        yaml.safe_load(text)
        return True
    except Exception:
        return False


def looks_like_playbook(text: str) -> float:
    t = text or ""
    score = 0.0
    if re.search(r"(?m)^\s*-\s+name\s*:", t):
        score += 0.25
    if re.search(r"(?m)^\s*hosts\s*:", t) or re.search(r"(?m)^\s*-\s+hosts\s*:", t):
        score += 0.25
    if re.search(r"(?m)^\s*tasks\s*:", t):
        score += 0.25
    if re.search(r"(?m)^\s*gather_facts\s*:", t):
        score += 0.15
    if re.search(r"(?m)^\s*vars\s*:", t):
        score += 0.10
    return min(score, 1.0)


def task_blocks_present(text: str) -> float:
    t = text or ""
    n = len(re.findall(r"(?m)^\s*-\s+name\s*:", t))
    if n == 0:
        return 0.0
    if n == 1:
        return 0.5
    if n < 4:
        return 0.8
    return 1.0


def task_name_overlap(pred: str, ref: str) -> float:
    def extract_names(s: str) -> List[str]:
        return [m.group(1).strip().lower() for m in re.finditer(r"(?m)^\s*-\s+name\s*:\s*(.+)$", s or "")]

    pn = set(extract_names(pred))
    rn = set(extract_names(ref))
    if not pn and not rn:
        return 1.0
    if not pn or not rn:
        return 0.0
    return len(pn & rn) / max(len(rn), 1)


def fqcn_compliance(pred: str) -> float:
    t = pred or ""
    common_keys = {
        "name",
        "hosts",
        "gather_facts",
        "vars",
        "tasks",
        "register",
        "when",
        "tags",
        "delegate_to",
        "connection",
        "run_once",
        "become",
        "become_user",
        "block",
        "rescue",
        "always",
        "state",
        "with_items",
        "loop",
    }
    module_lines = []
    for m in re.finditer(r"(?m)^\s{4,}([A-Za-z0-9_][A-Za-z0-9_\.\-]*)\s*:\s*$", t):
        key = m.group(1)
        if key in common_keys:
            continue
        module_lines.append(key)
    if not module_lines:
        return 0.0
    fqcn_ok = sum(1 for k in module_lines if ("." in k and " " not in k))
    return fqcn_ok / max(len(module_lines), 1)


def load_rows(jsonl_path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


@dataclass
class GenResult:
    pred: str
    latency_s: float
    gen_tokens: int


def generate_one(model, tokenizer, prompt: str, device: torch.device, max_length: int, max_new_tokens: int, use_bf16: bool) -> GenResult:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
    enc = {k: v.to(device) for k, v in enc.items()}
    t0 = time.time()
    with torch.no_grad():
        if device.type == "cuda" and use_bf16:
            ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16)
        else:
            ctx = torch.autocast("cpu")
        with ctx:
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=1.0,
                top_p=1.0,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
    t1 = time.time()
    gen = out[0][enc["input_ids"].shape[1] :]
    pred = tokenizer.decode(gen, skip_special_tokens=True)
    return GenResult(pred=pred, latency_s=(t1 - t0), gen_tokens=int(gen.numel()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True, help="Path to pruned model directory (out_dir from head pruning script)")
    ap.add_argument("--eval_jsonl", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--max_length", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--max_rows", type=int, default=0, help="0 = all")
    ap.add_argument("--torch_dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[CFG] model_dir={args.model_dir}")
    print(f"[CFG] eval_jsonl={args.eval_jsonl}")
    print(f"[CFG] out_dir={args.out_dir}")

    dtype = torch.bfloat16 if args.torch_dtype == "bf16" else (torch.float16 if args.torch_dtype == "fp16" else torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dtype == torch.bfloat16

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=dtype, device_map=None).to(device)
    model.eval()

    rows = load_rows(args.eval_jsonl)
    if args.max_rows and args.max_rows > 0:
        rows = rows[: args.max_rows]
    print(f"[DATA] rows={len(rows)}")

    detailed_path = os.path.join(args.out_dir, "detailed.csv")
    summary_path = os.path.join(args.out_dir, "summary.json")

    latencies: List[float] = []
    gen_tokens: List[int] = []
    bleu_vals: List[float] = []
    f1_vals: List[float] = []
    rouge_vals: List[float] = []
    yaml_vals: List[float] = []
    play_vals: List[float] = []
    task_vals: List[float] = []
    name_overlap_vals: List[float] = []
    fqcn_vals: List[float] = []

    with open(detailed_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "idx",
                "latency_s",
                "gen_tokens",
                "bleu1",
                "f1",
                "rouge_l",
                "yaml_valid",
                "play_structure",
                "task_blocks",
                "task_name_overlap",
                "fqcn_compliance",
            ]
        )

        for i, r in enumerate(rows):
            prompt = r.get("prompt") or r.get("question") or ""
            ref = r.get("chosen") or r.get("answer") or ""
            if not prompt:
                continue

            res = generate_one(model, tokenizer, prompt, device, args.max_length, args.max_new_tokens, use_bf16)
            pred = res.pred

            latencies.append(res.latency_s)
            gen_tokens.append(res.gen_tokens)

            b = bleu1(pred, ref)
            f1 = f1_token(pred, ref)
            rl = rouge_l(pred, ref)

            yv = 1.0 if yaml_is_valid(pred) else 0.0
            ps = looks_like_playbook(pred)
            tb = task_blocks_present(pred)
            tno = task_name_overlap(pred, ref)
            fq = fqcn_compliance(pred)

            bleu_vals.append(b)
            f1_vals.append(f1)
            rouge_vals.append(rl)
            yaml_vals.append(yv)
            play_vals.append(ps)
            task_vals.append(tb)
            name_overlap_vals.append(tno)
            fqcn_vals.append(fq)

            w.writerow(
                [
                    i,
                    f"{res.latency_s:.4f}",
                    res.gen_tokens,
                    f"{b:.6f}",
                    f"{f1:.6f}",
                    f"{rl:.6f}",
                    f"{yv:.0f}",
                    f"{ps:.6f}",
                    f"{tb:.6f}",
                    f"{tno:.6f}",
                    f"{fq:.6f}",
                ]
            )

            if (i + 1) % 50 == 0:
                avg_lat = sum(latencies) / len(latencies)
                tps = (sum(gen_tokens) / max(sum(latencies), 1e-9))
                print(f"[PROG] {i+1}/{len(rows)} avg_lat={avg_lat:.2f}s tok/s={tps:.2f}")

    def mean(xs: List[float]) -> float:
        return float(sum(xs) / max(len(xs), 1))

    total_time = sum(latencies)
    tps = float(sum(gen_tokens) / max(total_time, 1e-9))

    summary = {
        "n": len(latencies),
        "avg_latency_s": mean(latencies),
        "tokens_per_second": tps,
        "bleu1_mean": mean(bleu_vals),
        "f1_mean": mean(f1_vals),
        "rouge_l_mean": mean(rouge_vals),
        "yaml_valid_mean": mean(yaml_vals),
        "play_structure_mean": mean(play_vals),
        "task_blocks_mean": mean(task_vals),
        "task_name_overlap_mean": mean(name_overlap_vals),
        "fqcn_compliance_mean": mean(fqcn_vals),
        "model_dir": args.model_dir,
        "eval_jsonl": args.eval_jsonl,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== SUMMARY (Pruned model | Ansible-only) ===")
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"{k:28s}: {v:.6f}")
        else:
            print(f"{k:28s}: {v}")
    print(f"\nSaved: {detailed_path}")
    print(f"Saved: {summary_path}")


if __name__ == "__main__":
    main()
