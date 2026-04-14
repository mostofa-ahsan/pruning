#!/usr/bin/env python3
"""
Ansible-focused Attention-Head Pruning (Importance = Attention Entropy + Gradient Norm)

- Prune heads inside layers (keeps layer topology intact)
- Importance = (1 - attention entropy) combined with gradient-norm over head slices
- Applies pruning by *zeroing* head slices in q/k/v projections (rows) + o projection (cols)
- Saves pruned model + tokenizer + pruning spec JSON

Dataset format expected (your Ansible JSONL):
  - Each line is JSON with keys: prompt, chosen
  - prompt -> question
  - chosen -> reference answer (YAML playbook)
"""

import argparse
import json
import math
import os
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM


def read_jsonl(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if max_samples and len(rows) >= max_samples:
                break
    return rows


def build_prompt_answer_text(row: Dict[str, Any]) -> Tuple[str, str]:
    prompt = row.get("prompt", "") or row.get("question", "")
    answer = row.get("chosen", "") or row.get("answer", "")
    return prompt, answer


@dataclass
class Batch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor


def collate_masked_prompt(
    batch_rows: List[Dict[str, Any]],
    tokenizer,
    max_prompt_len: int,
    max_answer_len: int,
) -> Dict[str, torch.Tensor]:
    prompts, answers = [], []
    for r in batch_rows:
        p, a = build_prompt_answer_text(r)
        prompts.append(p)
        answers.append(a)

    # Prompt: keep special tokens
    p_enc = tokenizer(
        prompts,
        truncation=True,
        max_length=max_prompt_len,
        padding=False,
        add_special_tokens=True,
    )
    # Answer: do NOT add special tokens; we'll just append
    a_enc = tokenizer(
        answers,
        truncation=True,
        max_length=max_answer_len,
        padding=False,
        add_special_tokens=False,
    )

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    input_ids_list = []
    labels_list = []
    attn_list = []

    for p_ids, a_ids in zip(p_enc["input_ids"], a_enc["input_ids"]):
        ids = list(p_ids) + list(a_ids)
        labs = [-100] * len(p_ids) + list(a_ids)

        # Ensure eos at end for both ids and labels (keeps shift alignment stable)
        if len(ids) == 0 or ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
        if len(labs) == 0 or (labs[-1] != tokenizer.eos_token_id):
            labs.append(tokenizer.eos_token_id)

        # Final guard: equal lengths
        if len(ids) != len(labs):
            m = min(len(ids), len(labs))
            ids = ids[:m]
            labs = labs[:m]

        input_ids_list.append(ids)
        labels_list.append(labs)
        attn_list.append([1] * len(ids))

    max_len = max(len(x) for x in input_ids_list)
    input_ids, labels, attn = [], [], []
    for ids, labs, am in zip(input_ids_list, labels_list, attn_list):
        pad_n = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad_n)
        labels.append(labs + [-100] * pad_n)
        attn.append(am + [0] * pad_n)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@dataclass
class AttnBlock:
    layer_idx: int
    module: torch.nn.Module
    q_proj: torch.nn.Linear
    k_proj: torch.nn.Linear
    v_proj: torch.nn.Linear
    o_proj: torch.nn.Linear


def find_attention_blocks(model) -> Tuple[List[AttnBlock], int, int, int]:
    cfg = model.config
    num_heads = getattr(cfg, "num_attention_heads", None) or getattr(cfg, "num_heads", None)
    hidden = getattr(cfg, "hidden_size", None) or getattr(cfg, "d_model", None)
    if num_heads is None or hidden is None:
        raise ValueError(f"Could not infer num_heads/hidden_size from config. Got num_heads={num_heads}, hidden={hidden}")

    blocks: List[AttnBlock] = []
    for name, mod in model.named_modules():
        if not all(hasattr(mod, x) for x in ("q_proj", "k_proj", "v_proj", "o_proj")):
            continue
        q, k, v, o = mod.q_proj, mod.k_proj, mod.v_proj, mod.o_proj
        if not all(isinstance(x, torch.nn.Linear) for x in (q, k, v, o)):
            continue

        layer_idx = None
        for pat in [r"\.layers\.(\d+)\.", r"\.h\.(\d+)\.", r"\.blocks\.(\d+)\."]:
            m = re.search(pat, name)
            if m:
                layer_idx = int(m.group(1))
                break
        if layer_idx is None:
            layer_idx = len(blocks)

        blocks.append(AttnBlock(layer_idx=layer_idx, module=mod, q_proj=q, k_proj=k, v_proj=v, o_proj=o))

    blocks = sorted(blocks, key=lambda b: b.layer_idx)
    for i, b in enumerate(blocks):
        b.layer_idx = i

    if len(blocks) == 0:
        raise ValueError("No attention blocks found with q_proj/k_proj/v_proj/o_proj.")

    head_dim = hidden // int(num_heads)
    return blocks, len(blocks), int(num_heads), int(head_dim)


def compute_attention_entropy_importance(
    model,
    dataloader: DataLoader,
    device: torch.device,
    n_layers: int,
    n_heads: int,
    max_batches: int,
    use_bf16: bool,
) -> Tuple[Dict[Tuple[int, int], float], bool]:
    model.eval()
    ent_sum = torch.zeros((n_layers, n_heads), dtype=torch.float64, device='cpu')
    ent_cnt = 0
    used = True

    for bi, batch in enumerate(dataloader):
        if bi >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad():
            try:
                ctx = torch.cuda.amp.autocast(dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.no_grad()
                out = model(**batch, output_attentions=True, use_cache=False)
            except TypeError:
                used = False
                break

            atts = getattr(out, "attentions", None)
            if atts is None or len(atts) != n_layers:
                used = False
                break

            for li, att in enumerate(atts):
                if att is None:
                    used = False
                    break
                p = torch.clamp(att.detach().to(torch.float64), min=1e-12)  # (b, h, q, k)
                k = p.shape[-1]
                ent = -(p * torch.log(p)).sum(dim=-1)  # (b, h, q)
                ent_norm = ent / max(math.log(k), 1e-9)
                ent_h = ent_norm.mean(dim=(0, 2))  # (h,)
                if ent_h.numel() != n_heads:
                    used = False
                    break
                ent_sum[li] += ent_h.detach().to('cpu', dtype=torch.float64)

            if not used:
                break
            ent_cnt += 1

    if (not used) or ent_cnt == 0:
        return {}, False

    ent_avg = ent_sum / ent_cnt  # 0..~1
    imp = 1.0 - ent_avg  # lower entropy => higher importance

    out_imp: Dict[Tuple[int, int], float] = {}
    for li in range(n_layers):
        for hi in range(n_heads):
            out_imp[(li, hi)] = float(imp[li, hi].clamp(0.0, 1.0).item())
    return out_imp, True


def compute_gradient_norm_importance(
    model,
    blocks: List[AttnBlock],
    dataloader: DataLoader,
    device: torch.device,
    n_layers: int,
    n_heads: int,
    head_dim: int,
    max_batches: int,
    use_bf16: bool,
) -> Dict[Tuple[int, int], float]:
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)

    gsum = torch.zeros((n_layers, n_heads), dtype=torch.float64, device='cpu')
    gcnt = 0

    opt = torch.optim.SGD(model.parameters(), lr=0.0)

    for bi, batch in enumerate(dataloader):
        if bi >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}

        opt.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16) if (use_bf16 and device.type == "cuda") else torch.autocast("cpu"):
            out = model(**batch, use_cache=False)
            loss = out.loss

        loss.backward()

        for li, blk in enumerate(blocks):
            qg = blk.q_proj.weight.grad
            kg = blk.k_proj.weight.grad
            vg = blk.v_proj.weight.grad
            og = blk.o_proj.weight.grad
            if qg is None or kg is None or vg is None or og is None:
                continue

            for hi in range(n_heads):
                s = hi * head_dim
                e = (hi + 1) * head_dim
                # NOTE: grads may live on different devices with device_map='auto'.
                # Always bring norms back to CPU scalars before accumulating.
                qn = float(qg[s:e, :].detach().float().norm().cpu().item())
                kn = float(kg[s:e, :].detach().float().norm().cpu().item())
                vn = float(vg[s:e, :].detach().float().norm().cpu().item())
                on = float(og[:, s:e].detach().float().norm().cpu().item())
                gsum[li, hi] += (qn + kn + vn + on)
                s = hi * head_dim
                e = (hi + 1) * head_dim

        gcnt += 1

    if gcnt == 0:
        raise RuntimeError("No gradient batches processed.")

    gavg = gsum / gcnt
    gmin = float(gavg.min().item())
    gmax = float(gavg.max().item())
    denom = max(gmax - gmin, 1e-12)

    out_imp: Dict[Tuple[int, int], float] = {}
    for li in range(n_layers):
        for hi in range(n_heads):
            out_imp[(li, hi)] = float((gavg[li, hi].item() - gmin) / denom)

    model.eval()
    return out_imp


def combine_importance(
    grad_imp: Dict[Tuple[int, int], float],
    ent_imp: Dict[Tuple[int, int], float],
    alpha: float,
    entropy_used: bool,
) -> Dict[Tuple[int, int], float]:
    keys = set(grad_imp.keys()) | set(ent_imp.keys())
    out = {}
    if (not entropy_used) or (len(ent_imp) == 0):
        for k in keys:
            out[k] = float(grad_imp.get(k, 0.0))
        return out

    for k in keys:
        g = float(grad_imp.get(k, 0.0))
        e = float(ent_imp.get(k, 0.0))
        out[k] = float(alpha * g + (1.0 - alpha) * e)
    return out


def select_heads_to_prune(
    importance: Dict[Tuple[int, int], float],
    n_layers: int,
    n_heads: int,
    ratio: float,
) -> Dict[int, List[int]]:
    pairs = []
    for li in range(n_layers):
        for hi in range(n_heads):
            pairs.append(((li, hi), float(importance.get((li, hi), 0.0))))
    pairs.sort(key=lambda x: x[1])  # prune lowest

    total = len(pairs)
    k = int(round(total * ratio))
    k = max(0, min(k, total))

    prune_map = {li: [] for li in range(n_layers)}
    for (li, hi), _ in pairs[:k]:
        prune_map[li].append(hi)
    for li in prune_map:
        prune_map[li] = sorted(prune_map[li])
    return prune_map


def zero_head_slices(blk: AttnBlock, head_idx: int, head_dim: int):
    s = head_idx * head_dim
    e = (head_idx + 1) * head_dim
    with torch.no_grad():
        blk.q_proj.weight[s:e, :].zero_()
        blk.k_proj.weight[s:e, :].zero_()
        blk.v_proj.weight[s:e, :].zero_()
        if blk.q_proj.bias is not None:
            blk.q_proj.bias[s:e].zero_()
        if blk.k_proj.bias is not None:
            blk.k_proj.bias[s:e].zero_()
        if blk.v_proj.bias is not None:
            blk.v_proj.bias[s:e].zero_()
        blk.o_proj.weight[:, s:e].zero_()


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--eval_jsonl", required=True)
    ap.add_argument("--out_dir", default="./head_prune_outputs")
    ap.add_argument("--device_map", default=None, help="Use 'auto' to shard across visible GPUs")
    ap.add_argument("--torch_dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--attn_implementation", default="eager", choices=["eager","sdpa","flash_attention_2"],
                    help="Attention backend. Use eager to allow output_attentions/head_mask.")
    ap.add_argument("--max_samples", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--max_prompt_length", type=int, default=768)
    ap.add_argument("--max_answer_length", type=int, default=256)
    ap.add_argument("--head_prune_ratio", type=float, default=0.30)
    ap.add_argument("--alpha", type=float, default=0.7, help="Weight for grad-norm in combined score")
    ap.add_argument("--entropy_batches", type=int, default=32)
    ap.add_argument("--grad_batches", type=int, default=16)
    ap.add_argument("--seed", type=int, default=7)
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    dtype = dtype_map[args.torch_dtype]

    print(f"[CFG] model={args.model}")
    print(f"[CFG] eval_jsonl={args.eval_jsonl}")
    print(f"[CFG] out_dir={args.out_dir}")
    print(f"[CFG] prune_ratio={args.head_prune_ratio} alpha={args.alpha}")
    print(f"[CFG] device_map={args.device_map} torch_dtype={args.torch_dtype}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map=args.device_map if args.device_map else None,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
        attn_implementation=args.attn_implementation,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.device_map:
        model.to(device)

    blocks, n_layers, n_heads, head_dim = find_attention_blocks(model)
    hidden = getattr(model.config, "hidden_size", None) or getattr(model.config, "d_model", None)
    print(f"[INFO] n_layers={n_layers} n_heads={n_heads} hidden={hidden} head_dim={head_dim}")

    rows = read_jsonl(args.eval_jsonl, max_samples=args.max_samples)
    if len(rows) == 0:
        raise ValueError("No rows loaded from eval_jsonl.")

    def _collate(brows):
        return collate_masked_prompt(brows, tokenizer, args.max_prompt_length, args.max_answer_length)

    dl = DataLoader(rows, batch_size=args.batch_size, shuffle=False, collate_fn=_collate)

    ent_imp, ent_used = compute_attention_entropy_importance(
        model=model,
        dataloader=dl,
        device=device,
        n_layers=n_layers,
        n_heads=n_heads,
        max_batches=args.entropy_batches,
        use_bf16=(args.torch_dtype == "bf16"),
    )
    print(f"[SCORE] entropy_used={ent_used} entries={len(ent_imp)}")

    grad_imp = compute_gradient_norm_importance(
        model=model,
        blocks=blocks,
        dataloader=dl,
        device=device,
        n_layers=n_layers,
        n_heads=n_heads,
        head_dim=head_dim,
        max_batches=args.grad_batches,
        use_bf16=(args.torch_dtype == "bf16"),
    )
    print(f"[SCORE] grad_entries={len(grad_imp)}")

    importance = combine_importance(grad_imp, ent_imp, args.alpha, ent_used)
    prune_map = select_heads_to_prune(importance, n_layers, n_heads, args.head_prune_ratio)

    total_pruned = sum(len(v) for v in prune_map.values())
    total_heads = n_layers * n_heads
    print(f"[PRUNE] pruned_heads={total_pruned}/{total_heads} (~{100*total_pruned/total_heads:.2f}%)")

    # Apply pruning
    for li, heads in prune_map.items():
        blk = blocks[li]
        for hi in heads:
            zero_head_slices(blk, hi, head_dim)

    # Save spec + model
    spec = {
        "model": args.model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "head_dim": head_dim,
        "head_prune_ratio": args.head_prune_ratio,
        "alpha": args.alpha,
        "entropy_used": bool(ent_used),
        "prune_map": prune_map,
    }
    with open(os.path.join(args.out_dir, "head_prune_spec.json"), "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)

    model.save_pretrained(args.out_dir, safe_serialization=True)
    tokenizer.save_pretrained(args.out_dir)

    print(f"[SAVE] wrote: {args.out_dir}/head_prune_spec.json")
    print(f"[SAVE] wrote pruned model+tokenizer to: {args.out_dir}")
    print("[DONE]")


if __name__ == "__main__":
    main()