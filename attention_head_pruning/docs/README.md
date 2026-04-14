# Attention Head Pruning — Ansible LLM Compression

## Overview

This module implements **structured attention head pruning** to compress a large language
model (e.g. `unsloth/gpt-oss-20b`) while preserving its ability to generate high-quality
Ansible playbooks.

Pruning uses two complementary importance signals calibrated on your Ansible dataset:
- **Gradient norm** — heads whose weights are most sensitive to Ansible-specific loss
- **Attention entropy** — heads with focused (low-entropy) attention patterns

The least important heads (by combined score) are zeroed out. The architecture shape is
preserved — no layers are removed, only head weight slices are set to zero.

---

## How It Fits in the Bigger Pipeline

```
Base Model (gpt-oss-20b)
        │
        ▼
[DPO Fine-tuning]          ← ansible_dpo_project/
        │
        ▼
DPO-tuned Adapter
        │
        ▼
[Attention Head Pruning]   ← this module
        │
        ▼
Pruned Model (~faster, smaller memory footprint)
        │
        ▼
[Evaluation]               ← measures quality retained after pruning
```

---

## Project Structure

```
pruning/
└── attention_head_pruning/
    ├── src/
    │   ├── prune.py            Core pruning script (importance scoring + head zeroing)
    │   ├── eval.py             Evaluate pruned model on Ansible JSONL
    │   ├── run_pipeline.py     Run prune → eval in a single command
    │   ├── sweep.py            Grid search across pruning ratios / alpha values
    │   ├── inspect_spec.py     Print which heads were pruned, per layer
    │   └── compare_runs.py     Side-by-side comparison of multiple eval runs
    │
    ├── data/
    │   ├── input/              ← Place your JSONL files here (see PLACE_FILES_HERE.txt)
    │   └── output/             ← Auto-populated by scripts
    │
    └── docs/
        └── README.md           This file
```

---

## Quick Start

### 1. Activate environment
```bash
source ~/venv/bin/activate
```

### 2. Place input data
```
data/input/ansible_test_20.jsonl
data/input/ansible_train_80.jsonl
```

### 3. Run the full pipeline (prune + eval)
```bash
cd pruning/attention_head_pruning

CUDA_VISIBLE_DEVICES=1 python src/run_pipeline.py \
    --model           unsloth/gpt-oss-20b \
    --calib_jsonl     data/input/ansible_train_80.jsonl \
    --eval_jsonl      data/input/ansible_test_20.jsonl \
    --out_dir         data/output/run_ratio30
```

### 4. Inspect what was pruned
```bash
python src/inspect_spec.py \
    --spec    data/output/run_ratio30/pruned_model/head_prune_spec.json \
    --heatmap
```

### 5. Compare multiple runs
```bash
python src/compare_runs.py --scan data/output/
```

---

## Scripts Reference

### `prune.py` — Core Pruner

Scores every attention head across all layers using your Ansible data,
then zeroes out the lowest-scoring heads.

```bash
CUDA_VISIBLE_DEVICES=1 python src/prune.py \
    --model           unsloth/gpt-oss-20b \
    --eval_jsonl      data/input/ansible_train_80.jsonl \
    --out_dir         data/output/pruned_model \
    --head_prune_ratio 0.30 \
    --alpha           0.70 \
    --max_samples     256 \
    --torch_dtype     bf16 \
    --attn_implementation eager
```

| Argument | Default | Description |
|---|---|---|
| `--model` | required | HuggingFace model path or name |
| `--eval_jsonl` | required | Calibration JSONL (prompt/chosen) |
| `--out_dir` | `./head_prune_outputs` | Where to save pruned model |
| `--head_prune_ratio` | `0.30` | Fraction of heads to zero out |
| `--alpha` | `0.70` | Weight for grad-norm vs entropy (0=entropy only, 1=grad only) |
| `--max_samples` | `256` | Calibration samples to use |
| `--torch_dtype` | `bf16` | `bf16`, `fp16`, or `fp32` |
| `--attn_implementation` | `eager` | Must be `eager` to enable `output_attentions` |
| `--entropy_batches` | `32` | Batches for entropy scoring pass |
| `--grad_batches` | `16` | Batches for gradient scoring pass |

**Outputs:**
- `head_prune_spec.json` — pruning map (which heads zeroed in which layers)
- `model.safetensors` + tokenizer files — the pruned model ready for inference

---

### `eval.py` — Evaluator

Loads a pruned model and measures quality on your Ansible eval set.

```bash
CUDA_VISIBLE_DEVICES=1 python src/eval.py \
    --model_dir   data/output/run_ratio30/pruned_model \
    --eval_jsonl  data/input/ansible_test_20.jsonl \
    --out_dir     data/output/run_ratio30/eval_results \
    --max_new_tokens 512
```

**Metrics computed:**

| Metric | Description |
|---|---|
| BLEU-1 | Unigram overlap with reference playbook |
| Token F1 | Precision + recall at token level |
| ROUGE-L | Longest common subsequence similarity |
| YAML valid | Whether output parses as valid YAML |
| Playbook structure | Presence of `hosts`, `tasks`, `- name:`, etc. |
| Task blocks | Count of `- name:` task entries |
| Task name overlap | Generated task names matching reference |
| FQCN compliance | Fraction of module calls using fully-qualified names |
| Tokens/sec | Inference throughput |

**Outputs:**
- `detailed.csv` — per-row scores for all metrics
- `summary.json` — mean of each metric across all eval rows

---

### `run_pipeline.py` — Full Pipeline

Runs prune → eval in sequence with a single command.

```bash
CUDA_VISIBLE_DEVICES=1 python src/run_pipeline.py \
    --model           unsloth/gpt-oss-20b \
    --calib_jsonl     data/input/ansible_train_80.jsonl \
    --eval_jsonl      data/input/ansible_test_20.jsonl \
    --out_dir         data/output/run_01 \
    --head_prune_ratio 0.30
```

Flags `--skip_prune` and `--skip_eval` allow running only one step.

---

### `sweep.py` — Ratio Sweep

Runs the full pipeline across a grid of pruning ratios (10%, 20%, 30%, 40%)
and prints a ranked comparison by ROUGE-L.

```bash
CUDA_VISIBLE_DEVICES=1 python src/sweep.py \
    --model        unsloth/gpt-oss-20b \
    --calib_jsonl  data/input/ansible_train_80.jsonl \
    --eval_jsonl   data/input/ansible_test_20.jsonl \
    --out_dir      data/output/sweep_01
```

Edit the `PRUNE_RATIOS` and `ALPHAS` lists at the top of `sweep.py` to change the grid.

---

### `inspect_spec.py` — Pruning Visualizer

```bash
python src/inspect_spec.py \
    --spec    data/output/run_01/pruned_model/head_prune_spec.json \
    --heatmap
```

Prints per-layer bar charts and an ASCII heatmap of pruned vs retained heads.

---

### `compare_runs.py` — Multi-Run Comparison

```bash
# Compare specific runs
python src/compare_runs.py \
    data/output/run_ratio10/eval_results/summary.json \
    data/output/run_ratio30/eval_results/summary.json

# Auto-discover all runs
python src/compare_runs.py --scan data/output/sweep_01
```

---

## Importance Scoring — How It Works

For each attention head `(layer l, head h)`:

```
importance(l,h) = alpha × grad_norm(l,h) + (1 - alpha) × entropy_importance(l,h)
```

Where:
- **grad_norm** = L2 norm of gradients in Q/K/V/O weight slices for that head,
  averaged over calibration batches. High gradient = head is actively used for Ansible tasks.
- **entropy_importance** = `1 - normalized_attention_entropy`. Low entropy (focused
  attention) = head has a clear role = keep it.
- **alpha** (default 0.7) controls the blend. Higher alpha = trust gradients more.

Heads ranked lowest by combined score are zeroed out up to `head_prune_ratio × total_heads`.

---

## Hardware Notes

- Use `CUDA_VISIBLE_DEVICES=1` (or any single free GPU) for pruning
- `--attn_implementation eager` is **required** — Flash Attention 2 does not support `output_attentions=True`
- Pruning a 20B model at bf16 needs ~40GB VRAM; use a single A100-80GB
- For multi-GPU inference after pruning: `--device_map auto`

---

## Key Decisions

| Decision | Reason |
|---|---|
| Zero out heads, not remove them | Preserves architecture shape; compatible with any downstream framework |
| Calibrate on Ansible data | Domain-aligned pruning — heads unimportant for Ansible are pruned |
| Gradient norm + entropy combined | Entropy alone misses heads that are structurally critical; grad norm alone misses unfocused-but-useful heads |
| `eager` attention implementation | Required to access raw attention weights for entropy computation |
| `alpha=0.7` default | Grad norm is more reliable signal; entropy is complementary |

---

## Next Steps After Pruning

1. **Compare ROUGE-L / YAML validity across ratios** — use `compare_runs.py`
2. **Pick acceptable quality threshold** — e.g. accept up to 5% ROUGE-L drop
3. **Re-run DPO fine-tuning on the pruned model** — recover any quality lost from pruning
4. **Serve pruned + fine-tuned model via vLLM** for faster inference
