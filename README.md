# pruning

**Structured attention head pruning for Ansible-specialized LLMs — compress a 20B model while retaining Ansible playbook generation quality.**

## Modules

| Module | Description |
|---|---|
| `attention_head_pruning/` | Score, zero, and evaluate attention heads using Ansible calibration data |

## Quick Start

```bash
cd attention_head_pruning
CUDA_VISIBLE_DEVICES=1 python src/run_pipeline.py \
    --model          unsloth/gpt-oss-20b \
    --calib_jsonl    data/input/ansible_train_80.jsonl \
    --eval_jsonl     data/input/ansible_test_20.jsonl \
    --out_dir        data/output/run_ratio30
```

See `attention_head_pruning/docs/README.md` for full documentation.
