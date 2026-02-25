# Agentic LLM Evaluation Harness (Confidence–Robustness Regression)

Prototype evaluation harness for measuring confidence-signal drift and robustness under meaning-preserving perturbations.
Designed to support SDLC-style agent evaluation with reproducible runs, structured outputs, and regression-friendly metrics.

## Purpose
This repo provides a minimal, reproducible pipeline to:
- run controlled prompt perturbations that preserve task meaning,
- probe model confidence signals at a fixed decision point,
- export structured results for benchmarking, ablations, and regression tracking.

Current target task: GSM8K (math word problems). Current perturbation: entity/name swaps (numeric-invariant).

## What it runs
- Model: `mistralai/Mistral-7B-Instruct-v0.2`
- Inference setup: 4-bit NF4 quantization (bitsandbytes) + HuggingFace Transformers/Accelerate
- Workload: sample `N` items from GSM8K test split
- Perturbation: meaning-preserving rewrite with numeric invariance checks

## Metrics (regression-friendly)
Computed at a fixed probe point (end of prompt, before generation):
- **Entropy** of next-token distribution
- **Top1–Top2 margin** (confidence gap)
- **Jensen–Shannon divergence (JSD)** between original vs perturbed logits

Operational flags:
- `pert_fail`: perturbation fell back to no-change (no valid rewrite found)
- `extract_fail`: generation output did not match required format (disabled in probe-only mode)

## Modes
- **Probe-only mode (default):** skips generation for fast iteration and stable metric collection.
- **Generation mode (optional):** enable generation to compute accuracy/flip-rate under perturbations.

## Outputs
- `baseline_results.jsonl` (one JSON object per example; easy to aggregate in Python/Spark)
- `baseline_probe.log` (structured run logs)

These outputs are intended for:
- benchmark dashboards,
- ablation studies (prompt/policy variants),
- regression checks across model/version/config changes.

## How to run
### Option A: Google Colab
Run all cells. (Optional) set `HF_TOKEN` in Colab secrets if gated download is required.

### Option B: Local (GPU recommended)
```bash
pip install -U bitsandbytes accelerate torch transformers datasets numpy
python baseline_probe.py
## Configuration knobs
Edit constants at the top of the script:
- `MODEL_ID`, `SEED`, `N`, `MAX_NEW_TOKENS`
- `_OPS` for perturbation operators (kept conservative to preserve meaning)
- `max_length` for prompt truncation

## Repo hygiene / privacy
- Do not commit tokens, secrets, or credentials.
- Output artifacts are gitignored by default (`*.log`, `*.jsonl`).

## Status
Work-in-progress prototype. Next steps:
- Enable generation mode + correctness scoring (flip-rate / accuracy delta)
- Add SDLC-style tasks (bug-fix, test-gen) under a unified runner interface
- Extend probing to internal representations (layer-wise activations) for deeper diagnosis

## .gitignore
```gitignore
*.log
*.jsonl
__pycache__/
.ipynb_checkpoints/
.env
