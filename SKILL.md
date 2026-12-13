---
name: gpudyno
description: Predict NVIDIA GPU latency, peak VRAM, OOM risk, Speed-of-Light headroom, cross-GPU cost (B200, H200, H100, A100, L40S), vLLM/SGLang serving SLAs for any HuggingFace model, and cloud GPU health on your CPU before renting hardware. Use whenever editing PyTorch models, writing Triton/CUDA kernels, sizing GPUs for LLMs, or validating rented cloud GPU nodes.
---

# gpudyno

Predict GPU performance on your CPU in ~50 ms before renting cloud GPUs.

## Quick Setup
- **Remote MCP (zero install):** `claude mcp add --transport http gpudyno https://gpudyno.dev/mcp`
- **Local MCP (workspace file access):** `claude mcp add gpudyno -- uvx gpudyno mcp`
- **CLI (zero install):** `uvx gpudyno dryrun model.py`
- **Full CLI with CPU PyTorch:** `pip install --index-url https://download.pytorch.org/whl/cpu torch && pip install gpudyno`

## Core Workflows

### 1. Pre-Flight Check Before Renting a GPU
Run on any PyTorch model (even without `get_inputs()`):
```bash
gpudyno dryrun model.py --shape 4,512,4096 --backward --gpu h200
```
Or wrap an unmodified training script with zero code edits:
```bash
gpudyno wrap --gpu h200 -- python train.py
```
MCP equivalent: `dryrun_script` (pass `code` over remote HTTP, or `file_path` locally).

### 2. Speed-of-Light (SOL) Stop-Optimizing Oracle
Before spending tokens optimizing a model or kernel:
```bash
gpudyno sol model.py --gpu h200
```
MCP equivalent: `sol_headroom`. If `stop_optimizing` is `true`, stop tuning and report to the user.

### 3. Diff Two Variants With 6% Noise-Floor Abstention
```bash
gpudyno diff before.py after.py --max-latency-regression 6.0 --fail-on-oom
```
MCP equivalent: `diff_variants`. If `verdict == "ABSTAIN"`, treat the delta as inside hardware jitter and do not claim a speedup without a paired real-GPU run.

### 4. Cross-GPU Cost & Latency Pareto Advisor
Compare your workload across all 5 bare-metal calibrated GPUs (`B200`, `H200`, `H100`, `A100`, `L40S`):
```bash
gpudyno advise model.py --optimize cost
```
MCP equivalent: `advise_workload`.

### 5. Size or Simulate Serving SLAs for Any HuggingFace Model
Fetches only the ~2 KB `config.json` (zero weights downloaded):
```bash
gpudyno size --model Qwen/Qwen2.5-72B-Instruct --dtype fp8 --users 8
gpudyno serve --model meta-llama/Llama-3.3-70B-Instruct --gpu h200 --dtype fp8
```
MCP equivalents: `size_workload` and `serve_sla`.

### 6. Certify a Rented Cloud GPU Node (Catch Throttled Lemons)
On the rented GPU machine:
```bash
python3 scripts/verify_gpu.py --soak 60 --out receipt.json
```
Locally on CPU:
```bash
gpudyno certify receipt.json --fail-on-lemon
gpudyno compare receipt.json
```
MCP equivalent: `certify_receipt`.

## Boundaries
- Pure roofline physics cannot distinguish two custom CUDA kernels with identical tensor shapes and FLOPs/bytes; use `gpudyno rank` / `analyze_kernel` with `ptxas -v` logs or real GPU profiling.
- Read full agent setup details at https://gpudyno.dev/AGENTS.md or https://gpudyno.dev/docs/.
