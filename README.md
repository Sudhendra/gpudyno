# gpudyno

**NVIDIA H200 SXM GPU Simulator, CPU Pre-Flight CLI, and Bare-Metal Hardware Certifier.**

> Proprietary / Private repository. Starting with NVIDIA H200 SXM (Hopper `sm_90a`), designed to expand to additional commercial GPUs based on calibration results.

## Capabilities

- **Zero-GPU CPU Dry-Run (`gpudyno dryrun`)**: Traces real PyTorch models on CPU via `FakeTensorMode` (zero GPU, zero weight RAM) to catch shape/dtype crashes in `<50 ms`, report VRAM breakdowns (weights, inputs, peak activations, optional `--backward` AdamW states), detect unfused elementwise chains, and estimate H200 latency with 95% confidence bounds.
- **Offline A/B Pruning (`gpudyno diff`)**: Compares two candidate models/kernels on CPU against the 6% H200 hardware noise floor (pruning clear regressions offline and abstaining on close deltas).
- **Workload Sizing & Cost Advisor (`gpudyno size`)**: Compares H200, H100, A100, and L40S on VRAM fit, tokens/sec, TTFT, and `$/1M tokens`, with 1-page Markdown report export.
- **Bare-Metal Hardware Certifier (`gpudyno verify-script` / `gpudyno compare`)**: Generates a standalone 45-second script (`scripts/verify_h200.py`) with 20 Hz `pynvml` telemetry and streaming HBM3e probes to grade supplied H200 nodes (`A / B / LEMON`) and score simulator accuracy against real silicon.
- **Honest Calibration Audit (`gpudyno audit`)**: Separates cross-shape physics ordering from same-shape custom kernel gaps and uncalibrated MoE benchmarks.

## Quickstart

```bash
# Install editable (with optional PyTorch for FakeTensor CPU tracing)
pip install -e .

# 1. Pre-flight GPU sizing report
PYTHONPATH=src python3 -m gpudyno size --model llama-3-70b --dtype fp8 --users 8 --context 8192 --hours 4

# 2. Catch shape bugs on CPU (<50 ms, $0)
PYTHONPATH=src python3 -m gpudyno dryrun examples/sample_buggy_block.py

# 3. Diff unfused vs. fused Transformer blocks on CPU
PYTHONPATH=src python3 -m gpudyno diff examples/sample_unfused_block.py examples/sample_transformer_block.py

# 4. Compare predictions against real bare-metal RunPod H200 SXM receipt
PYTHONPATH=src python3 -m gpudyno compare data/real_h200_runpod.json
```

## Live Bare-Metal Validation (`data/real_h200_runpod.json`)

Validated blind on a live RunPod NVIDIA H200 SXM (`GPU-44315d06`, Grade A, 1980 MHz, 700 W TDP):
- **Held-out Llama-3 8B Transformer Block (Fused):** Predicted `1,370.9 us` vs. Real `1,382.9 us` (**`-0.9%`**)
- **Held-out Llama-3 8B Transformer Block (Unfused):** Predicted `1,520.1 us` vs. Real `1,558.5 us` (**`-2.5%`**)
- **Overall (13 workloads):** `5.03%` MAPE, `3.74%` median error, `84.6%` 95%-CI coverage, `Kendall tau = 0.974`.
