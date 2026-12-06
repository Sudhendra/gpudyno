# Speed-of-Light (SOL) Headroom & Diff Engine

Unguided kernel and model optimization wastes significant engineering time and AI-agent tokens chasing single-digit speedups on operators that are already near physical silicon limits.

`gpudyno` solves this with two complementary primitives: **SOL Headroom (`gpudyno sol`)** and **Noise-Aware Diffing (`gpudyno diff`)**.

---

## Speed-of-Light (SOL) Headroom

Every operator traced by `gpudyno` has two timings:

- **`sol_us` (Physical Ceiling):** The theoretical minimum time bounded by H200 SXM sustained Tensor Core throughput (755 TFLOP/s BF16, 1510 TFLOP/s FP8 at 700W) and the empirical size-matched cold HBM3e bandwidth curve (up to 4.61 TB/s).
- **`predicted_us` (Calibrated Prediction):** Realistic H200 execution time accounting for wave quantization, L2 residency, launch/graph overhead, and power/clock derating.

The ratio `sol_us / predicted_us` gives `overall_sol_pct`, while `predicted_us - sol_us` gives `max_recoverable_us`.

### How `stop_optimizing` Works

`gpudyno sol` sets `stop_optimizing = true` and `optimization_priority = "STOP"` when both conditions hold:

1. `overall_sol_pct >= stop_threshold_pct` (default `85.0%`), AND
2. Recoverable fusion savings from unfused elementwise chains are under `5.0%` of total step time.

When unfused chains exceed `5.0%` (for example, eager Python RMSNorm instead of `F.rms_norm` or `torch.compile`), `gpudyno` overrides `STOP` and flags `priority = HIGH` with the exact microseconds wasted by redundant HBM round-trips.

```bash
gpudyno sol examples/sample_unfused_block.py
```

Example output:

```text
sample_unfused_block.py  priority=HIGH  (NVIDIA H200 SXM (141GB HBM3e) | pytorch_faketensor)
  overall_sol   91.3%   (pred=1,520.0 us | sol=1,388.4 us | headroom=131.6 us)
  stop_tuning  NO      (threshold=85% | fusion_win=164.5 us)
  guidance     HIGH ROI fusion win: 2 unfused op chain(s) waste ~164.5 us (10.8% of step).
               Fuse via torch.compile or F.rms_norm before writing custom CUDA.
```

---

## Noise-Aware Variant Diffing (`gpudyno diff`)

Real H200 cloud containers exhibit 4% to 6% run-to-run trace spread and up to 10% bimodal slow-node variance. Pretending a 2% simulated difference is real misleads engineers and breaks agent pruning.

`gpudyno diff` enforces a strict **6.0% H200 hardware noise-floor abstention threshold**:

- **Delta >= 6.0%:** Returns `PREFER <faster_file>`. Safe to prune the slower candidate offline.
- **Delta < 6.0%:** Returns `ABSTAIN`. Explicitly instructs the developer or agent to run a paired A/B benchmark on real silicon.
- **Candidate exceeds H200 safe VRAM (132.5 GB):** Returns `OOM_REGRESSION`.
- **Either file throws a shape/dtype exception during CPU `FakeTensor` trace:** Returns `CRASH_DETECTED` and exits with code `2`.

```bash
gpudyno diff examples/sample_transformer_block.py examples/sample_unfused_block.py
```

Example output:

```text
  A  sample_transformer_block.py       1370.93 us    1.40 GB  (OK | SOL=95% | TENSOR_COMPUTE)
  B  sample_unfused_block.py           1520.05 us    1.53 GB  (OK | SOL=91% | TENSOR_COMPUTE)
  delta         +149.12 us (+10.88%, 0.90x)  |  vram +0.14 GB  |  fleet +1,991 USD/mo (8x H200)
  fusion       chains 0 -> 2  |  SOL 95.3% -> 91.3% (-4.0 pp)
  verdict      PREFER sample_transformer_block.py (10.9% predicted delta; safe to prune slower candidate offline).
```

---

## Fleet Economics Translation

Every `diff` automatically translates predicted step latency changes into estimated monthly and annual cluster spend:

```text
monthly_fleet_delta_usd = fleet_gpus * hourly_rate_usd * 24 * 30 * duty_cycle * (delta_us / before_us)
```

Defaults: `fleet_gpus = 8`, `hourly_rate_usd = 4.54`, `duty_cycle = 0.70`. Override with `--fleet-gpus`, `--rate`, and `--duty-cycle`.
