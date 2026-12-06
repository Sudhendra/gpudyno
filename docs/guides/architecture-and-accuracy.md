# Architecture & Empirical Accuracy

`gpudyno` is built as a **closed-loop hybrid performance oracle**, not a slow CPU instruction emulator and not an uncalibrated textbook roofline spreadsheet.

---

## System Architecture

```mermaid
flowchart LR
    Code["PyTorch / Triton / CUDA Source"] --> Trace["Zero-GPU Tracer (FakeTensor + Compiler-IR)"]
    Trace --> Physics["Calibrated H200 Roofline & Microarch Model"]
    DB["SQLite Calibration Corpus + Real Silicon Receipts"] --> Physics
    Physics --> Outputs["SOL Headroom / Diff Gate / MCP / REST API"]
    Verify["verify_h200.py (--soak, ECC, PCIe/NVMe)"] --> Cert["gpudyno certify (SHA-256 PASS/DEGRADED/LEMON)"]
    Cert --> DB
```

### 1. Zero-GPU PyTorch Tracer (`src/gpudyno/tracer.py`)
- Executes real PyTorch `.py` modules inside `FakeTensorMode` with nested `TorchFunctionMode` (intercepting fused primitives: `F.scaled_dot_product_attention`, `F.rms_norm`, `F.layer_norm`, `F.softmax`, `torch._scaled_mm`) and `TorchDispatchMode` (capturing lowered ATen GEMM, reduction, and elementwise ops).
- Shims `torch.cuda` queries and `.cuda()` / `.to("cuda")` calls to CPU fake tensors so unmodified CUDA scripts dry-run on macOS or Linux laptops with zero weight RAM allocated.
- Tracks peak VRAM watermarks (weights, inputs, live activation peak, optional `--backward` AdamW states, caching-allocator overhead) and detects consecutive unfused elementwise chains (`>= 3` ops) that `torch.compile` can fuse.

### 2. Compiler-IR Feature Extractor & Same-Shape Ranker (`src/gpudyno/ir_features.py`, `src/gpudyno/ranker.py`)
- Parses live `nvcc`/`ptxas -v` output (or saved compile logs) for exact registers/thread, shared memory bytes, spill loads/stores, stack frame, and barriers.
- Computes Hopper SM90A warp occupancy respecting 256-register warp allocation granules, 228 KiB configurable SMEM, and CTA cluster residency caps.
- Parses Triton `@triton.autotune` `triton.Config` tiles (`BLOCK_M/N/K`, `num_warps`, `num_stages`, `num_ctas`) and flags Hopper-specific traps.
- Supports both IR heuristic scoring and L2-regularized pairwise residual fitting (`fit_same_shape_residual`) with 90% conformal residual abstention.

### 3. Empirical H200 Physics Engine (`src/gpudyno/hardware.py`, `src/gpudyno/analytical.py`)
- Uses the measured H200 SXM size-dependent cold HBM3e bandwidth curve (`1 MiB` to `4 GiB`, peaking at `4.61 TB/s`), 60 MiB L2 cache residency, 700W sustained Tensor Core ceilings (`755 TFLOP/s` BF16, `1510 TFLOP/s` FP8), power-cap frequency derating, and empty CUDA-graph replay floor (`4.72 us`).

---

## Blind Bare-Metal H200 SXM Validation

Validated blindly on a rented RunPod **NVIDIA H200 SXM** (`GPU-44315d06`, 700W TDP, `4.223 TB/s` measured 2 GiB HBM3e stream, 71 NVML samples @ 20 Hz, stored in `data/real_h200_runpod.json`):

| Metric | Measured Result |
| :--- | ---: |
| **Overall MAPE (13 workloads)** | **5.03%** |
| **Median APE** | **3.74%** |
| **Kendall tau (rank correlation)** | **0.974** |
| **95% Confidence Interval Coverage** | **84.6%** |
| **Held-Out Llama-3 8B Block (Fused RMSNorm)** | Predicted `1,370.93 us` vs Measured `1,382.93 us` (**-0.9%**, IN 95% CI) |
| **Held-Out Llama-3 8B Block (Unfused RMSNorm)** | Predicted `1,520.05 us` vs Measured `1,558.50 us` (**-2.5%**, IN 95% CI) |
| **Fused vs Unfused Delta Accuracy** | Predicted `+10.9%` slowdown vs Measured `+12.7%` slowdown |

Reproduce locally with zero GPU:

```bash
gpudyno compare data/real_h200_runpod.json
gpudyno certify data/real_h200_runpod.json
```

---

## Honest Scope & Known Boundaries

- **What `gpudyno` does not do:** It is not a cycle-accurate PTX interpreter or numerical correctness debugger (unlike functional CPU emulators such as PantheonSim, which explicitly do not model timing). `gpudyno` models performance, VRAM/OOM, Speed-of-Light headroom, cost, and hardware health.
- **Same-shape micro-optimizations within 6%:** Pure roofline physics cannot separate two implementations of the exact same FLOPs/bytes (`tau = 0.000` on `muse_decode_layer` in `gpudyno audit`). Use compiler-IR features (`gpudyno rank` / `gpudyno predict kernel`) + real silicon calibration receipts, and respect `ABSTAIN` verdicts inside the 6% H200 hardware noise floor.
- **Multi-GPU SKU calibration:** H200 SXM is empirically validated on bare metal; H100, A100, and L40S profiles are included for cross-GPU sizing and counterfactuals and will receive full bare-metal receipt calibration in Tier 2.
