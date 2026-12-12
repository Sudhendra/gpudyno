# gpudyno

Zero-GPU NVIDIA H200 SXM performance oracle, AI-agent Speed-of-Light (SOL) pruner, GitHub Actions CI regression gate, MCP server, and bare-metal cloud GPU hardware certifier.

**Live Workbench:** [gpudyno.dev](https://gpudyno.dev) | **Scalar Docs & API:** [gpudyno.dev/docs](https://gpudyno.dev/docs/) | **License:** Apache-2.0

![gpudyno Closed-Loop Architecture](docs/assets/architecture.svg)

---

## Core Capabilities

| Surface | Command / Entrypoint | What It Solves |
| :--- | :--- | :--- |
| **Zero-GPU Dry-Run** | `gpudyno dryrun model.py [--backward]` | Traces unmodified PyTorch scripts on CPU via `FakeTensorMode` (0 GPU, 0 weight RAM). Catches shape/dtype crashes in under 50 ms, computes VRAM breakdown and OOM risk, predicts H200 step latency (95% CI), and flags unfused elementwise chains. |
| **SOL Headroom Oracle** | `gpudyno sol model.py` | Computes `% of H200 Speed-of-Light`, recoverable microseconds, fusion wins, and an explicit `stop_optimizing` budget flag so engineers and coding agents stop burning tokens near silicon ceilings. |
| **Noise-Aware Diff & CI Gate** | `gpudyno diff a.py b.py` + `.github/actions/gpudyno-gate` | Compares baseline vs candidate on CPU with 6% H200 hardware noise-floor abstention, VRAM/OOM regression checks, monthly fleet `$` delta, and sticky GitHub PR comments on CPU-only runners. |
| **MCP Server for AI Agents** | `gpudyno mcp` | Spec-compliant JSON-RPC 2.0 MCP stdio server (8 tools, 2 resources, strict `stdout` isolation) for Claude Code, Cursor, Codex, and custom RL kernel loops. |
| **Compiler-IR Kernel Ranker** | `gpudyno predict kernel k.cu` / `gpudyno rank *.cu` | Parses `ptxas -v` registers/SMEM/spills, Hopper SM90A warp occupancy, WGMMA vs legacy MMA, TMA, and Triton `@triton.autotune` configs with L2 ridge residual ranking and conformal abstention. |
| **Multi-GPU LLM Sizing** | `gpudyno size --model llama-3-70b --dtype fp8` | Compares H200, H100, A100, and L40S for VRAM fit (weights + KV cache), TTFT, tok/s/user, hourly rental cost, and `$/1M tokens`. |
| **Cloud Hardware Certifier** | `verify_h200.py --soak 60` + `gpudyno certify` | Runs 20 Hz NVML telemetry, 60-second first-minute thermal soak, ECC SBE/DBE deltas, PCIe H2D/D2H, and local NVMe I/O checks; emits a tamper-evident SHA-256 `PASS / DEGRADED / LEMON` certificate. |

---

## Blind Bare-Metal H200 SXM Validation

Validated blindly against a rented RunPod NVIDIA H200 SXM (`data/real_h200_runpod.json`, 13 workloads including 2 held-out Llama-3 8B Transformer blocks):

- **5.03% MAPE** | **3.74% median APE** | **Kendall tau = 0.974** | **84.6% 95%-CI coverage**
- Held-out Llama-3 8B block (fused RMSNorm): Predicted `1,370.93 us` vs Measured `1,382.93 us` (**-0.9%**, IN 95% CI)
- Held-out Llama-3 8B block (unfused RMSNorm): Predicted `1,520.05 us` vs Measured `1,558.50 us` (**-2.5%**, IN 95% CI)

Reproduce locally with zero GPU:

```bash
gpudyno compare data/real_h200_runpod.json
gpudyno certify data/real_h200_runpod.json
```

---

## Installation & Quickstart

Requires Python 3.11+ (no CUDA toolkit or GPU needed locally):

```bash
# Instant zero-clone execution via uvx (once published to PyPI)
uvx gpudyno dryrun model.py

# Or install from source with CPU-only PyTorch for FakeTensor tracing
pip install --index-url https://download.pytorch.org/whl/cpu torch
git clone https://github.com/Sudhendra/gpudyno.git
cd gpudyno
pip install -e .
```

Try the core workflow:

```bash
gpudyno dryrun examples/sample_transformer_block.py
gpudyno sol examples/sample_unfused_block.py
gpudyno diff examples/sample_transformer_block.py examples/sample_unfused_block.py
gpudyno predict kernel examples/sample_triton_gemm.py
```

---

## MCP Setup (Claude Code, Cursor, Codex)

```bash
# Claude Code
claude mcp add gpudyno -- gpudyno mcp

# Print JSON/TOML snippets for Cursor, Claude Desktop, and Codex
gpudyno mcp --print-config
```

---

## GitHub Actions CI PR Gate

Drop `.github/workflows/gpudyno-pr-gate.yml` into your repo to block VRAM/OOM, fusion, and latency regressions on CPU-only `ubuntu-latest` runners:

```yaml
- uses: Sudhendra/gpudyno@v0.2.0
  with:
    target-file: models/transformer_block.py
    dtype: bf16
    max-latency-regression: "6.0"
    fail-on-oom: "true"
    fail-on-new-fusion-chains: "true"
```

---

## Web Playground & Scalar Docs

Launch the zero-install browser playground, Scalar Docs, and OpenAPI 3.1 REST API in one command:

```bash
gpudyno api --host 127.0.0.1 --port 8787
# Playground:  http://127.0.0.1:8787/
# Scalar Docs: http://127.0.0.1:8787/docs/
```

Or preview the guides with Scalar CLI directly:

```bash
cd docs && npx @scalar/cli project preview
```

---

## Testing

```bash
pytest -v
```

---

## License

The `gpudyno` client, CLI, `FakeTensor` tracer, MCP server, GitHub Action, and hardware certifier probe are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)). Continuously updated multi-GPU calibration packs and hosted team/fleet services are offered separately.
