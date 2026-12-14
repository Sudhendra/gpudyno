# gpudyno

<p>
  <a href="https://pypi.org/project/gpudyno/"><img src="https://img.shields.io/pypi/v/gpudyno?color=5ca8d8" alt="PyPI" height="20"></a>
  <a href="https://github.com/Sudhendra/gpudyno/actions/workflows/ci.yml"><img src="https://github.com/Sudhendra/gpudyno/actions/workflows/ci.yml/badge.svg" alt="CI" height="20"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache-2.0 License" height="20"></a>
  <a href="https://glama.ai/mcp/servers/Sudhendra/gpudyno"><img src="https://glama.ai/mcp/servers/Sudhendra/gpudyno/badges/score.svg" alt="Glama MCP Server" height="20"></a>
  <a href="https://www.tensorblock.co/mcp/servers/github-sudhendra-gpudyno-cd36a051"><img src="https://mcp-index.tensorblock.co/v1/servers/github-sudhendra-gpudyno-cd36a051/badge.svg" alt="Indexed on TensorBlock MCP Index" height="20"></a>
  <a href="https://mcpservers.org/servers/sudhendra/gpudyno"><img src="https://mcpservers.org/badge.svg" alt="Listed on mcpservers.org" height="20"></a>
  <a href="https://mcptry.com/servers/io.github.Sudhendra/gpudyno"><img src="https://mcptry.com/badge/io.github.Sudhendra/gpudyno" alt="mcptry" height="20"></a>
  <a href="https://serverdex.io/server/io-github-sudhendra-gpudyno?utm_source=badge"><img src="https://serverdex.io/brand/badge.svg" alt="Listed on Serverdex" height="20"></a>
</p>

**Predict GPU performance on your CPU.**

Trace PyTorch models and Triton or CUDA kernels, size GPU fleets, catch VRAM and latency regressions in CI, and check cloud GPU health before you rent a GPU.

[Live Workbench (gpudyno.dev)](https://gpudyno.dev) &middot; [AGENTS.md](AGENTS.md) &middot; [Scalar Docs & API](https://gpudyno.dev/docs/) &middot; [OpenAPI Spec](docs/openapi.yaml) &middot; [Apache-2.0](LICENSE)

<a href="https://gpudyno.dev">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/preview-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/preview-light.png">
    <img alt="gpudyno workbench showing H200 SXM package schematic, Hopper die map, and zero-GPU FakeTensor trace" src="docs/assets/preview-dark.png">
  </picture>
</a>

---

## Why gpudyno

Renting an H200 SXM node just to find a shape mismatch, an OOM, an unfused elementwise chain, or a thermal-throttling lemon wastes GPU hours and slows down iteration. `gpudyno` runs locally on any CPU in under 50 ms with zero GPU and zero weight RAM, giving you physics-grounded numbers before you touch cloud compute.

| Command | What it does |
| :--- | :--- |
| `gpudyno dryrun model.py [--shape 4,512,4096]` | Traces unmodified PyTorch scripts on CPU via `FakeTensorMode` (with or without `get_inputs()`). Catches shape/dtype crashes, estimates peak VRAM and OOM risk, predicts latency with an estimated uncertainty band, and flags unfused chains. |
| `gpudyno wrap -- python train.py` | Zero-edit drop-in wrapper: intercepts any unmodified PyTorch command into `FakeTensorMode` on CPU and reports VRAM, step latency, SOL%, and runtime errors before touching a GPU. |
| `gpudyno sol model.py` | Reports `% of Speed-of-Light` headroom, recoverable microseconds, fusion wins, and a `stop_optimizing` flag so developers and coding agents know when to stop tuning. |
| `gpudyno diff a.py b.py` | Compares two variants on CPU using a 6% hardware noise floor (deltas inside jitter return `ABSTAIN`), checks VRAM/OOM regressions, estimates monthly fleet cost impact, and renders a GitHub PR comment. |
| `gpudyno advise model.py` | Evaluates any PyTorch/Triton/CUDA file across B200, H200, H100, A100, and L40S on CPU, computing VRAM fit, step latency, `$/1M steps`, and the cost/latency Pareto frontier. |
| `gpudyno serve --model Qwen/Qwen2.5-72B-Instruct` | Resolves any HuggingFace `org/model` (`config.json` only, zero weights) and models continuous-batching vLLM/SGLang serving SLAs: PagedAttention KV-cache OOM cliff, TTFT, TPOT, `tok/s/user`, and `$/1M output tokens`. |
| `gpudyno mcp` | Runs a JSON-RPC 2.0 MCP server over stdio or remote Streamable HTTP (10 read-only tools, 3 resources, isolated stdout) for Claude Code, Cursor, Codex, and custom agent loops. |
| `gpudyno predict kernel k.cu` / `rank` | Parses `ptxas -v` register/SMEM/spill output, Hopper SM90A warp occupancy, WGMMA/TMA instructions, and Triton `@triton.autotune` configs to rank kernel variants. |
| `gpudyno size --model llama-3-70b` | Compares H200, H100, A100, and L40S for VRAM fit (weights + KV cache), TTFT, tokens/sec/user, hourly rate, and `$/1M tokens`. |
| `gpudyno packs` / `scripts/verify_gpu.py` | Lists stack-versioned calibration packs (`bare_metal_blind_validated` vs `analytical_pending_calibration`) and runs a generalized multi-GPU bare-metal soak + SHA-256 certifier (`PASS / DEGRADED / LEMON`). |

---

## Quickstart

Requires Python 3.11+. No CUDA toolkit or local GPU needed.

```bash
# Run without cloning (include CPU torch for full FakeTensor tracing)
uvx --with torch gpudyno dryrun model.py

# Or install with CPU-only PyTorch for FakeTensor tracing
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install gpudyno
```

From source:

```bash
git clone https://github.com/Sudhendra/gpudyno.git
cd gpudyno
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e .
```

Try the included examples on your CPU:

```bash
gpudyno dryrun examples/sample_transformer_block.py
gpudyno sol examples/sample_unfused_block.py
gpudyno diff examples/sample_transformer_block.py examples/sample_unfused_block.py
gpudyno advise examples/sample_transformer_block.py
gpudyno serve --model llama-3-70b --gpu h200 --dtype fp8
gpudyno packs
gpudyno predict kernel examples/sample_triton_gemm.py
```

### Example output

```text
$ gpudyno sol examples/sample_unfused_block.py
sample_unfused_block.py  priority=HIGH  (NVIDIA H200 SXM (141GB HBM3e) | pytorch_faketensor)
  overall_sol   91.3%   (pred=1,520.0 us | sol=1,388.4 us | headroom=131.6 us)
  stop_tuning   NO      (threshold=85% | fusion_win=164.5 us)
  guidance      HIGH ROI fusion win: 2 unfused op chain(s) waste ~164.5 us (10.8% of step).
                Fuse via torch.compile or F.rms_norm before writing custom CUDA.
```

---

## Bare-Metal Validation Across 5 NVIDIA GPUs

Every supported GPU SKU (`H200`, `H100`, `A100`, `L40S`, `B200`) ships with a SHA-256 integrity-checked bare-metal RunPod receipt in `data/real_<sku>_runpod.json` (12-13 workloads each, including 2 held-out Llama-3 8B Transformer blocks never used during calibration):

| GPU SKU | Status | Overall MAPE | Median APE | Kendall tau | Held-out Llama-3 8B Fused | Held-out Llama-3 8B Unfused | Certifier (60s soak) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **NVIDIA H200 SXM** (141GB) | Blind validated | **5.03%** | **3.74%** | **0.974** | **-0.9%** (`1,371` vs `1,383 us`) | **-2.5%** (`1,520` vs `1,559 us`) | PASS (Grade A) |
| **NVIDIA H100 SXM5** (80GB) | Bare-metal calibrated | **7.71%** | **3.99%** | **0.923** | **+1.1%** (`1,424` vs `1,409 us`) | **-0.2%** (`1,663` vs `1,666 us`) | PASS (Grade A, 60s soak) |
| **NVIDIA A100 SXM4** (80GB) | Bare-metal calibrated | **8.10%** | **5.67%** | **1.000** | **+0.7%** (`4,012` vs `3,984 us`) | **-9.4%** (`4,537` vs `5,007 us`) | PASS (Grade A, 60s soak) |
| **NVIDIA L40S PCIe** (48GB) | Bare-metal calibrated | **8.85%** | **6.62%** | **0.897** | **+5.9%** (`4,806` vs `4,537 us`) | **+15.5%** (`5,381` vs `4,660 us`) | PASS (Grade A, 60s soak) |
| **NVIDIA B200 SXM** (180GB) | Bare-metal calibrated | **13.56%** | **8.32%** | **0.916** | **-13.3%** (`701` vs `809 us`) | **-14.0%** (`824` vs `958 us`) | PASS (Grade A, 60s soak) |

> **Honest stack note:** B200 GEMMs and HBM3e streams all land within **0.1% to 3.8%** of bare-metal measurements. The larger B200/H100 `q=4096` SDPA prefill residual is a real software-stack difference in PyTorch 2.9.1+cu128 (where `enable_gqa=True` falls back from FlashAttention-3 / Blackwell TMA attention). We keep the clean physics model and report it transparently rather than fitting away a library dispatch gap.

Reproduce any GPU locally on CPU:

```bash
gpudyno compare data/real_h200_runpod.json
gpudyno compare data/real_h100_runpod.json
gpudyno compare data/real_a100_runpod.json
gpudyno compare data/real_l40s_runpod.json
gpudyno compare data/real_b200_runpod.json
gpudyno certify data/real_b200_runpod.json
```

![gpudyno Closed-Loop Architecture](docs/assets/architecture.svg)

---

## Agent Setup (Claude Code, Cursor, Codex, OpenCode)

Point any AI coding agent at `https://gpudyno.dev/AGENTS.md` (or `https://gpudyno.dev/llms.txt`) and ask it to set up `gpudyno`, or connect directly:

```bash
# Remote Streamable HTTP MCP (zero local install)
claude mcp add --transport http gpudyno https://gpudyno.dev/mcp

# Local stdio MCP (traces files directly in your workspace)
claude mcp add gpudyno -- uvx gpudyno mcp

# Install as an Agent Skill
npx skills add Sudhendra/gpudyno

# Print ready-to-paste config for Cursor, Claude Desktop, and Codex
gpudyno mcp --print-config
```

Exposed tools (10): `dryrun_script`, `sol_headroom`, `diff_variants`, `advise_workload`, `serve_sla`, `predict_op`, `analyze_kernel`, `rank_kernels`, `size_workload`, and `certify_receipt`. Resources (3): `gpudyno://hardware/specs`, `gpudyno://models/catalog`, and `gpudyno://calibration/packs`.

Browse tools and inspect the server online via [Glama](https://glama.ai/mcp/servers/Sudhendra/gpudyno) or the [Glama MCP Inspector](https://glama.ai/mcp/inspector).

---

## GitHub Actions PR Gate

Block OOMs, unfused chains, and H200 latency regressions on standard CPU-only `ubuntu-latest` runners:

```yaml
name: gpudyno PR Gate
on: [pull_request]

jobs:
  preflight:
    runs-on: ubuntu-latest
    permissions:
      contents: read
      pull-requests: write
    steps:
      - uses: actions/checkout@v4
      - uses: Sudhendra/gpudyno@v0.4.1
        with:
          target-file: models/transformer_block.py
          dtype: bf16
          max-latency-regression: "6.0"
          fail-on-oom: "true"
          fail-on-new-fusion-chains: "true"
```

---

## Web Workbench, Scalar Docs, and REST API

Use the hosted instance at [gpudyno.dev](https://gpudyno.dev) and [gpudyno.dev/docs](https://gpudyno.dev/docs/), or run the same zero-dependency server locally:

```bash
gpudyno api --host 127.0.0.1 --port 8787
# Workbench:   http://127.0.0.1:8787/
# Scalar Docs: http://127.0.0.1:8787/docs/
# Health:      http://127.0.0.1:8787/health
```

---

## Cloud GPU Hardware Certifier

Run the standalone probe on a freshly rented H200 node to verify sustained clocks, HBM bandwidth, ECC health, PCIe throughput, and local NVMe before starting a training job:

```bash
# On the rented GPU node
python3 scripts/verify_h200.py --soak 60 --output receipt.json

# Verify locally (tamper-evident SHA-256 digest + PASS / DEGRADED / LEMON verdict)
gpudyno certify receipt.json
```

---

## Testing

```bash
pytest -v
```

---

## License

The `gpudyno` client, CLI, `FakeTensor` tracer, MCP server, GitHub Action, web workbench, and hardware certifier probe are licensed under **Apache-2.0** (see [`LICENSE`](LICENSE)). Continuously updated multi-GPU calibration packs and hosted team services are offered separately.

<!-- mcp-name: io.github.Sudhendra/gpudyno -->
