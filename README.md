# gpudyno

Zero-GPU NVIDIA H200 SXM performance oracle, AI-agent Speed-of-Light (SOL) pruner, GitHub Actions CI regression gate, MCP server, and bare-metal cloud GPU hardware certifier.

## What gpudyno Does

1. **Zero-GPU Dry-Run (`gpudyno dryrun`)**: Runs unmodified PyTorch `.py` scripts on CPU via `FakeTensorMode` (0 GPU, 0 bytes weight RAM). Catches real shape/dtype crashes in under 50 ms, computes peak VRAM breakdown (weights, inputs, activations, optional `--backward` AdamW states), predicts H200 step latency with 95% confidence intervals, and detects unfused elementwise chains.
2. **Speed-of-Light Headroom (`gpudyno sol`)**: Reports `% of H200 SOL`, recoverable microseconds, fusion wins, and an explicit `stop_optimizing` budget flag so engineers and AI coding agents stop wasting tokens near physical silicon ceilings.
3. **Noise-Aware Diff & CI PR Gate (`gpudyno diff` + `.github/actions/gpudyno-gate`)**: Compares baseline vs candidate on CPU with 6% H200 hardware noise-floor abstention, VRAM/OOM regression detection, monthly fleet `$` impact, and sticky GitHub PR comments on standard CPU runners.
4. **Production MCP Server (`gpudyno mcp`)**: Spec-compliant JSON-RPC 2.0 MCP stdio server exposing 8 tools and 2 resources for Claude Code, Cursor, Codex, and custom RL kernel agents, with strict `stdout` isolation.
5. **Compiler-IR Kernel Analyzer & Ranker (`gpudyno predict kernel`, `gpudyno rank`)**: Parses `ptxas -v` stats (registers, SMEM, spills), Hopper SM90A occupancy, WGMMA/TMA adoption, and Triton `@triton.autotune` tile configs with conformal abstention.
6. **Cloud Hardware Certifier (`gpudyno verify-script`, `gpudyno certify`, `gpudyno compare`)**: Runs a bare-metal H200 probe (`--soak 60` first-minute thermal ramp, NVML 20 Hz telemetry, ECC SBE/DBE deltas, PCIe H2D/D2H, local NVMe I/O) and issues tamper-evident SHA-256 `PASS / DEGRADED / LEMON` certificates.

## Blind Bare-Metal H200 Validation

Validated blindly against a rented RunPod NVIDIA H200 SXM (`data/real_h200_runpod.json`, 13 workloads including 2 held-out Llama-3 8B Transformer blocks):

- **5.03% MAPE** | **3.74% median APE** | **Kendall tau = 0.974** | **84.6% 95%-CI coverage**
- Held-out Llama-3 block (fused): Predicted `1,370.93 us` vs Measured `1,382.93 us` (**-0.9%**)
- Held-out Llama-3 block (unfused): Predicted `1,520.05 us` vs Measured `1,558.50 us` (**-2.5%**)

## Quickstart

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e .

gpudyno dryrun examples/sample_transformer_block.py
gpudyno sol examples/sample_unfused_block.py
gpudyno diff examples/sample_transformer_block.py examples/sample_unfused_block.py
gpudyno certify data/real_h200_runpod.json
gpudyno mcp --print-config
```

## Documentation (Scalar Docs)

Full guides and interactive OpenAPI 3.1 API Reference live in [`docs/`](docs/):

```bash
# Optional: start local REST API for interactive "Test Request" inside Scalar Docs
gpudyno api --host 127.0.0.1 --port 8787

# Preview with Scalar CLI or Python HTTP server
cd docs && npx @scalar/cli project preview
# or:
cd docs && python3 -m http.server 8080
```

## Testing

```bash
pytest -v
```
