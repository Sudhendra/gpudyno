# MCP Server for AI Coding Agents

`gpudyno mcp` exposes a production-grade **Model Context Protocol (MCP)** JSON-RPC 2.0 server over `stdio` (supporting protocol versions `2024-11-05` and `2025-03-26`).

AI coding agents (Claude Code, Cursor, Codex, Windsurf, or custom RL kernel optimization loops) can trace inline PyTorch/Triton/CUDA snippets in under 50 ms without a GPU, prune slow candidates offline, and check `stop_optimizing` before wasting tokens.

---

## Client Setup

Print ready-to-paste client configs directly from the CLI:

```bash
gpudyno mcp --print-config
```

### Claude Code

```bash
claude mcp add gpudyno -- gpudyno mcp
```

### Cursor / Claude Desktop (`mcp.json`)

```json
{
  "mcpServers": {
    "gpudyno": {
      "command": "gpudyno",
      "args": ["mcp"]
    }
  }
}
```

### Codex (`config.toml`)

```toml
[mcp_servers.gpudyno]
command = "gpudyno"
args = ["mcp"]
```

---

## Available MCP Tools (8)

Every code-inspection tool accepts either a local `file_path` OR an inline `code` string + `filename` hint, so agents can test mutations in memory without modifying repository files.

| Tool | Purpose | Key Output Fields |
| :--- | :--- | :--- |
| `dryrun_script` | Zero-GPU `FakeTensor` trace, crash & OOM gate, VRAM breakdown, fusion detection | `status`, `total_us`, `ci_95_us`, `vram_gb`, `fits_h200_141gb`, `fusion_opportunities` |
| `sol_headroom` | Hardware Speed-of-Light budget & pruning advisor | `overall_sol_pct`, `max_recoverable_us`, `stop_optimizing`, `optimization_priority`, `agent_guidance` |
| `diff_variants` | Compare baseline vs candidate with 6% abstention & cost delta | `delta_pct`, `speedup`, `verdict`, `vram_delta_gb`, `economics`, `gate`, `markdown` |
| `rank_kernels` | Rank 2+ CUDA/PTX/Triton candidates via Hopper SM90A IR features | `ranked[]` with `predicted_score`, `occupancy_pct`, `spill_bytes`, `decision` |
| `analyze_kernel` | Deep Hopper SM90A compiler-IR & `ptxas -v` feature extraction | `resources`, `instructions`, `triton_configs`, `ir_score`, `strengths`, `hazards` |
| `predict_op` | Operator simulation (`gemm`, `attention`, `moe`, `elementwise`, `allreduce`) | `predicted_us`, `ci_95_us`, `sol_us`, `bottleneck`, `achieved_tflops`, `achieved_tb_s` |
| `size_workload` | Multi-GPU LLM serving sizing (`H200`, `H100`, `A100`, `L40S`) | `memory_gb`, `options[]`, `recommended`, `verdict` |
| `certify_receipt` | Audit bare-metal `verify_h200.py` JSON receipt & sim accuracy | `verdict`, `grade`, `signature_valid`, `mape_pct`, `kendall_tau`, `refund_summary` |

## Available MCP Resources (2)

- `gpudyno://hardware/specs`: Calibrated GPU specs, HBM capacities, sustained TFLOP/s ceilings, noise floors, and hourly rates.
- `gpudyno://models/catalog`: Pre-configured LLM architectures for `size_workload`.

---

## Production Reliability Guarantees

1. **Strict `stdout` Isolation:** Tracing arbitrary user Python scripts under `FakeTensorMode` redirects `sys.stdout` into an internal buffer during every `tools/call`. Stray `print()` calls inside user models can never corrupt the newline-delimited JSON-RPC stream.
2. **Non-Fatal Tool Errors:** Missing files, syntax errors, or invalid parameters return structured MCP tool errors (`isError: true`) without crashing the stdio server process.
3. **Zero Weight RAM Allocation:** Even 70B-parameter PyTorch models dry-run cleanly inside an agent's laptop container because `FakeTensorMode` tracks tensor metadata without allocating real storage bytes.

---

## Recommended Agent Loop

1. Call `sol_headroom` on the target model or kernel. If `stop_optimizing == true`, stop tuning and report why.
2. Generate candidate edits (e.g., fuse RMSNorm, switch to FP8 `torch._scaled_mm`, adjust Triton `BLOCK_M`/`num_stages`).
3. Call `diff_variants` (for PyTorch models) or `rank_kernels` (for CUDA/Triton kernels) to prune candidates offline.
4. Only promote candidates marked `PREFER`, `TOP CANDIDATE`, or `ABSTAIN` (within 6% noise floor) to a real rented H200.
