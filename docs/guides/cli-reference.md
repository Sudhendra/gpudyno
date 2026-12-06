# CLI Reference

All `gpudyno` commands support `--json` for machine-readable output and follow standard Unix exit codes (`0` pass, `1` threshold/OOM/lemon failure, `2` runtime crash).

---

## Core Commands

| Command | Purpose | GPU Required |
| :--- | :--- | :---: |
| `gpudyno dryrun <file>` | CPU `FakeTensor` trace, crash/OOM check, VRAM breakdown, fusion check, H200 time | No |
| `gpudyno sol <file>` | Speed-of-Light (SOL) headroom, recoverable us, and `stop_optimizing` guidance | No |
| `gpudyno diff <a> <b>` | Compare baseline vs candidate with 6% noise-floor abstention, cost delta, and CI gate | No |
| `gpudyno size` | Compare H200, H100, A100, and L40S for LLM VRAM fit, throughput, and `$/1M tokens` | No |
| `gpudyno predict <op>` | Simulate `gemm`, `attention`, `moe`, `elementwise`, `allreduce`, or `kernel` | No |
| `gpudyno rank [files...]` | Rank CUDA/PTX/Triton candidates via Hopper SM90A compiler-IR features | No |
| `gpudyno mcp` | Run the JSON-RPC 2.0 MCP stdio server for AI coding agents | No |
| `gpudyno api` | Run the local HTTP REST API (`127.0.0.1:8787`) for Scalar Docs and scripts | No |
| `gpudyno verify-script` | Generate standalone `scripts/verify_h200.py` bare-metal benchmark & certifier | No |
| `gpudyno certify <receipt>` | Issue tamper-evident `PASS / DEGRADED / LEMON` cloud hardware certificate | No |
| `gpudyno compare <receipt>` | Score simulator accuracy (MAPE, median APE, Kendall tau, 95% CI) vs silicon | No |
| `gpudyno audit` | Audit calibration corpus, noise floors, cross-shape vs same-shape gaps | No |
| `gpudyno whatif` | Hardware and precision counterfactuals (H100 vs H200, 620W slow node, FP8, Split-K) | No |
| `gpudyno roofline` | Print empirical H200 SXM size-matched HBM3e bandwidth curve and ridge points | No |

---

## Command Details

### `gpudyno dryrun`

```bash
gpudyno dryrun FILE [OPTIONS]
```

Key options:
- `--dtype [bf16|fp16|fp8|fp32]` (default: `bf16`)
- `--batch, -b INT` / `--seq INT`: Override inferred batch size or sequence length
- `-m INT -n INT -k INT`: Explicit GEMM dimensions for `.cu`/`.ptx` or AST-only scripts
- `--backward`: Trace backward pass and estimate AdamW optimizer + gradient memory
- `--entry TEXT`: Explicit Python function name to execute under `FakeTensorMode`
- `--ast-only`: Skip PyTorch execution and run static AST scan only
- `--steps INT`: Step count used for runtime and `$` cost estimate (default: `1000`)
- `--fail-on-oom`: Exit with code `1` if peak VRAM exceeds the H200 safe ceiling
- `--json`: Output structured JSON

### `gpudyno sol`

```bash
gpudyno sol FILE [--stop-threshold 85.0] [--dtype bf16] [--gpu h200] [--backward] [--json]
```

Returns overall `% of SOL`, recoverable microseconds, unfused chain savings, `stop_optimizing` boolean, and top optimization targets sorted by recoverable microseconds.

### `gpudyno diff`

```bash
gpudyno diff BASELINE CANDIDATE [OPTIONS]
```

Key options:
- `--max-latency-regression FLOAT`: Fail (exit `1`) if candidate is slower by more than `X%`
- `--max-vram-gb FLOAT`: Fail (exit `1`) if candidate peak VRAM exceeds `X GB`
- `--max-vram-delta-gb FLOAT`: Fail (exit `1`) if VRAM grows by more than `X GB`
- `--fail-on-oom`: Fail (exit `1`) if candidate exceeds GPU VRAM safe ceiling
- `--fail-on-new-fusion-chains`: Fail (exit `1`) if candidate introduces new unfused elementwise chains
- `--fleet-gpus INT` (default: `8`) / `--rate FLOAT` (default: `4.54`) / `--duty-cycle FLOAT` (default: `0.70`)
- `--markdown`: Print a GitHub PR comment in Markdown
- `--comment-out PATH`: Write the sticky GitHub PR comment to disk (works alongside `--json`)

### `gpudyno predict`

```bash
gpudyno predict gemm -m 4096 -n 4096 -k 4096 --dtype bf16 --gpu h200
gpudyno predict attention --batch 1 --q-len 1 --kv-len 80000 --kv-dtype fp8
gpudyno predict moe --tokens 32 --experts 256 --top-k 8 --ep 8 --routing real_skewed
gpudyno predict elementwise --bytes-read 67108864 --bytes-write 67108864 --reduction
gpudyno predict allreduce --msg-kb 128 --gpus 8 --algo 2shot_pull
gpudyno predict kernel examples/sample_triton_gemm.py [--ptxas-log build.log]
```

### `gpudyno certify` and `gpudyno compare`

```bash
gpudyno verify-script --out scripts/verify_h200.py
# Run on real H200 node:
python3 scripts/verify_h200.py --soak 60 --out h200_receipt.json

# Verify locally (zero GPU):
gpudyno certify h200_receipt.json --fail-on-lemon
gpudyno compare h200_receipt.json
```
