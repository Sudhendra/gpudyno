# Getting Started

`gpudyno` is a zero-GPU performance oracle, Speed-of-Light (SOL) optimization advisor, CI regression gate, MCP agent server, and bare-metal cloud GPU certifier calibrated on NVIDIA H200 SXM silicon.

It answers the questions developers, ML engineers, AI coding agents, and cloud buyers need before spending GPU hours:

1. **Will my PyTorch script crash or OOM on H200?** Caught on CPU in under 50 ms using PyTorch `FakeTensorMode` (zero GPU, zero weight RAM).
2. **How fast will it run and what bottlenecks it?** Empirically calibrated H200 SXM step latency with 95% confidence intervals, compute vs HBM3e vs launch breakdown, and unfused elementwise chain detection.
3. **Should I keep optimizing, or am I already at Speed-of-Light?** Explicit `% of SOL` score and `stop_optimizing` budget flag so humans and AI coding agents stop burning tokens on diminishing returns.
4. **Did this PR regress latency, VRAM, or fusion?** Zero-GPU GitHub Actions PR gate with sticky comments and configurable exit-code thresholds.
5. **Is the cloud H200 I just rented actually healthy?** Tamper-evident SHA-256 node certification catching slow HBM3e, first-minute thermal throttling cliffs, ECC double-bit errors, and degraded PCIe/NVMe I/O.

---

## Installation

`gpudyno` requires Python 3.11 or newer. Install CPU-only PyTorch alongside it for full `FakeTensorMode` tracing (no CUDA toolkit or GPU required):

```bash
# Install CPU-only PyTorch (fast, small wheel)
pip install --index-url https://download.pytorch.org/whl/cpu torch

# Install gpudyno from source
git clone https://github.com/Sudhendra/gpudyno.git
cd gpudyno
pip install -e .
```

Verify installation:

```bash
gpudyno roofline
```

---

## 60-Second Quickstart

### 1. Dry-run a PyTorch model on CPU (zero GPU)

```bash
gpudyno dryrun examples/sample_transformer_block.py
```

Include backward pass and AdamW optimizer memory:

```bash
gpudyno dryrun examples/sample_transformer_block.py --backward --fail-on-oom
```

Catch a shape mismatch bug before renting a GPU (exits with code `1`):

```bash
gpudyno dryrun examples/sample_buggy_block.py
```

### 2. Check Speed-of-Light headroom

```bash
gpudyno sol examples/sample_unfused_block.py
```

### 3. Diff two variants (or a PR branch) with 6% noise-floor abstention

```bash
gpudyno diff examples/sample_transformer_block.py examples/sample_unfused_block.py
```

### 4. Connect to Claude Code, Cursor, or Codex via MCP

```bash
gpudyno mcp --print-config
```

### 5. Preview Documentation & Interactive API Reference

Start the local zero-dependency API server in one terminal:

```bash
gpudyno api --host 127.0.0.1 --port 8787
```

Serve the Scalar Docs site in a second terminal:

```bash
# Option A: Scalar CLI (recommended)
cd docs && npx @scalar/cli project preview

# Option B: Built-in Python HTTP server
cd docs && python3 -m http.server 8080
```

Open `http://127.0.0.1:8080` in your browser and switch to **Interactive API Reference** to execute live requests directly against your local `gpudyno api` server.
