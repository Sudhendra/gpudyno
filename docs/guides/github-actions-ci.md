# GitHub Actions CI Gate

`gpudyno` ships a reusable GitHub Action (`.github/actions/gpudyno-gate/action.yml`) that runs on standard **CPU-only `ubuntu-latest` runners** (zero GPU runner spend).

On every Pull Request, it:
1. Checks out the PR base SHA version of your target model file automatically.
2. Runs `gpudyno diff` on CPU using PyTorch `FakeTensorMode`.
3. Posts or updates a **single sticky PR comment** (`<!-- gpudyno-pr-gate -->`) showing latency delta, 95% CI, peak VRAM delta, SOL efficiency, unfused op chains, and estimated monthly fleet cost impact.
4. Fails the PR check cleanly if configured latency, VRAM, OOM, fusion, or crash thresholds are breached.

---

## Quick Setup

Add `.github/workflows/gpudyno-pr-gate.yml` to your repository:

```yaml
name: gpudyno Pre-Flight GPU PR Gate

on:
  pull_request:
    paths:
      - "models/**/*.py"

permissions:
  contents: read
  pull-requests: write

jobs:
  h200-preflight-gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Run gpudyno PR Gate
        uses: ./.github/actions/gpudyno-gate
        with:
          target-file: models/transformer_block.py
          dtype: bf16
          max-latency-regression: "6.0"
          max-vram-gb: "132.0"
          fail-on-oom: "true"
          fail-on-new-fusion-chains: "true"
          fleet-gpus: "8"
          hourly-rate: "4.54"
```

---

## Action Inputs

| Input | Default | Description |
| :--- | :--- | :--- |
| `target-file` | `""` | File edited by the PR (auto-compared against `github.event.pull_request.base.sha`) |
| `baseline-file` | `""` | Explicit baseline file path (overrides automatic git base lookup) |
| `candidate-file` | `""` | Explicit candidate file path (defaults to `target-file`) |
| `dtype` | `bf16` | Default tensor dtype (`bf16`, `fp16`, `fp8`, `fp32`) |
| `backward` | `false` | Trace backward pass and AdamW optimizer memory |
| `max-latency-regression` | `6.0` | Fail PR if predicted latency regresses by more than this percent |
| `max-vram-gb` | `""` | Hard peak VRAM ceiling in GB |
| `max-vram-delta-gb` | `""` | Maximum allowed VRAM growth in GB |
| `fail-on-oom` | `true` | Fail PR if candidate exceeds H200 safe VRAM ceiling (132.5 GB) |
| `fail-on-new-fusion-chains` | `false` | Fail PR if candidate introduces new unfused elementwise op chains |
| `fleet-gpus` | `8` | Fleet GPU count for monthly cost delta estimate |
| `hourly-rate` | `4.54` | Hourly H200 rate in USD |
| `post-comment` | `true` | Post or update a single sticky PR comment |
| `install-torch` | `true` | Installs the lightweight CPU-only PyTorch wheel automatically |

## Action Outputs

- `verdict`: `PREFER ...`, `ABSTAIN`, `OOM_REGRESSION`, or `CRASH_DETECTED`
- `delta-pct`: Signed predicted latency delta percent
- `vram-delta-gb`: Signed peak VRAM delta in GB
- `gate-passed`: `true` or `false`
- `comment-file`: Path to rendered PR Markdown comment
- `json-file`: Path to full structured JSON diff

---

## Exit Codes (Local or Custom CI)

You can also call `gpudyno diff` directly in GitLab CI, Buildkite, or pre-commit hooks:

```bash
gpudyno diff base_model.py head_model.py \
  --max-latency-regression 6.0 \
  --fail-on-oom \
  --fail-on-new-fusion-chains \
  --comment-out pr_comment.md \
  --json
```

| Exit Code | Meaning |
| :---: | :--- |
| `0` | All configured CI gate checks passed |
| `1` | Latency, VRAM, OOM, or fusion regression threshold breached |
| `2` | Runtime crash (shape/dtype mismatch or compile error) detected on CPU |
