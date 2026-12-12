# Contributing to gpudyno

Thanks for helping improve `gpudyno`. Bug reports with failing PyTorch/Triton/CUDA snippets, bare-metal GPU calibration receipts, and pull requests are all welcome.

## Local Development Setup

Requires Python 3.11+ (no local GPU or CUDA toolkit needed):

```bash
git clone https://github.com/Sudhendra/gpudyno.git
cd gpudyno
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -e ".[dev]"
pytest -v
```

Run the local web workbench, Scalar Docs, and REST/MCP server:

```bash
gpudyno api --host 127.0.0.1 --port 8787
# Workbench:   http://127.0.0.1:8787/
# Scalar Docs: http://127.0.0.1:8787/docs/
# Remote MCP:  POST http://127.0.0.1:8787/mcp
```

## What Helps Most

- **Breaking PyTorch or Triton snippets:** If `gpudyno dryrun` crashes, misclassifies an op, or misses an unfused chain on a real model, open a Bug Report with the minimal reproducer.
- **Bare-metal calibration receipts:** Run `python3 scripts/verify_h200.py --soak 60 --output receipt.json` on rented hardware and share the JSON receipt + `gpudyno compare receipt.json` output.
- **PRs:** Keep changes focused, add or update unit tests under `tests/`, and make sure `pytest -v` passes before opening the pull request.

## Pull Request Checklist

1. `pytest -v` passes locally.
2. New CLI flags, MCP tools, or `/v1/*` routes include tests and matching updates in `docs/openapi.yaml` and `README.md`.
3. Keep tool outputs honest: do not hide hardware noise-floor abstention or fake precision where physics cannot separate implementations.
