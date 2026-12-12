# Web Playground & Self-Hosting

`gpudyno api` runs a single zero-dependency Python HTTP server that serves:

- **`/`**: Zero-install browser playground (PyTorch/Triton/CUDA dry-run, Speed-of-Light oracle, Multi-GPU LLM Sizer, and Variant Diff PR Gate preview)
- **`/docs/`**: Full Scalar Docs site and interactive OpenAPI 3.1 API Reference
- **`/v1/*`**: CORS-enabled JSON REST API endpoints with a 256 KiB payload safety cap

---

## Run Locally in One Command

```bash
gpudyno api --host 127.0.0.1 --port 8787
```

Open:
- Playground: `http://127.0.0.1:8787/`
- Scalar Docs & API Reference: `http://127.0.0.1:8787/docs/`
- Health Check: `http://127.0.0.1:8787/health`

To run the JSON API only (without static web/docs routes):

```bash
gpudyno api --no-web
```

---

## Deploy to Production (Fly.io or Docker)

`gpudyno` ships a lightweight CPU-only `Dockerfile` (no CUDA image bloat) and a ready-to-deploy `fly.toml`.

### Option A: Deploy to Fly.io (under 2 minutes)

```bash
fly launch --copy-config --no-deploy
fly deploy
```

### Option B: Run via Docker

```bash
docker build -t gpudyno-web .
docker run --rm -p 8787:8787 gpudyno-web
```

### Option C: Containerized MCP Server (`Dockerfile.mcp`)

For sandboxed MCP registries (Glama, Smithery) or isolated agent environments:

```bash
docker build -f Dockerfile.mcp -t gpudyno-mcp .
docker run -i --rm gpudyno-mcp
```
