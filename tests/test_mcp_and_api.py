"""Comprehensive tests for gpudyno MCP server (stdio JSON-RPC 2.0) and local HTTP REST API."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

from gpudyno.api_server import create_http_server, dispatch_http_request
from gpudyno.mcp_server import GpudynoMCPServer, TOOL_DEFINITIONS
from gpudyno.tracer import torch_available


def _send_mcp_batch(requests: list[dict | str]) -> list[dict]:
    srv = GpudynoMCPServer()
    lines = [r if isinstance(r, str) else json.dumps(r) for r in requests]
    stdin = io.StringIO("\n".join(lines) + "\n")
    stdout = io.StringIO()
    stderr = io.StringIO()
    srv.serve_stdio(stdin=stdin, stdout=stdout, stderr=stderr)
    out_lines = [ln for ln in stdout.getvalue().splitlines() if ln.strip()]
    return [json.loads(ln) for ln in out_lines]


def test_mcp_protocol_lifecycle_and_errors():
    resps = _send_mcp_batch(
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},  # notification -> NO response
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            {"jsonrpc": "2.0", "id": 4, "method": "resources/list"},
            {"jsonrpc": "2.0", "id": 5, "method": "resources/read", "params": {"uri": "gpudyno://hardware/specs"}},
            {"jsonrpc": "2.0", "id": 6, "method": "resources/read", "params": {"uri": "gpudyno://models/catalog"}},
            {"jsonrpc": "2.0", "id": 7, "method": "nonexistent/method"},
            "not valid json at all{{{",
            {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "no_such_tool", "arguments": {}}},
        ]
    )
    # 10 messages minus 1 notification = 9 responses
    assert len(resps) == 9
    assert resps[0]["id"] == 1
    assert resps[0]["result"]["protocolVersion"] == "2025-03-26"
    assert resps[0]["result"]["serverInfo"]["name"] == "gpudyno"
    assert resps[1]["id"] == 2 and resps[1]["result"] == {}
    assert resps[2]["id"] == 3 and len(resps[2]["result"]["tools"]) == len(TOOL_DEFINITIONS)
    assert resps[3]["id"] == 4 and len(resps[3]["result"]["resources"]) == 3
    specs = json.loads(resps[4]["result"]["contents"][0]["text"])
    assert "h200" in specs and specs["h200"]["hbm_capacity_gb"] == 141.0
    models = json.loads(resps[5]["result"]["contents"][0]["text"])
    assert "llama-3-70b" in models
    assert resps[6]["error"]["code"] == -32601
    assert resps[7]["error"]["code"] == -32700
    assert resps[8]["error"]["code"] == -32602


def test_mcp_all_tools_and_stdout_isolation():
    # Inline script that prints noise to stdout: MCP stream must remain valid JSON!
    noisy_code = (
        "import torch, torch.nn as nn\n"
        "print('NOISY PRINT THAT WOULD CORRUPT NAIVE MCP SERVERS')\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(2048, 2048, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n"
        "def get_inputs(): return [torch.randn(4, 256, 2048, dtype=torch.bfloat16)]\n"
    )
    fast_cu = (
        '__global__ void fast_k() { asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16"); '
        'asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile"); }\n'
    )
    slow_cu = (
        '__global__ void slow_k() { asm volatile("mma.sync.aligned.m16n8k16"); '
        "__threadfence(); __threadfence(); __threadfence(); __threadfence_system(); }\n"
    )

    reqs = [
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "predict_op", "arguments": {"op": "gemm", "m": 4096, "n": 4096, "k": 4096, "dtype": "bf16"}}},
        {"jsonrpc": "2.0", "id": 11, "method": "tools/call", "params": {"name": "size_workload", "arguments": {"model": "llama-3-70b", "dtype": "fp8", "users": 8}}},
        {"jsonrpc": "2.0", "id": 12, "method": "tools/call", "params": {"name": "dryrun_script", "arguments": {"code": noisy_code, "filename": "noisy.py"}}},
        {"jsonrpc": "2.0", "id": 13, "method": "tools/call", "params": {"name": "sol_headroom", "arguments": {"code": noisy_code, "filename": "noisy.py"}}},
        {
            "jsonrpc": "2.0",
            "id": 14,
            "method": "tools/call",
            "params": {
                "name": "rank_kernels",
                "arguments": {
                    "candidates": [
                        {"name": "fast.cu", "code": fast_cu},
                        {"name": "slow.cu", "code": slow_cu},
                    ]
                },
            },
        },
        {"jsonrpc": "2.0", "id": 15, "method": "tools/call", "params": {"name": "analyze_kernel", "arguments": {"code": fast_cu, "filename": "fast.cu", "run_ptxas": False}}},
        {"jsonrpc": "2.0", "id": 16, "method": "tools/call", "params": {"name": "predict_op", "arguments": {"op": "invalid_op"}}},
    ]

    if Path("data/real_h200_runpod.json").exists():
        reqs.append(
            {"jsonrpc": "2.0", "id": 17, "method": "tools/call", "params": {"name": "certify_receipt", "arguments": {"receipt_path": "data/real_h200_runpod.json"}}}
        )
    if torch_available() and Path("examples/sample_transformer_block.py").exists():
        reqs.append(
            {
                "jsonrpc": "2.0",
                "id": 18,
                "method": "tools/call",
                "params": {
                    "name": "diff_variants",
                    "arguments": {
                        "before_path": "examples/sample_transformer_block.py",
                        "after_path": "examples/sample_unfused_block.py",
                        "include_markdown": True,
                    },
                },
            }
        )

    resps = _send_mcp_batch(reqs)
    by_id = {r["id"]: r for r in resps}

    assert by_id[10]["result"]["isError"] is False
    assert by_id[10]["result"]["structuredContent"]["bottleneck"] == "TENSOR_COMPUTE"

    assert by_id[11]["result"]["isError"] is False
    assert by_id[11]["result"]["structuredContent"]["memory_gb"]["total_required"] > 70.0

    # Noisy stdout must NOT have broken JSON parsing and dryrun succeeded!
    assert by_id[12]["result"]["isError"] is False
    assert by_id[12]["result"]["structuredContent"]["status"] == "OK"

    assert by_id[13]["result"]["isError"] is False
    assert "agent_guidance" in by_id[13]["result"]["structuredContent"]

    ranked = by_id[14]["result"]["structuredContent"]["ranked"]
    assert ranked[0]["name"] == "fast.cu"
    assert ranked[0]["decision"] == "TOP CANDIDATE"
    assert ranked[1]["decision"] == "PRUNE / LOWER PRIORITY"

    assert by_id[15]["result"]["structuredContent"]["instructions"]["wgmma_ops"] == 1

    # Invalid op returns structured isError=True without crashing the server loop
    assert by_id[16]["result"]["isError"] is True

    if 17 in by_id:
        assert by_id[17]["result"]["structuredContent"]["verdict"] == "PASS"
    if 18 in by_id:
        diff_sc = by_id[18]["result"]["structuredContent"]
        assert diff_sc["delta_pct"] > 5.0
        assert "<!-- gpudyno-pr-gate -->" in diff_sc["markdown"]


def test_mcp_registry_annotations_output_schemas_and_manifests():
    """Verify Glama / Official MCP Registry readiness (honest annotations + outputSchema + manifests)."""
    assert len(TOOL_DEFINITIONS) == 10
    trace_tools = {"dryrun_script", "sol_headroom", "diff_variants", "advise_workload"}
    hf_tools = {"size_workload", "serve_sla"}
    for tool in TOOL_DEFINITIONS:
        name = tool["name"]
        assert tool.get("title"), f"Missing title on {name}"
        ann = tool.get("annotations")
        assert isinstance(ann, dict), f"Missing annotations on {name}"
        assert ann["readOnlyHint"] is (name not in trace_tools), f"Unexpected readOnlyHint on {name}"
        assert ann["destructiveHint"] is False
        assert ann["idempotentHint"] is True
        assert ann["openWorldHint"] is (name in hf_tools), f"Unexpected openWorldHint on {name}"
        if name in trace_tools:
            assert "shape" in tool["inputSchema"]["properties"], f"Missing shape param on {name}"
        out_schema = tool.get("outputSchema")
        assert isinstance(out_schema, dict) and out_schema.get("type") == "object"
        assert out_schema.get("required"), f"Missing required fields in outputSchema for {name}"

    # Keep total MCP tool declaration footprint compact (< 20 KB across 10 tools)
    assert len(json.dumps(TOOL_DEFINITIONS)) < 20000

    glama = json.loads(Path("glama.json").read_text(encoding="utf-8"))
    assert "Sudhendra" in glama["maintainers"]

    server_manifest = json.loads(Path("server.json").read_text(encoding="utf-8"))
    assert server_manifest["name"] == "io.github.Sudhendra/gpudyno"
    assert len(server_manifest["description"]) <= 100
    assert server_manifest["packages"][0]["identifier"] == "gpudyno"

    dockerfile_mcp = Path("Dockerfile.mcp").read_text(encoding="utf-8")
    assert 'ENTRYPOINT ["gpudyno", "mcp"]' in dockerfile_mcp
    assert "--no-deps" not in dockerfile_mcp


def test_mcp_real_subprocess_stdio():
    """Verify spawning `python3 -m gpudyno mcp` over real OS pipes works cleanly,
    including PyTorch FakeTensor tracing + noisy user print() without corrupting stdout."""
    noisy_model = (
        "import torch, torch.nn as nn\n"
        "print('SUBPROCESS USER STDOUT NOISE')\n"
        "class Model(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(1024, 1024, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n"
        "def get_inputs(): return [torch.randn(4, 128, 1024, dtype=torch.bfloat16)]\n"
    )
    payload = (
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "predict_op", "arguments": {"op": "gemm", "m": 1024, "n": 1024, "k": 1024}}})
        + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "dryrun_script", "arguments": {"code": noisy_model, "filename": "noisy.py"}}})
        + "\n"
    )
    env = dict(os.environ)
    src_path = str(Path("src").resolve())
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{env['PYTHONPATH']}" if env.get("PYTHONPATH") else src_path
    proc = subprocess.run(
        [sys.executable, "-m", "gpudyno", "mcp"],
        input=payload,
        capture_output=True,
        text=True,
        env=env,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert len(lines) == 3, f"Unexpected stdout lines: {lines}"
    r1 = json.loads(lines[0])
    r2 = json.loads(lines[1])
    r3 = json.loads(lines[2])
    assert r1["result"]["serverInfo"]["name"] == "gpudyno"
    assert r2["result"]["structuredContent"]["predicted_us"] > 0
    assert r3["result"]["isError"] is False
    assert r3["result"]["structuredContent"]["status"] == "OK"


def test_http_api_router_and_live_server():
    code, health = dispatch_http_request("GET", "/health")
    assert code == 200 and health["status"] == "ok"

    code, hw = dispatch_http_request("GET", "/v1/hardware")
    assert code == 200 and "h200" in hw["gpus"]

    code, pred = dispatch_http_request("POST", "/v1/predict", {"op": "gemm", "m": 4096, "n": 4096, "k": 4096})
    assert code == 200 and pred["bottleneck"] == "TENSOR_COMPUTE"

    code, err = dispatch_http_request("POST", "/v1/predict", {"op": "gemm"})
    assert code == 400 and "error" in err

    code, notfound = dispatch_http_request("GET", "/v1/does-not-exist")
    assert code == 404

    # Live local HTTP roundtrip on an ephemeral port (0)
    srv = create_http_server("127.0.0.1", 0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Access-Control-Allow-Origin") == "*"
            assert json.loads(resp.read().decode())["service"] == "gpudyno"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/size",
            data=json.dumps({"model": "llama-3-70b", "dtype": "fp8", "users": 8}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode())
            assert body["recommended"]

        # Verify zero-install Web Playground and Scalar Docs static routes
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=5) as resp:
            assert resp.status == 200
            html = resp.read().decode()
            assert "gpudyno" in html and "Predict GPU performance" in html and 'id="bench"' in html

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/docs/", timeout=5) as resp:
            assert resp.status == 200
            assert "gpudyno" in resp.read().decode()

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/docs/openapi.yaml", timeout=5) as resp:
            assert resp.status == 200
            assert "openapi: 3.1.0" in resp.read().decode()

        # Verify HEAD works for uptime monitors and link previews
        for head_path in ("/", "/docs/", "/health"):
            head_req = urllib.request.Request(f"http://127.0.0.1:{port}{head_path}", method="HEAD")
            with urllib.request.urlopen(head_req, timeout=5) as resp:
                assert resp.status == 200
                assert int(resp.headers.get("Content-Length", "0")) > 0
                assert resp.read() == b""

        # Verify Remote Streamable HTTP MCP endpoint (/mcp)
        def _post_mcp(obj):
            r = urllib.request.Request(
                f"http://127.0.0.1:{port}/mcp",
                data=json.dumps(obj).encode("utf-8"),
                headers={"Content-Type": "application/json", "Accept": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(r, timeout=10) as resp:
                raw_b = resp.read().decode("utf-8")
                return resp.status, resp.headers.get("MCP-Protocol-Version"), (json.loads(raw_b) if raw_b else None)

        st, proto, init_res = _post_mcp({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}})
        assert st == 200 and proto == "2025-03-26"
        assert init_res["result"]["serverInfo"]["name"] == "gpudyno"

        st, _, notif_res = _post_mcp({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert st == 202 and notif_res is None

        st, _, tools_res = _post_mcp({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        assert st == 200 and len(tools_res["result"]["tools"]) == 10

        st, _, call_res = _post_mcp({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "predict_op", "arguments": {"op": "gemm", "m": 4096, "n": 4096, "k": 4096}},
        })
        assert st == 200 and call_res["result"]["isError"] is False
        assert call_res["result"]["structuredContent"]["bottleneck"] == "TENSOR_COMPUTE"

        # Remote /mcp must block arbitrary host file_path reads
        st, _, sec_res = _post_mcp({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "dryrun_script", "arguments": {"file_path": "/etc/passwd"}},
        })
        assert st == 200 and sec_res["result"]["isError"] is True
        assert "RemotePathNotAllowed" in sec_res["result"]["content"][0]["text"]

        # GET /mcp must return 405 for stateless Streamable HTTP
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/mcp", timeout=5)
            assert False, "Expected 405 on GET /mcp"
        except urllib.error.HTTPError as e:
            assert e.code == 405

        # Path traversal must be rejected cleanly (404)
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/docs/../pyproject.toml", timeout=5)
            assert False, "Expected 404 on path traversal"
        except urllib.error.HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
        srv.server_close()
