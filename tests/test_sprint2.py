"""Tests for Sprint 2 features and critical audit fixes.

Covers:
1. Multi-GPU TDP / clock scaling invariance (H200 unchanged, B200/A100/L40S accurate at native TDP).
2. FakeTensorMode VRAM determinism and multi-threaded concurrent trace safety under TRACE_LOCK.
3. Cross-GPU Cost/Latency Pareto Advisor (`gpudyno advise`, `/v1/advise`, MCP `advise_workload`).
4. Serving Simulator v2 SLA Envelope (`gpudyno serve --model`, `/v1/serve`, MCP `serve_sla`).
5. Stack-versioned Calibration Packs (`gpudyno packs`, `/v1/packs`, MCP resource).
6. MCP `prompts/list` clean response and public HTTP `allow_local_paths=False` security guard.
7. Generalized `scripts/verify_gpu.py` syntax & CPU-only helper checks (no real GPU required).
"""

from __future__ import annotations

import ast
import concurrent.futures
import importlib.util
import json
from pathlib import Path

from typer.testing import CliRunner

from gpudyno.advise import advise_file
from gpudyno.analytical import simulate_gemm
from gpudyno.api_server import dispatch_http_request
from gpudyno.calibration_packs import get_calibration_pack, list_calibration_packs, summarize_receipt_as_pack
from gpudyno.cli import app
from gpudyno.dryrun import dryrun_file
from gpudyno.hardware import A100_SXM, B200_SXM, H100_SXM, H200_SXM, L40S_PCIE, SPECS
from gpudyno.mcp_server import GpudynoMCPServer
from gpudyno.serving_sim import simulate_llm_serving_sla
from gpudyno.sol import sol_headroom_file
from gpudyno.tracer import torch_available

runner = CliRunner()


def test_multi_gpu_tdp_clock_scaling_and_b200_spec():
    assert "b200" in SPECS
    assert B200_SXM.hbm_capacity_gb == 180.0
    assert B200_SXM.tdp_watts == 1000.0
    assert H200_SXM.calibration_status == "bare_metal_blind_validated"
    assert B200_SXM.calibration_status == "bare_metal_calibrated"

    # H200 default (power_limit_w=None) must be bit-for-bit identical to power_limit_w=700.0
    h200_default = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16", hw=H200_SXM)
    h200_700 = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16", hw=H200_SXM, power_limit_w=700.0)
    assert h200_default.predicted_us == h200_700.predicted_us

    # At native TDP, each GPU must NOT emit a spurious power-cap note
    for hw in (B200_SXM, H200_SXM, H100_SXM, A100_SXM, L40S_PCIE):
        res = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16", hw=hw)
        assert not any("Power-capped" in n for n in res.warnings), f"Spurious power cap note on {hw.name}"
        assert hw.effective_clock_mhz() <= hw.max_sm_clock_mhz
        assert hw.effective_clock_mhz() >= hw.base_sm_clock_mhz * 0.9

    # B200 at 1000W native TDP must be strictly faster than H200 at 700W on compute-bound GEMM
    b200_gemm = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16", hw=B200_SXM)
    a100_gemm = simulate_gemm(m=4096, n=4096, k=4096, dtype="bf16", hw=A100_SXM)
    assert b200_gemm.predicted_us < h200_default.predicted_us < a100_gemm.predicted_us


def test_faketensor_vram_determinism_and_concurrent_thread_safety():
    if not torch_available():
        return
    target = Path("examples/sample_transformer_block.py")
    if not target.exists():
        return

    # Repeated single-thread runs must produce identical VRAM (no id(storage) GC reuse drift)
    vrams = [dryrun_file(target, dtype="bf16").vram_gb for _ in range(4)]
    assert len(set(vrams)) == 1, f"Non-deterministic VRAM across runs: {vrams}"

    # Concurrent threads hitting dryrun + sol simultaneously (simulates ThreadingHTTPServer Promise.all)
    def _worker(idx: int) -> tuple[str, float, float]:
        if idx % 2 == 0:
            r = dryrun_file(target, dtype="bf16", hw=H200_SXM)
            return r.status, r.vram_gb, r.total_us
        s = sol_headroom_file(target, dtype="bf16", hw=B200_SXM)
        return s.status, vrams[0], s.total_predicted_us

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_worker, range(12)))

    for status, vram, total_us in results:
        assert status == "OK"
        assert vram == vrams[0]
        assert total_us > 0


def test_cross_gpu_advise_cli_api_and_mcp():
    target = Path("examples/sample_transformer_block.py")
    if not target.exists():
        return

    rep_cost = advise_file(target, dtype="bf16", optimize="cost")
    assert rep_cost.status == "OK"
    assert len(rep_cost.options) == 5
    assert rep_cost.recommended_gpu in SPECS
    assert len(rep_cost.pareto_gpus) >= 1
    assert any("Calibration note" in n for n in rep_cost.notes)

    rep_lat = advise_file(target, dtype="bf16", optimize="latency")
    assert rep_lat.recommended_gpu == "b200"

    # Tight SLA cap forces fallback verdict cleanly
    rep_sla = advise_file(target, dtype="bf16", max_latency_ms=0.0001)
    assert "No GPU met all SLA constraints" in rep_sla.verdict

    # Crash script returns CRASH_DETECTED cleanly
    buggy = Path("examples/sample_buggy_block.py")
    if torch_available() and buggy.exists():
        rep_bug = advise_file(buggy, dtype="bf16")
        assert rep_bug.status == "CRASH_DETECTED"
        assert rep_bug.crash is not None

    # CLI test
    r_cli = runner.invoke(app, ["advise", str(target), "--json"])
    assert r_cli.exit_code == 0
    cli_data = json.loads(r_cli.stdout)
    assert cli_data["status"] == "OK" and len(cli_data["options"]) == 5

    # HTTP API test
    code_str = target.read_text(encoding="utf-8")
    st, api_data = dispatch_http_request("POST", "/v1/advise", {"code": code_str, "optimize": "latency"})
    assert st == 200 and api_data["recommended_gpu"] == "b200"

    # MCP test
    srv = GpudynoMCPServer(remote=True)
    mcp_res = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 91,
        "method": "tools/call",
        "params": {"name": "advise_workload", "arguments": {"code": code_str, "optimize": "cost"}},
    })
    assert mcp_res is not None
    assert mcp_res["result"]["isError"] is False
    assert len(mcp_res["result"]["structuredContent"]["options"]) == 5


def test_serving_sla_v2_cli_api_and_mcp():
    # Llama-3 70B FP8 on 1x H200 fits with positive KV budget
    rep = simulate_llm_serving_sla(
        model_name="llama-3-70b",
        gpu_key="h200",
        tp=1,
        dtype="fp8",
        kv_dtype="fp8",
        prompt_len=4096,
        output_len=512,
        concurrencies=(1, 4, 8, 16, 32, 64),
    )
    assert rep.max_concurrent_before_oom > 0
    assert rep.sweep[0].fits_kv_cache is True
    # TTFT and TPOT must be monotonically non-decreasing with concurrency
    ttfts = [p.ttft_ms for p in rep.sweep]
    tpots = [p.tpot_ms for p in rep.sweep]
    assert ttfts == sorted(ttfts)
    assert tpots == sorted(tpots)

    # Llama-3 70B BF16 (~141 GB weights) on 1x H100 (80 GB) must report OOM with honest usable capacity
    oom = simulate_llm_serving_sla(model_name="llama-3-70b", gpu_key="h100", tp=1, dtype="bf16")
    assert oom.max_concurrent_before_oom == 0
    assert "OOM:" in oom.verdict
    assert oom.to_dict()["memory_gb"]["total_capacity"] < 80.0

    # TP=2 on H100 makes 70B FP8 fit cleanly
    tp2 = simulate_llm_serving_sla(model_name="llama-3-70b", gpu_key="h100", tp=2, dtype="fp8")
    assert tp2.max_concurrent_before_oom > 0

    # CLI test
    r_cli = runner.invoke(app, ["serve", "--model", "llama-3-70b", "--gpu", "h200", "--dtype", "fp8", "--json"])
    assert r_cli.exit_code == 0
    cli_data = json.loads(r_cli.stdout)
    assert cli_data["max_concurrent_before_oom"] > 0

    # HTTP API test
    st, api_data = dispatch_http_request(
        "POST", "/v1/serve", {"model": "llama-3-8b", "gpu": "b200", "dtype": "bf16"}
    )
    assert st == 200 and api_data["gpu_key"] == "b200" and api_data["max_sla_concurrency"] > 0

    # MCP test
    srv = GpudynoMCPServer(remote=True)
    mcp_res = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 92,
        "method": "tools/call",
        "params": {"name": "serve_sla", "arguments": {"model": "llama-3-70b", "gpu": "h200", "dtype": "fp8"}},
    })
    assert mcp_res is not None and mcp_res["result"]["isError"] is False
    assert mcp_res["result"]["structuredContent"]["max_concurrent_before_oom"] > 0


def test_calibration_packs_prompts_list_and_public_path_guard():
    packs = list_calibration_packs()
    assert len(packs) == 5
    h200_pack = get_calibration_pack("h200")
    assert h200_pack.status == "bare_metal_blind_validated"
    assert h200_pack.validated_mape_pct == 5.03

    real_receipt = Path("data/real_h200_runpod.json")
    if real_receipt.exists():
        summary = summarize_receipt_as_pack(real_receipt, gpu_key="h200")
        assert summary["sample_count"] > 0
        assert summary["driver_version"] != "unknown"

    # CLI packs
    r_cli = runner.invoke(app, ["packs", "--json"])
    assert r_cli.exit_code == 0
    assert len(json.loads(r_cli.stdout)["packs"]) == 5

    # GET /v1/packs
    st, data = dispatch_http_request("GET", "/v1/packs")
    assert st == 200 and len(data["packs"]) == 5

    # MCP prompts/list must succeed with empty list (no Method not found error for crawlers/clients)
    srv = GpudynoMCPServer(remote=True)
    p_res = srv.handle_message({"jsonrpc": "2.0", "id": 93, "method": "prompts/list"})
    assert p_res == {"jsonrpc": "2.0", "id": 93, "result": {"prompts": []}}

    # MCP resource gpudyno://calibration/packs
    r_res = srv.handle_message({
        "jsonrpc": "2.0",
        "id": 94,
        "method": "resources/read",
        "params": {"uri": "gpudyno://calibration/packs"},
    })
    assert r_res is not None
    parsed_packs = json.loads(r_res["result"]["contents"][0]["text"])
    assert len(parsed_packs) == 5

    # Public HTTP router must reject server filesystem path arguments when allow_local_paths=False
    st_sec, sec_body = dispatch_http_request(
        "POST", "/v1/dryrun", {"file_path": "/etc/passwd"}, allow_local_paths=False
    )
    assert st_sec == 400 and sec_body["error"] == "RemotePathNotAllowed"


def test_verify_gpu_script_cpu_helpers_and_syntax(tmp_path: Path):
    from gpudyno.verifier import certify_receipt, compute_receipt_digest

    script_path = Path("scripts/verify_gpu.py")
    assert script_path.exists()
    src = script_path.read_text(encoding="utf-8")
    assert "\u2014" not in src
    ast.parse(src)
    assert "flush_l2" in src and "bench_graph" in src and "NVMLSampler" in src and "POSIX_FADV_DONTNEED" in src

    # Multi-GPU certifier must pass healthy H100, A100, L40S, and B200 receipts with SKU-appropriate thresholds
    cases = [
        ("NVIDIA B200", 7.20, 1000.0, 1920.0, "b200"),
        ("NVIDIA H100 80GB HBM3", 3.05, 700.0, 1980.0, "h100"),
        ("NVIDIA A100-SXM4-80GB", 1.82, 400.0, 1410.0, "a100"),
        ("NVIDIA L40S", 0.78, 350.0, 2520.0, "l40s"),
    ]
    for name, bw, plim, clk, exp_key in cases:
        rec = {
            "schema_version": "gpudyno-certifier-v3.1",
            "gpu_key": exp_key,
            "machine": {"gpu_name": name, "gpu_uuid": "GPU-1", "hostname": "node"},
            "node_class": "normal",
            "gpu_state": {
                "power_limit_w": {"median": plim},
                "sm_clock_mhz": {"max": clk},
                "active_throttles": [],
            },
            "probe": {"hbm_2gb": {"achieved_tb_s": bw}},
            "ecc": {"available": True, "dbe_delta": 0, "dbe_after": 0, "sbe_delta": 0},
        }
        rec["integrity"] = {"algorithm": "sha256-canonical-json", "sha256": compute_receipt_digest(rec)}
        rp = tmp_path / f"{exp_key}.json"
        rp.write_text(json.dumps(rec))
        cert = certify_receipt(rp)
        assert cert["verdict"] == "PASS", f"{name} failed certification: {cert}"
        assert cert["gpu_key"] == exp_key
        assert cert["signature_valid"] is True


def test_all_five_bare_metal_receipts_certify_and_score():
    from gpudyno.verifier import certify_receipt, compare_against_receipt

    expected_bounds = {
        "h200": (6.0, 0.95, False),
        "h100": (9.0, 0.90, True),
        "a100": (9.5, 0.95, True),
        "l40s": (10.0, 0.85, True),
        "b200": (15.0, 0.90, True),
    }
    for sku, (max_mape, min_tau, require_sig) in expected_bounds.items():
        rp = Path(f"data/real_{sku}_runpod.json")
        if not rp.exists():
            continue
        cert = certify_receipt(rp)
        assert cert["verdict"] == "PASS", f"{sku} failed cert: {cert['failures']} / {cert['warnings']}"
        if require_sig:
            assert cert["signature_valid"] is True
        comp = compare_against_receipt(rp)
        assert comp["gpu_key"] == sku
        assert comp["mape_pct"] <= max_mape, f"{sku} MAPE drifted: {comp['mape_pct']}%"
        assert comp["kendall_tau"] >= min_tau, f"{sku} tau drifted: {comp['kendall_tau']}"


def test_hf_config_parser_and_local_path_security(tmp_path: Path):
    from gpudyno.advisor import evaluate_workload_sizing
    from gpudyno.hf_models import parse_hf_config

    # Dense GQA (Llama-3 70B style)
    llama_cfg = {
        "num_hidden_layers": 80,
        "hidden_size": 8192,
        "intermediate_size": 28672,
        "num_attention_heads": 64,
        "num_key_value_heads": 8,
        "vocab_size": 128256,
        "hidden_act": "silu",
        "tie_word_embeddings": False,
    }
    sp = parse_hf_config(llama_cfg, "meta-llama/Llama-3.3-70B-Instruct")
    assert 68.0 <= sp.params_b <= 73.0
    assert sp.is_moe is False

    # MoE + MLA (DeepSeek-V3 style)
    ds_cfg = {
        "num_hidden_layers": 61,
        "hidden_size": 7168,
        "intermediate_size": 18432,
        "moe_intermediate_size": 2048,
        "num_attention_heads": 128,
        "num_key_value_heads": 128,
        "kv_lora_rank": 512,
        "q_lora_rank": 1536,
        "qk_nope_head_dim": 128,
        "qk_rope_head_dim": 64,
        "v_head_dim": 128,
        "n_routed_experts": 256,
        "num_experts_per_tok": 8,
        "n_shared_experts": 1,
        "first_k_dense_replace": 3,
        "vocab_size": 129280,
        "quantization_config": {"quant_method": "fp8"},
    }
    ds = parse_hf_config(ds_cfg, "deepseek-ai/DeepSeek-V3")
    assert ds.is_moe is True
    assert ds.default_dtype == "fp8"
    assert ds.params_b > 600.0 and ds.active_params_b < 50.0

    # Local config.json path resolves cleanly via evaluate_workload_sizing
    cfg_p = tmp_path / "config.json"
    cfg_p.write_text(json.dumps(llama_cfg))
    rep = evaluate_workload_sizing(model_name=str(cfg_p), dtype="fp8", users=8)
    assert rep.weights_gb > 65.0 and len(rep.options) == 5

    # Public HTTP API must reject local .json paths in model field
    st, err = dispatch_http_request("POST", "/v1/size", {"model": str(cfg_p)}, allow_local_paths=False)
    assert st == 400 and err["error"] == "RemotePathNotAllowed"


def test_shape_flag_embedding_inference_and_wrap(tmp_path: Path):
    if not torch_available():
        return
    from gpudyno.wrap import wrap_python_command

    # Plain nn.Module with NO get_inputs() + nn.Embedding entry
    emb_py = tmp_path / "emb_model.py"
    emb_py.write_text(
        "import torch, torch.nn as nn\n"
        "class TinyLM(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.emb = nn.Embedding(4096, 1024)\n"
        "        self.proj = nn.Linear(1024, 2048, bias=False)\n"
        "    def forward(self, x):\n"
        "        return self.proj(self.emb(x))\n"
    )
    # 1. Auto-detects nn.Embedding -> int64 token IDs with zero boilerplate
    r_auto = dryrun_file(emb_py, dtype="bf16")
    assert r_auto.status == "OK" and r_auto.trace_mode == "pytorch_faketensor"
    assert len(r_auto.ops) >= 2

    # 2. Explicit --shape works via CLI
    r_cli = runner.invoke(app, ["dryrun", str(emb_py), "--shape", "2,128:int64", "--gpu", "b200", "--json"])
    assert r_cli.exit_code == 0
    assert json.loads(r_cli.stdout)["status"] == "OK"

    # 3. Zero-edit `gpudyno wrap -- python train.py` traces plain script on CPU
    train_py = tmp_path / "plain_train.py"
    train_py.write_text(
        "import torch, torch.nn as nn\n"
        "m = nn.Sequential(nn.Linear(1024, 2048, bias=False), nn.SiLU(), nn.Linear(2048, 1024, bias=False)).cuda().bfloat16()\n"
        "x = torch.randn(4, 128, 1024, device='cuda', dtype=torch.bfloat16)\n"
        "y = m(x)\n"
    )
    w_rep = wrap_python_command(["python3", str(train_py)], gpu="h200")
    assert w_rep["status"] == "OK" and w_rep["ops_traced"] >= 2 and w_rep["total_us"] > 0


def test_agent_onboarding_files_and_static_routes():
    from gpudyno.api_server import resolve_static_asset

    for fname in ("AGENTS.md", "SKILL.md", "web/llms.txt"):
        p = Path(fname)
        assert p.exists(), f"Missing {fname}"
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {fname}"
        assert "https://gpudyno.dev/mcp" in txt

    for route in ("/AGENTS.md", "/agents.md", "/SKILL.md", "/llms.txt"):
        resolved = resolve_static_asset(route)
        assert resolved is not None, f"Static route {route} did not resolve"
        assert resolved[0].is_file()
