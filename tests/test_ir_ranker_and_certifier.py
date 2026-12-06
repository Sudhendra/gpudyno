"""Tests for Compiler-IR feature extraction, same-shape residual ranker, and Certifier v3."""

from __future__ import annotations

import ast
import json
from pathlib import Path

from typer.testing import CliRunner

from gpudyno.cli import app
from gpudyno.ir_features import compute_sm90a_occupancy, extract_kernel_ir_features, parse_ptxas_output
from gpudyno.ranker import fit_same_shape_residual, rank_source_files
from gpudyno.verifier import certify_receipt, compute_receipt_digest, write_verify_script

runner = CliRunner()


def test_ptxas_parser_and_sm90a_occupancy():
    log = (
        "ptxas info    : Compiling entry function '_Z10gemm_sm90aPfS_S_' for 'sm_90a'\n"
        "ptxas info    : Function properties for _Z10gemm_sm90aPfS_S_\n"
        "    16 bytes stack frame, 32 bytes spill stores, 24 bytes spill loads\n"
        "ptxas info    : Used 168 registers, 2 barriers, 131072 bytes smem, 448 bytes cmem[0]\n"
    )
    parsed = parse_ptxas_output(log)
    assert parsed["parsed"] is True
    assert parsed["registers_per_thread"] == 168
    assert parsed["smem_bytes"] == 131072
    assert parsed["spill_bytes"] == 56
    assert parsed["stack_bytes"] == 16
    assert parsed["barriers"] == 2

    ctas, occ = compute_sm90a_occupancy(regs_per_thread=128, smem_bytes=96 * 1024, warps_per_cta=4)
    assert ctas >= 2
    assert occ >= 12.5

    # Exceeding Hopper 228 KiB SMEM yields 0 resident CTAs
    ctas_oob, occ_oob = compute_sm90a_occupancy(regs_per_thread=64, smem_bytes=256 * 1024, warps_per_cta=4)
    assert ctas_oob == 0 and occ_oob == 0.0


def test_triton_ir_feature_extraction_and_hazards(tmp_path: Path):
    good = extract_kernel_ir_features("examples/sample_triton_gemm.py")
    assert good.kind == "triton"
    assert good.has_dot is True
    assert len(good.triton_configs) == 2
    assert good.smem_bytes > 0
    assert good.ir_score >= 70.0

    bad_triton = tmp_path / "bad_triton.py"
    bad_triton.write_text(
        "import triton, triton.language as tl\n"
        "@triton.autotune(configs=[triton.Config({'BLOCK_M': 32, 'BLOCK_N': 32, 'BLOCK_K': 128}, num_stages=10, num_warps=2)], key=['M'])\n"
        "@triton.jit\n"
        "def k(a, b): return tl.dot(a, b)\n"
    )
    bad = extract_kernel_ir_features(bad_triton)
    assert bad.ir_score < good.ir_score - 15.0
    assert any("num_warps=2" in h for h in bad.hazards)
    assert any("228 KiB" in h or "Small GEMM tile" in h for h in bad.hazards)


def test_same_shape_residual_fit_and_ranking(tmp_path: Path):
    # Create 4 CUDA variants of the same shape with injected ptxas logs + synthetic real latencies
    variants = [
        ("v1_wgmma_tma.cu", 'asm("wgmma.mma_async"); asm("cp.async.bulk.tensor");', "Used 128 registers, 98304 bytes smem", 110.0),
        ("v2_wgmma_only.cu", 'asm("wgmma.mma_async");', "Used 152 registers, 114688 bytes smem", 132.0),
        ("v3_legacy_mma.cu", 'asm("mma.sync.aligned"); __threadfence(); __threadfence();', "Used 184 registers, 131072 bytes smem", 185.0),
        ("v4_spills.cu", 'asm("mma.sync.aligned"); __threadfence(); __threadfence_system();', "64 bytes spill stores, 64 bytes spill loads\nUsed 232 registers, 163840 bytes smem", 260.0),
    ]
    paths: list[str] = []
    logs: dict[str, str] = {}
    samples = []
    for fname, code, log, lat_us in variants:
        fp = tmp_path / fname
        fp.write_text(f"__global__ void k() {{ {code} }}\n")
        paths.append(str(fp))
        logs[str(fp)] = log
        feat = extract_kernel_ir_features(fp, run_ptxas=False, ptxas_log=log)
        samples.append((feat, lat_us))

    # 1. Pure IR heuristic ranking gets exact ordering without ML
    ranked_heur = rank_source_files(paths, ptxas_logs=logs)
    assert Path(ranked_heur[0].name).name == "v1_wgmma_tma.cu"
    assert Path(ranked_heur[-1].name).name == "v4_spills.cu"
    assert ranked_heur[0].decision == "TOP CANDIDATE"
    assert ranked_heur[-1].decision == "PRUNE / LOWER PRIORITY"

    # 2. Calibrated ridge residual model fits cleanly and ranks fastest first
    model = fit_same_shape_residual(samples)
    ranked_cal = rank_source_files(paths, residual_model=model, ptxas_logs=logs)
    assert Path(ranked_cal[0].name).name == "v1_wgmma_tma.cu"
    assert Path(ranked_cal[-1].name).name == "v4_spills.cu"
    assert ranked_cal[0].predicted_us is not None and ranked_cal[-1].predicted_us is not None
    assert ranked_cal[0].predicted_us < ranked_cal[-1].predicted_us


def _make_signed_receipt(overrides: dict | None = None) -> dict:
    base = {
        "schema_version": "gpudyno-certifier-v3",
        "created_at": "2026-12-05T12:00:00+00:00",
        "machine": {"gpu_name": "NVIDIA H200 SXM", "gpu_uuid": "GPU-test-001", "hostname": "node-1"},
        "node_class": "normal",
        "gpu_state": {
            "power_limit_w": {"min": 700.0, "median": 700.0, "max": 700.0},
            "sm_clock_mhz": {"min": 1845.0, "median": 1920.0, "max": 1980.0},
            "temp_c": {"min": 38.0, "median": 56.0, "max": 64.0},
            "active_throttles": [],
        },
        "probe": {
            "hbm_512mb": {"median_us": 115.0, "achieved_tb_s": 4.45},
            "hbm_2gb": {"median_us": 470.0, "achieved_tb_s": 4.35},
            "empty_graph_us": 4.72,
        },
        "soak": {
            "duration_s": 60.0,
            "n_samples": 1200,
            "initial_sm_clk_mhz": 1905.0,
            "sustained_sm_clk_mhz": 1860.0,
            "clock_droop_pct": 2.36,
            "max_temp_c": 69.0,
            "thermal_cliff_detected": False,
        },
        "ecc": {"available": True, "sbe_before": 0, "sbe_after": 0, "sbe_delta": 0, "dbe_before": 0, "dbe_after": 0, "dbe_delta": 0},
        "io": {"pcie_h2d_gb_s": 48.2, "pcie_d2h_gb_s": 46.8, "disk_read_mb_s": 3200.0, "disk_write_mb_s": 2100.0},
        "benchmarks": [],
    }
    if overrides:
        base.update(overrides)
    base["integrity"] = {"algorithm": "sha256-canonical-json", "sha256": compute_receipt_digest(base)}
    return base


def test_certifier_v3_pass_tamper_thermal_ecc_and_io(tmp_path: Path):
    # 1. Clean Grade-A receipt passes with valid SHA-256
    p_ok = tmp_path / "ok.json"
    p_ok.write_text(json.dumps(_make_signed_receipt()))
    c_ok = certify_receipt(p_ok)
    assert c_ok["verdict"] == "PASS"
    assert c_ok["signature_valid"] is True
    assert not c_ok["failures"]

    # 2. Tampering with a signed receipt fails integrity -> LEMON
    tampered = _make_signed_receipt()
    tampered["probe"]["hbm_2gb"]["achieved_tb_s"] = 4.99  # edited after signing!
    p_tamp = tmp_path / "tampered.json"
    p_tamp.write_text(json.dumps(tampered))
    c_tamp = certify_receipt(p_tamp)
    assert c_tamp["signature_valid"] is False
    assert c_tamp["verdict"] == "LEMON"

    # 3. First-minute thermal cliff during 60s soak -> LEMON
    p_therm = tmp_path / "thermal_cliff.json"
    p_therm.write_text(
        json.dumps(
            _make_signed_receipt(
                {
                    "soak": {
                        "duration_s": 60.0,
                        "n_samples": 1200,
                        "initial_sm_clk_mhz": 1890.0,
                        "sustained_sm_clk_mhz": 1120.0,
                        "clock_droop_pct": 40.7,
                        "max_temp_c": 88.0,
                        "thermal_cliff_detected": True,
                    }
                }
            )
        )
    )
    c_therm = certify_receipt(p_therm)
    assert c_therm["verdict"] == "LEMON"
    assert any("thermal cliff" in f.lower() for f in c_therm["failures"])

    # 4. Uncorrectable ECC DBE -> LEMON
    p_ecc = tmp_path / "ecc_dbe.json"
    p_ecc.write_text(
        json.dumps(
            _make_signed_receipt(
                {"ecc": {"available": True, "sbe_before": 2, "sbe_after": 15, "sbe_delta": 13, "dbe_before": 0, "dbe_after": 1, "dbe_delta": 1}}
            )
        )
    )
    c_ecc = certify_receipt(p_ecc)
    assert c_ecc["verdict"] == "LEMON"
    assert any("double-bit" in f.lower() for f in c_ecc["failures"])

    # 5. Slow disk & PCIe warning -> DEGRADED
    p_deg = tmp_path / "degraded.json"
    p_deg.write_text(
        json.dumps(
            _make_signed_receipt({"io": {"pcie_h2d_gb_s": 15.0, "pcie_d2h_gb_s": 14.5, "disk_read_mb_s": 280.0, "disk_write_mb_s": 200.0}})
        )
    )
    c_deg = certify_receipt(p_deg)
    assert c_deg["verdict"] == "DEGRADED"
    assert len(c_deg["warnings"]) >= 2

    # 6. CLI gpudyno certify --fail-on-lemon exits 1 on LEMON, 0 on PASS
    r_pass = runner.invoke(app, ["certify", str(p_ok), "--fail-on-lemon"])
    assert r_pass.exit_code == 0
    r_fail = runner.invoke(app, ["certify", str(p_therm), "--fail-on-lemon"])
    assert r_fail.exit_code == 1

    # 7. Generated verify_h200.py must be valid Python syntax with new v3 flags
    script_path = write_verify_script(tmp_path / "verify_h200.py")
    src = script_path.read_text()
    ast.parse(src)
    assert "--soak" in src
    assert "run_host_io_checks" in src
    assert "compute_canonical_sha256" in src

    # 8. Real bare-metal RunPod receipt still certifies cleanly as PASS
    real_r = Path("data/real_h200_runpod.json")
    if real_r.exists():
        c_real = certify_receipt(real_r)
        assert c_real["verdict"] == "PASS"
        assert "A (" in c_real["grade"]
