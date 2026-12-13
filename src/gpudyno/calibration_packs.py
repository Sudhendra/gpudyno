"""Stack-versioned GPU Calibration Pack Registry for gpudyno.

Tracks exact software-stack provenance (PyTorch, CUDA, cuBLAS, driver) and blind
validation metrics for each supported GPU SKU. Distinguishes bare-metal blind-validated
packs from analytical specs pending bare-metal calibration.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .hardware import SPECS


@dataclass(frozen=True)
class CalibrationPack:
    pack_id: str
    gpu_key: str
    gpu_name: str
    arch: str
    status: str  # "bare_metal_blind_validated" | "analytical_pending_calibration"
    pytorch_version: str
    cuda_version: str
    driver_version: str
    validated_mape_pct: float | None
    median_ape_pct: float | None
    kendall_tau: float | None
    ci_coverage_pct: float | None
    sample_count: int
    noise_floor_pct: float
    source: str
    verified_at: str | None = None
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


BUILTIN_CALIBRATION_PACKS: dict[str, CalibrationPack] = {
    "h200": CalibrationPack(
        pack_id="h200-sxm-pt29-cu128-v1",
        gpu_key="h200",
        gpu_name=SPECS["h200"].name,
        arch=SPECS["h200"].arch,
        status="bare_metal_blind_validated",
        pytorch_version="2.9.x",
        cuda_version="12.8",
        driver_version="570.x",
        validated_mape_pct=5.03,
        median_ape_pct=3.74,
        kendall_tau=0.974,
        ci_coverage_pct=84.6,
        sample_count=13,
        noise_floor_pct=6.0,
        source="data/real_h200_runpod.json (bare-metal RunPod H200 SXM)",
        verified_at="2026-12-01",
        notes="Blind validation across 13 workloads including held-out Llama-3 8B fused (-0.9%) and unfused (-2.5%) blocks.",
    ),
    "b200": CalibrationPack(
        pack_id="b200-sxm-analytical-v0",
        gpu_key="b200",
        gpu_name=SPECS["b200"].name,
        arch=SPECS["b200"].arch,
        status="analytical_pending_calibration",
        pytorch_version="any",
        cuda_version="12.8+",
        driver_version="570+",
        validated_mape_pct=None,
        median_ape_pct=None,
        kendall_tau=None,
        ci_coverage_pct=None,
        sample_count=0,
        noise_floor_pct=6.0,
        source="NVIDIA Blackwell datasheet + sustained TDP derating model",
        verified_at=None,
        notes="Analytical Blackwell sm_100a curve; bare-metal verify_gpu.py sweep pending.",
    ),
    "h100": CalibrationPack(
        pack_id="h100-sxm5-analytical-v0",
        gpu_key="h100",
        gpu_name=SPECS["h100"].name,
        arch=SPECS["h100"].arch,
        status="analytical_pending_calibration",
        pytorch_version="any",
        cuda_version="12.4+",
        driver_version="550+",
        validated_mape_pct=None,
        median_ape_pct=None,
        kendall_tau=None,
        ci_coverage_pct=None,
        sample_count=0,
        noise_floor_pct=6.0,
        source="Hopper GH100 die model scaled to 3.35 TB/s HBM3",
        verified_at=None,
        notes="Shares Hopper GH100 SM/L2 constants with H200; bare-metal verify_gpu.py sweep pending.",
    ),
    "a100": CalibrationPack(
        pack_id="a100-sxm4-analytical-v0",
        gpu_key="a100",
        gpu_name=SPECS["a100"].name,
        arch=SPECS["a100"].arch,
        status="analytical_pending_calibration",
        pytorch_version="any",
        cuda_version="12.1+",
        driver_version="535+",
        validated_mape_pct=None,
        median_ape_pct=None,
        kendall_tau=None,
        ci_coverage_pct=None,
        sample_count=0,
        noise_floor_pct=6.0,
        source="NVIDIA Ampere sm_80 datasheet + sustained TDP model",
        verified_at=None,
        notes="Analytical Ampere curve; bare-metal verify_gpu.py sweep pending.",
    ),
    "l40s": CalibrationPack(
        pack_id="l40s-pcie-analytical-v0",
        gpu_key="l40s",
        gpu_name=SPECS["l40s"].name,
        arch=SPECS["l40s"].arch,
        status="analytical_pending_calibration",
        pytorch_version="any",
        cuda_version="12.1+",
        driver_version="535+",
        validated_mape_pct=None,
        median_ape_pct=None,
        kendall_tau=None,
        ci_coverage_pct=None,
        sample_count=0,
        noise_floor_pct=6.0,
        source="NVIDIA Ada Lovelace sm_89 datasheet + sustained TDP model",
        verified_at=None,
        notes="Analytical Ada PCIe curve; bare-metal verify_gpu.py sweep pending.",
    ),
}


def list_calibration_packs() -> list[CalibrationPack]:
    """Return all built-in calibration packs in canonical SKU order."""
    order = ("b200", "h200", "h100", "a100", "l40s")
    return [BUILTIN_CALIBRATION_PACKS[k] for k in order if k in BUILTIN_CALIBRATION_PACKS]


def get_calibration_pack(gpu_key: str) -> CalibrationPack:
    key = gpu_key.lower()
    if key not in BUILTIN_CALIBRATION_PACKS:
        raise ValueError(f"Unknown GPU key '{gpu_key}'. Choose from: {', '.join(BUILTIN_CALIBRATION_PACKS.keys())}")
    return BUILTIN_CALIBRATION_PACKS[key]


def summarize_receipt_as_pack(receipt_path: Path | str, gpu_key: str = "h200") -> dict[str, Any]:
    """Inspect a verify_gpu.py / verify_h200.py JSON receipt and extract stack provenance."""
    p = Path(receipt_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    meta = data.get("machine") or data.get("meta") or data.get("environment") or {}
    stack = data.get("stack") or {}
    benchmarks = data.get("benchmarks") or data.get("workloads") or data.get("measurements") or []
    return {
        "gpu_key": str(data.get("gpu_key") or gpu_key).lower(),
        "gpu_name": meta.get("gpu_name") or data.get("gpu_name") or SPECS.get(gpu_key.lower(), SPECS["h200"]).name,
        "pytorch_version": str(
            stack.get("pytorch")
            or meta.get("torch_version")
            or meta.get("pytorch_version")
            or "unknown"
        ),
        "cuda_version": str(
            stack.get("cuda")
            or meta.get("cuda_version")
            or meta.get("cuda")
            or "unknown"
        ),
        "driver_version": str(
            stack.get("driver")
            or meta.get("driver_version")
            or meta.get("driver")
            or "unknown"
        ),
        "receipt_file": str(p),
        "sample_count": len(benchmarks),
    }
