"""Cross-GPU Cost & Latency Pareto Advisor (`gpudyno advise`).

Evaluates any PyTorch, Triton, or CUDA file across the supported NVIDIA fleet
(B200, H200, H100, A100, L40S) on CPU without renting hardware:
- Computes single-GPU VRAM fit vs minimum GPU count needed
- Predicts per-step latency (95% CI), Speed-of-Light efficiency, and bottleneck per SKU
- Computes hourly cost, cost per 1M steps, and total run cost
- Identifies the Pareto frontier (non-dominated on latency and cost)
- Recommends the best SKU for cost or latency subject to optional SLA caps
- Surfaces calibration provenance honestly (bare-metal validated vs analytical)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .calibration_packs import BUILTIN_CALIBRATION_PACKS
from .dryrun import dryrun_file
from .hardware import DEFAULT_HOURLY_RATES, SPECS
from .sol import analyze_sol_headroom

DEFAULT_ADVISE_GPUS = ("b200", "h200", "h100", "a100", "l40s")


@dataclass
class GpuAdviceOption:
    gpu_key: str
    gpu_name: str
    arch: str
    calibration_status: str
    vram_gb: float
    hbm_capacity_gb: float
    fits_single_gpu: bool
    min_gpus: int
    total_vram_gb: float
    step_us: float
    ci_low_us: float
    ci_high_us: float
    overall_sol_pct: float
    primary_bottleneck: str
    steps_per_sec: float
    hourly_rate_per_gpu_usd: float
    total_hourly_usd: float
    cost_per_1m_steps_usd: float
    cost_for_steps_usd: float
    pareto_optimal: bool = False
    sla_met: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "gpu_key": self.gpu_key,
            "gpu_name": self.gpu_name,
            "arch": self.arch,
            "calibration_status": self.calibration_status,
            "vram_gb": round(self.vram_gb, 3),
            "hbm_capacity_gb": self.hbm_capacity_gb,
            "fits_single_gpu": self.fits_single_gpu,
            "min_gpus": self.min_gpus,
            "total_vram_gb": round(self.total_vram_gb, 1),
            "step_us": round(self.step_us, 2),
            "ci_95_us": [round(self.ci_low_us, 2), round(self.ci_high_us, 2)],
            "overall_sol_pct": round(self.overall_sol_pct, 1),
            "primary_bottleneck": self.primary_bottleneck,
            "steps_per_sec": round(self.steps_per_sec, 1),
            "hourly_rate_per_gpu_usd": round(self.hourly_rate_per_gpu_usd, 2),
            "total_hourly_usd": round(self.total_hourly_usd, 2),
            "cost_per_1m_steps_usd": round(self.cost_per_1m_steps_usd, 3),
            "cost_for_steps_usd": round(self.cost_for_steps_usd, 4),
            "pareto_optimal": self.pareto_optimal,
            "sla_met": self.sla_met,
        }


@dataclass
class FleetAdviceReport:
    file_path: str
    status: str  # "OK" | "CRASH_DETECTED"
    trace_mode: str
    dtype: str
    backward: bool
    steps: int
    optimize: str  # "cost" | "latency"
    vram_gb: float
    vram_breakdown_gb: dict[str, float]
    options: list[GpuAdviceOption]
    recommended_gpu: str | None
    pareto_gpus: list[str]
    savings_vs_h200_pct: float | None
    verdict: str
    crash: dict[str, str | None] | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file_path,
            "status": self.status,
            "trace_mode": self.trace_mode,
            "dtype": self.dtype,
            "backward": self.backward,
            "steps": self.steps,
            "optimize": self.optimize,
            "vram_gb": round(self.vram_gb, 3),
            "vram_breakdown_gb": {k: round(v, 3) for k, v in self.vram_breakdown_gb.items()},
            "recommended_gpu": self.recommended_gpu,
            "pareto_gpus": self.pareto_gpus,
            "savings_vs_h200_pct": round(self.savings_vs_h200_pct, 1) if self.savings_vs_h200_pct is not None else None,
            "verdict": self.verdict,
            "crash": self.crash,
            "options": [o.to_dict() for o in self.options],
            "notes": self.notes,
        }


def advise_file(
    file_path: Path | str,
    dtype: str = "bf16",
    gpus: tuple[str, ...] | list[str] = DEFAULT_ADVISE_GPUS,
    steps: int = 1000,
    backward: bool = False,
    batch: int | None = None,
    seq: int | None = None,
    input_shape: str | None = None,
    entry: str | None = None,
    ast_only: bool = False,
    optimize: str = "cost",
    max_latency_ms: float | None = None,
    max_hourly_usd: float | None = None,
    hourly_rates: dict[str, float] | None = None,
) -> FleetAdviceReport:
    """Evaluate a PyTorch/Triton/CUDA workload across multiple GPUs and pick the Pareto winner."""
    rates = dict(DEFAULT_HOURLY_RATES)
    if hourly_rates:
        for k, v in hourly_rates.items():
            rates[k.lower()] = float(v)

    valid_gpus: list[str] = []
    for g in gpus:
        gk = g.lower()
        if gk not in SPECS:
            raise ValueError(f"Unsupported GPU '{g}'. Choose from: {', '.join(SPECS.keys())}")
        if gk not in valid_gpus:
            valid_gpus.append(gk)
    if not valid_gpus:
        valid_gpus = list(DEFAULT_ADVISE_GPUS)

    opt_mode = optimize.lower()
    if opt_mode not in ("cost", "latency"):
        raise ValueError("optimize must be 'cost' or 'latency'.")

    options: list[GpuAdviceOption] = []
    trace_mode = "pytorch_faketensor"
    vram_gb = 0.0
    vram_breakdown: dict[str, float] = {}
    notes: list[str] = []

    for gk in valid_gpus:
        hw = SPECS[gk]
        rate = rates.get(gk, 3.0)
        rep = dryrun_file(
            file_path,
            dtype=dtype,
            batch=batch,
            seq=seq,
            input_shape=input_shape,
            steps=steps,
            backward=backward,
            entry=entry,
            ast_only=ast_only,
            rate_per_hr=rate,
            hw=hw,
        )
        trace_mode = rep.trace_mode
        if rep.status == "CRASH_DETECTED":
            return FleetAdviceReport(
                file_path=rep.file_path,
                status="CRASH_DETECTED",
                trace_mode=rep.trace_mode,
                dtype=dtype,
                backward=backward,
                steps=steps,
                optimize=opt_mode,
                vram_gb=rep.vram_gb,
                vram_breakdown_gb=rep.vram_breakdown_gb,
                options=[],
                recommended_gpu=None,
                pareto_gpus=[],
                savings_vs_h200_pct=None,
                verdict=f"Fix runtime crash ({rep.crash_type}: {rep.crash_message}) before choosing GPUs.",
                crash={
                    "type": rep.crash_type,
                    "message": rep.crash_message,
                    "location": rep.crash_location,
                },
                notes=rep.notes,
            )

        vram_gb = rep.vram_gb
        vram_breakdown = rep.vram_breakdown_gb
        sol_rep = analyze_sol_headroom(rep, hw=hw)

        safe_cap = hw.hbm_capacity_gb * 0.94
        fits_one = rep.vram_gb <= safe_cap
        # Minimum power-of-two GPUs required if workload exceeds single-GPU memory
        if fits_one:
            min_gpus = 1
        else:
            raw_n = max(2, math.ceil(rep.vram_gb / max(safe_cap * 0.90, 1.0)))
            min_gpus = 2 ** math.ceil(math.log2(raw_n))

        # Apply modest multi-GPU TP/FSDP scaling efficiency when min_gpus > 1
        if min_gpus == 1:
            eff_step_us = max(rep.total_us, 0.1)
            ci_lo = rep.ci_low_us
            ci_hi = rep.ci_high_us
        else:
            # NVLink GPUs scale well (~0.84 efficiency per doubling), PCIe L40S pays a steeper comms tax
            comm_eff = 0.72 if hw.nvlink_bw_gb_s < 100.0 else 0.86
            speedup = min_gpus ** math.log2(2.0 * comm_eff)
            eff_step_us = max(rep.total_us / max(speedup, 1.0), 0.1)
            ci_lo = max(0.1, rep.ci_low_us / max(speedup, 1.0))
            ci_hi = rep.ci_high_us / max(speedup, 1.0)

        steps_per_sec = 1e6 / eff_step_us
        total_hourly = rate * min_gpus
        hours_per_1m = (eff_step_us * 1e6) / 3.6e9
        cost_per_1m = hours_per_1m * total_hourly
        cost_for_steps = ((eff_step_us * steps) / 3.6e9) * total_hourly

        sla_ok = True
        if max_latency_ms is not None and (eff_step_us / 1000.0) > max_latency_ms:
            sla_ok = False
        if max_hourly_usd is not None and total_hourly > max_hourly_usd:
            sla_ok = False

        pack = BUILTIN_CALIBRATION_PACKS.get(gk)
        cal_status = pack.status if pack else hw.calibration_status

        options.append(
            GpuAdviceOption(
                gpu_key=gk,
                gpu_name=hw.name,
                arch=hw.arch,
                calibration_status=cal_status,
                vram_gb=rep.vram_gb,
                hbm_capacity_gb=hw.hbm_capacity_gb,
                fits_single_gpu=fits_one,
                min_gpus=min_gpus,
                total_vram_gb=hw.hbm_capacity_gb * min_gpus,
                step_us=eff_step_us,
                ci_low_us=ci_lo,
                ci_high_us=ci_hi,
                overall_sol_pct=sol_rep.overall_sol_pct,
                primary_bottleneck=rep.primary_bottleneck,
                steps_per_sec=steps_per_sec,
                hourly_rate_per_gpu_usd=rate,
                total_hourly_usd=total_hourly,
                cost_per_1m_steps_usd=cost_per_1m,
                cost_for_steps_usd=cost_for_steps,
                sla_met=sla_ok,
            )
        )

    # Compute Pareto frontier on (step_us, cost_per_1m_steps_usd)
    pareto_gpus: list[str] = []
    for cand in options:
        dominated = any(
            (other.gpu_key != cand.gpu_key)
            and (other.step_us <= cand.step_us)
            and (other.cost_per_1m_steps_usd <= cand.cost_per_1m_steps_usd)
            and ((other.step_us < cand.step_us) or (other.cost_per_1m_steps_usd < cand.cost_per_1m_steps_usd))
            for other in options
        )
        cand.pareto_optimal = not dominated
        if cand.pareto_optimal:
            pareto_gpus.append(cand.gpu_key)

    eligible = [o for o in options if o.sla_met]
    pool = eligible if eligible else options
    if opt_mode == "latency":
        pool_sorted = sorted(pool, key=lambda o: (o.step_us, o.cost_per_1m_steps_usd))
    else:
        pool_sorted = sorted(pool, key=lambda o: (o.cost_per_1m_steps_usd, o.step_us))
    best = pool_sorted[0]

    h200_opt = next((o for o in options if o.gpu_key == "h200"), None)
    savings_pct: float | None = None
    if h200_opt and h200_opt.cost_per_1m_steps_usd > 0:
        savings_pct = (1.0 - best.cost_per_1m_steps_usd / h200_opt.cost_per_1m_steps_usd) * 100.0

    if not eligible and (max_latency_ms is not None or max_hourly_usd is not None):
        verdict = (
            f"No GPU met all SLA constraints. Closest option: {best.min_gpus}x {best.gpu_key.upper()} "
            f"({best.step_us / 1000.0:.2f} ms/step, ${best.total_hourly_usd:.2f}/hr, ${best.cost_per_1m_steps_usd:.2f}/1M steps)."
        )
    elif opt_mode == "latency":
        verdict = (
            f"FASTEST: {best.min_gpus}x {best.gpu_key.upper()} at {best.step_us:.1f} us/step "
            f"({best.steps_per_sec:,.0f} steps/s, ${best.total_hourly_usd:.2f}/hr, ${best.cost_per_1m_steps_usd:.2f}/1M steps)."
        )
    else:
        sav_note = (
            f" ({savings_pct:.0f}% cheaper per step than H200)"
            if savings_pct is not None and savings_pct >= 5.0 and best.gpu_key != "h200"
            else ""
        )
        verdict = (
            f"BEST COST: {best.min_gpus}x {best.gpu_key.upper()} at ${best.cost_per_1m_steps_usd:.2f}/1M steps "
            f"({best.step_us:.1f} us/step, ${best.total_hourly_usd:.2f}/hr){sav_note}."
        )

    analytical_skus = [
        o.gpu_key.upper()
        for o in options
        if o.calibration_status not in ("bare_metal_blind_validated", "bare_metal_calibrated")
    ]
    if analytical_skus:
        notes.append(
            f"Calibration note: {', '.join(analytical_skus)} curves are analytical pending bare-metal verify_gpu.py calibration."
        )
    else:
        notes.append(
            "Calibration note: All 5 SKUs are backed by bare-metal RunPod receipts "
            "(H200 blind-validated 5.03% MAPE; B200/H100/A100/L40S probe-calibrated on PyTorch 2.9.1+cu128 with held-out Llama-3 8B blocks)."
        )

    return FleetAdviceReport(
        file_path=str(Path(file_path).resolve()),
        status="OK",
        trace_mode=trace_mode,
        dtype=dtype,
        backward=backward,
        steps=steps,
        optimize=opt_mode,
        vram_gb=vram_gb,
        vram_breakdown_gb=vram_breakdown,
        options=options,
        recommended_gpu=best.gpu_key,
        pareto_gpus=pareto_gpus,
        savings_vs_h200_pct=savings_pct,
        verdict=verdict,
        notes=notes,
    )
