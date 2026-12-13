"""8xH200 LLM Serving Workload Simulator (Muse Spark Open & MoE/Dense LLMs).

Grounded directly in:
- `serving/research/ceiling_physics_v2_2026-11-13.md`
- `serving/harness/score_model.py` (reproduces judge score to 0.4%)
- `serving/research/simulation_data_audit_2026-11-20.md` (1.7x proxy-to-judge divisor,
  real vs uniform routing popularity, EP straggler variance model).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from .hardware import H200_SXM, H200Spec

RUNGS = (1, 4, 16, 32)

# Calibrated stock frontier points from OKC scored judge runs (ceiling_physics_v2 §3)
STOCK_FRONTIER = {
    1: (106.0, 6503.9),
    4: (45.5, 9964.1),
    16: (15.5, 12317.8),
    32: (8.8, 12950.0),
}


@dataclass
class ServingSimConfig:
    """Configurable 8xH200 serving optimization stack."""

    name: str = "FGHIL+SR+D1+G5 (measured stack)"
    num_gpus: int = 8
    expert_hbm_eff: float = 0.62  # 0.57-0.66 now; 0.85 practical
    dense_hbm_eff: float = 0.45  # 0.36 now; 0.70 practical
    routing_placement: bool = False  # Lever P: static placement + 8 hot replicas
    overlap_collectives: bool = False  # Lever L1: two-microbatch overlap
    fuse_glue: bool = False  # Lever G4b/G6/C: glue fusion
    delayer_mfs12: bool = False  # Flag --min-free-slots-delay 12 (kb32 2.2 -> 7.3)
    warm_non_forward_ms: float = 85.0  # 85 ms now; 15 ms practical (Lever N)
    acceptance_len: float = 4.3  # Speculative decode accepted tokens / step
    node_class: str = "normal"  # "normal" or "slow" (~10% slower Modal node)


@dataclass
class ServingRungResult:
    concurrency: int
    decode_step_ms: float
    cold_chunk_ms: float
    warm_forward_ms: float
    wall_s: float
    tok_s_per_gpu: float
    tok_s_per_user: float
    ratio_vs_stock: float
    decode_breakdown_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class ServingSimReport:
    config_name: str
    score: float
    practical_ceiling: float
    hard_rules_ceiling: float
    hard_physics_ceiling: float
    pct_of_practical: float
    rungs: list[ServingRungResult]
    cold_chunk_breakdown_ms: dict[str, float]
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_name": self.config_name,
            "score": round(self.score, 3),
            "ceilings": {
                "practical": self.practical_ceiling,
                "hard_under_rules": self.hard_rules_ceiling,
                "hard_physics": self.hard_physics_ceiling,
                "pct_of_practical": round(self.pct_of_practical, 1),
            },
            "cold_chunk_breakdown_ms": {k: round(v, 1) for k, v in self.cold_chunk_breakdown_ms.items()},
            "rungs": [
                {
                    "concurrency": r.concurrency,
                    "decode_step_ms": round(r.decode_step_ms, 2),
                    "cold_chunk_ms": round(r.cold_chunk_ms, 1),
                    "warm_forward_ms": round(r.warm_forward_ms, 1),
                    "wall_s": round(r.wall_s, 1),
                    "tok_s_per_gpu": round(r.tok_s_per_gpu, 1),
                    "tok_s_per_user": round(r.tok_s_per_user, 1),
                    "ratio_vs_stock": round(r.ratio_vs_stock, 3),
                    "decode_breakdown_ms": {k: round(v, 2) for k, v in r.decode_breakdown_ms.items()},
                }
                for r in self.rungs
            ],
            "notes": self.notes,
        }


def translate_proxy_to_judge(proxy_gain_pct: float, hw: H200Spec = H200_SXM) -> dict[str, Any]:
    """Apply the empirical 1.7x log-scale proxy-to-judge divisor (plan §2 & §6)."""
    if proxy_gain_pct <= -99.0:
        return {"proxy_gain_pct": proxy_gain_pct, "expected_judge_gain_pct": -99.0, "trustworthy": False}
    log_proxy = math.log1p(proxy_gain_pct / 100.0)
    log_judge = log_proxy / hw.proxy_to_judge_divisor
    judge_pct = math.expm1(log_judge) * 100.0
    # 95% CI reflecting ~2.5% judge node/check noise
    lo = judge_pct - 2.5
    hi = judge_pct + 2.5
    trustworthy = abs(proxy_gain_pct) >= 5.0
    return {
        "proxy_gain_pct": round(proxy_gain_pct, 2),
        "expected_judge_gain_pct": round(judge_pct, 2),
        "judge_ci_95_pct": [round(lo, 2), round(hi, 2)],
        "divisor": hw.proxy_to_judge_divisor,
        "trustworthy": trustworthy,
        "warning": None if trustworthy else "Proxy gain < 5%: sign is unreliable at c1/c4 (serving audit §3.1).",
    }


def simulate_serving_8xh200(cfg: ServingSimConfig, hw: H200Spec = H200_SXM) -> ServingSimReport:
    """Simulate 8xH200 Muse Spark Open serving across c1, c4, c16, c32 concurrencies."""
    node_mult = hw.slow_node_multiplier if cfg.node_class == "slow" else 1.0

    # 1. Cold 16k prefill chunk (ms), grounded in ceiling_physics_v2 §2(b)
    exp_cold = 103.0 / max(min(cfg.expert_hbm_eff + 0.21, 0.90), 0.30)  # ~124 ms now, 121 practical
    straggler_cold = 12.0 if cfg.routing_placement else 74.0
    comm_cold = 25.0 if cfg.overlap_collectives else 128.0
    dense_cold = 74.0 / max(min(cfg.dense_hbm_eff + 0.35, 0.95), 0.45)  # ~92 ms now, 78 practical
    fa3_cold = 71.0  # Fixed outside patch
    tail_cold = 35.0 if cfg.fuse_glue else 75.0
    norms_cold = 20.0 if cfg.fuse_glue else 40.0
    gaps_cold = 5.0
    cold_chunk_ms = (exp_cold + straggler_cold + comm_cold + dense_cold + fa3_cold + tail_cold + norms_cold + gaps_cold) * node_mult
    cold_brk = {
        "nvfp4_experts": exp_cold * node_mult,
        "ep_straggler_wait": straggler_cold * node_mult,
        "collectives_exposed": comm_cold * node_mult,
        "dense_gemms": dense_cold * node_mult,
        "fa3_attention": fa3_cold * node_mult,
        "per_forward_tail": tail_cold * node_mult,
        "norms_glue": norms_cold * node_mult,
        "gaps": gaps_cold * node_mult,
    }

    # 2. Warm forward (753 new tokens on ~80k prefix), ceiling_physics_v2 §2(c)
    warm_gpu_ms = (
        11.3 / max(min(cfg.expert_hbm_eff + 0.10, 0.85), 0.35)
        + 1.5  # bf16 experts
        + 11.0  # FA3
        + (2.0 if cfg.routing_placement else 9.3)  # AR + straggler
        + (4.6 if cfg.dense_hbm_eff >= 0.65 else 16.0)  # dense
        + (2.0 if cfg.fuse_glue else 7.0)  # glue
    ) * node_mult
    warm_total_kb1_ms = warm_gpu_ms + cfg.warm_non_forward_ms

    # 3. Decode steps per concurrency, ceiling_physics_v2 §2(a)
    # Real-popularity hard expert byte floors (ms): c1=1.91, c4=4.15, c16=6.84, c32=7.73
    exp_hard_ms = {1: 1.91, 4: 4.15, 16: 6.84, 32: 7.73}
    bf16_exp_hard = {1: 0.23, 4: 0.49, 16: 0.80, 32: 0.90}
    fa3_ms = {1: 1.16, 4: 1.59, 16: 2.60, 32: 4.00}
    ar_ms = {1: 0.64, 4: 0.76, 16: 1.45, 32: 2.10}
    kb_map = {1: 1.0, 4: 1.0, 16: 1.5, 32: 7.3 if cfg.delayer_mfs12 else 2.2}

    # Reference calibrated scored stack walls (ceiling_physics_v2 §3)
    ref_walls = {1: 14.6, 4: 31.3, 16: 81.7, 32: 141.3}
    ref_ratios = {1: 2.06, 4: 2.26, 16: 2.44, 32: 2.37}

    rungs: list[ServingRungResult] = []
    for c in RUNGS:
        e_ms = exp_hard_ms[c] / max(min(cfg.expert_hbm_eff, 0.88), 0.30)
        b_ms = bf16_exp_hard[c] / max(min(cfg.expert_hbm_eff + 0.1, 0.88), 0.35)
        strag_factor = (0.35 if c == 1 else 0.20 if c == 4 else 0.14) if cfg.routing_placement else (0.50 if c == 1 else 0.36 if c == 4 else 0.24)
        strag_ms = e_ms * strag_factor
        dense_hard = 0.93 if c <= 4 else 1.45
        d_ms = dense_hard / max(min(cfg.dense_hbm_eff, 0.78), 0.30)
        glue_ms = (1.20 if c == 1 else 1.40 if c == 4 else 1.90) if cfg.fuse_glue else (3.72 if c == 1 else 3.82 if c == 4 else 4.20)
        draft_ms = 0.65 if cfg.fuse_glue else 0.95
        bubbles_ms = 0.50 if cfg.fuse_glue else 0.93
        overlap_ms = -2.02 if c == 1 else -2.53 if c == 4 else -2.10

        raw_step = (e_ms + b_ms + strag_ms + d_ms + fa3_ms[c] + ar_ms[c] + glue_ms + draft_ms + bubbles_ms + overlap_ms) * node_mult
        # Host busy floor at c1 (~8.45 ms)
        step_ms = max(raw_step, 8.45 if c == 1 else 4.5)

        # Exact serial rung-wall model (ceiling_physics_v2 §3):
        # wall = c * (cold_prompt + 13 * warm(kb) / kb) + (3080 / accept) * step
        kb = kb_map[c]
        cold_prompt_s = 4.53 * (cold_chunk_ms / 1000.0)
        warm_per_ext_s = (warm_gpu_ms / max(kb, 1.0) + cfg.warm_non_forward_ms / max(kb, 1.0)) / 1000.0
        cold_term_s = c * cold_prompt_s
        warm_term_s = c * 13.0 * warm_per_ext_s
        decode_term_s = (3080.0 / max(cfg.acceptance_len, 1.0)) * (step_ms / 1000.0)
        wall_s = cold_term_s + warm_term_s + decode_term_s

        # Ratio scales inversely with wall vs calibrated reference stack
        scale = ref_walls[c] / max(wall_s, 0.5)
        ratio = ref_ratios[c] * scale
        stock_u, stock_t = STOCK_FRONTIER[c]
        tok_s_gpu = stock_t * ratio
        tok_s_user = stock_u * ratio

        rungs.append(
            ServingRungResult(
                concurrency=c,
                decode_step_ms=step_ms,
                cold_chunk_ms=cold_chunk_ms,
                warm_forward_ms=warm_total_kb1_ms,
                wall_s=wall_s,
                tok_s_per_gpu=tok_s_gpu,
                tok_s_per_user=tok_s_user,
                ratio_vs_stock=ratio,
                decode_breakdown_ms={
                    "nvfp4_experts": e_ms * node_mult,
                    "ep_straggler": strag_ms * node_mult,
                    "bf16_experts": b_ms * node_mult,
                    "dense_gemm": d_ms * node_mult,
                    "fa3_kv": fa3_ms[c] * node_mult,
                    "ar_transport": ar_ms[c] * node_mult,
                    "glue_draft_bubbles": (glue_ms + draft_ms + bubbles_ms) * node_mult,
                    "pdl_overlap": overlap_ms * node_mult,
                },
            )
        )

    score = sum(r.ratio_vs_stock for r in rungs) / len(rungs)
    practical = 4.90
    notes = [
        f"Score {score:.3f}x = {(score/practical)*100:.1f}% of the 4.90x practical H200 ceiling.",
        "Real routing popularity cuts decode expert bytes 25-43% vs uniform iid routing.",
    ]
    if cfg.node_class == "slow":
        notes.append("Slow bimodal Modal node class (~10% penalty) active.")
    return ServingSimReport(
        config_name=cfg.name,
        score=score,
        practical_ceiling=practical,
        hard_rules_ceiling=7.39,
        hard_physics_ceiling=9.82,
        pct_of_practical=(score / practical) * 100.0,
        rungs=rungs,
        cold_chunk_breakdown_ms=cold_brk,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Serving Simulator v2: Continuous-Batching vLLM / SGLang SLA Envelope
# ---------------------------------------------------------------------------


@dataclass
class ServingSlaPoint:
    concurrency: int
    fits_kv_cache: bool
    kv_cache_gb: float
    total_vram_gb: float
    ttft_ms: float
    tpot_ms: float
    tok_s_per_user: float
    total_tok_s: float
    cost_per_1m_output_tokens_usd: float
    sla_met: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "concurrency": self.concurrency,
            "fits_kv_cache": self.fits_kv_cache,
            "kv_cache_gb": round(self.kv_cache_gb, 2),
            "total_vram_gb": round(self.total_vram_gb, 2),
            "ttft_ms": round(self.ttft_ms, 1),
            "tpot_ms": round(self.tpot_ms, 2),
            "tok_s_per_user": round(self.tok_s_per_user, 1),
            "total_tok_s": round(self.total_tok_s, 1),
            "cost_per_1m_output_tokens_usd": round(self.cost_per_1m_output_tokens_usd, 3),
            "sla_met": self.sla_met,
        }


@dataclass
class ServingSlaReport:
    model_name: str
    gpu_key: str
    gpu_name: str
    tp: int
    dtype: str
    kv_dtype: str
    prompt_len: int
    output_len: int
    engine: str
    weights_gb: float
    runtime_overhead_gb: float
    available_kv_gb: float
    usable_vram_gb: float
    kv_per_req_gb: float
    max_concurrent_before_oom: int
    max_sla_concurrency: int
    total_hourly_usd: float
    max_ttft_ms: float | None
    max_tpot_ms: float | None
    sweep: list[ServingSlaPoint]
    verdict: str
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model_name,
            "gpu_key": self.gpu_key,
            "gpu_name": self.gpu_name,
            "tp": self.tp,
            "dtype": self.dtype,
            "kv_dtype": self.kv_dtype,
            "prompt_len": self.prompt_len,
            "output_len": self.output_len,
            "engine": self.engine,
            "memory_gb": {
                "weights": round(self.weights_gb, 2),
                "runtime_overhead": round(self.runtime_overhead_gb, 2),
                "available_kv": round(self.available_kv_gb, 2),
                "kv_per_request": round(self.kv_per_req_gb, 3),
                "total_capacity": round(self.usable_vram_gb, 1),
            },
            "max_concurrent_before_oom": self.max_concurrent_before_oom,
            "max_sla_concurrency": self.max_sla_concurrency,
            "total_hourly_usd": round(self.total_hourly_usd, 2),
            "sla_targets": {"max_ttft_ms": self.max_ttft_ms, "max_tpot_ms": self.max_tpot_ms},
            "sweep": [p.to_dict() for p in self.sweep],
            "verdict": self.verdict,
            "notes": self.notes,
        }


def simulate_llm_serving_sla(
    model_name: str = "llama-3-70b",
    gpu_key: str = "h200",
    tp: int = 1,
    dtype: str | None = None,
    kv_dtype: str = "fp8",
    prompt_len: int = 4096,
    output_len: int = 512,
    engine: str = "vllm",
    concurrencies: tuple[int, ...] | list[int] = (1, 4, 8, 16, 32, 64, 128),
    max_ttft_ms: float | None = 1000.0,
    max_tpot_ms: float | None = 50.0,
    gpu_utilization: float = 0.90,
    hourly_rate_per_gpu: float | None = None,
    params_b: float | None = None,
) -> ServingSlaReport:
    """Continuous-batching LLM serving SLA simulator (vLLM / SGLang).

    Models weights + PagedAttention KV-cache OOM cliff, chunked-prefill TTFT,
    decode TPOT (HBM weight + KV streaming + TP AllReduce), and $/1M output tokens.
    """
    from .advisor import resolve_model
    from .analytical import simulate_allreduce, simulate_attention, simulate_gemm
    from .hardware import DEFAULT_HOURLY_RATES, SPECS

    gk = gpu_key.lower()
    if gk not in SPECS:
        raise ValueError(f"Unsupported GPU '{gpu_key}'. Choose from: {', '.join(SPECS.keys())}")
    hw = SPECS[gk]
    tp_n = max(1, int(tp))
    model = resolve_model(model_name, params_b=params_b)
    w_dtype = (dtype or model.default_dtype).lower()
    kv_dt = kv_dtype.lower()

    w_bytes_per_param = hw.dtype_bytes(w_dtype)
    kv_bytes_per_elem = hw.dtype_bytes(kv_dt)

    weights_gb = (model.params_b * 1e9 * w_bytes_per_param) / 1e9
    total_vram_cap = hw.hbm_capacity_gb * tp_n * max(0.5, min(0.95, gpu_utilization))
    # CUDA context + activations + PagedAttention block tables (~2.5 GB/GPU + 6% weight overhead)
    runtime_overhead_gb = 2.5 * tp_n + weights_gb * 0.06
    available_kv_gb = max(0.0, total_vram_cap - weights_gb - runtime_overhead_gb)

    seq_total = max(1, int(prompt_len) + int(output_len))
    # 2 (K & V) * n_layers * n_kv_heads * head_dim * seq_total * kv_bytes_per_elem
    kv_per_req_bytes = 2.0 * model.n_layers * model.n_kv_heads * model.head_dim * seq_total * kv_bytes_per_elem
    kv_per_req_gb = kv_per_req_bytes / 1e9
    max_before_oom = int(available_kv_gb // kv_per_req_gb) if (available_kv_gb > 0 and kv_per_req_gb > 0) else 0

    rate = hourly_rate_per_gpu if hourly_rate_per_gpu is not None else DEFAULT_HOURLY_RATES.get(gk, 3.0)
    total_hourly = rate * tp_n

    # Engine runtime overhead factor (SGLang slightly lower Python scheduling overhead than stock vLLM)
    sched_overhead_ms = 1.4 if engine.lower() == "sglang" else 2.2

    # Base single-request prefill time (compute + attention across all layers, split across TP)
    active_weights_per_gpu_bytes = (model.active_params_b * 1e9 * w_bytes_per_param) / tp_n
    prefill_flops_per_gpu = (2.0 * model.active_params_b * 1e9 * prompt_len) / tp_n
    sustained_tflops = hw.effective_tflops(w_dtype, sustained=True)
    # Use real GEMM model for a representative MLP projection to capture tile/wave efficiency
    rep_gemm = simulate_gemm(
        m=min(prompt_len, 4096),
        n=max(256, model.inter_dim // tp_n),
        k=model.hidden_dim,
        dtype=w_dtype,
        hw=hw,
    )
    prefill_eff = max(0.35, min(0.95, rep_gemm.sol_efficiency))
    prefill_compute_ms = (prefill_flops_per_gpu / max(sustained_tflops * 1e12 * prefill_eff, 1e9)) * 1e3
    prefill_attn = simulate_attention(
        batch=1,
        q_len=prompt_len,
        kv_len=prompt_len,
        n_q_heads=max(1, model.n_q_heads // tp_n),
        n_kv_heads=max(1, model.n_kv_heads // tp_n),
        head_dim=model.head_dim,
        dtype=w_dtype,
        kv_dtype=kv_dt,
        hw=hw,
    )
    prefill_attn_ms = (prefill_attn.predicted_us * model.n_layers) / 1e3
    ar_prefill_ms = 0.0
    if tp_n > 1:
        ar_p = simulate_allreduce(
            msg_bytes=int(prompt_len * model.hidden_dim * 2),
            num_gpus=tp_n,
            hw=hw,
        )
        # 2 AllReduces per layer (after attention + after MLP)
        ar_prefill_ms = (ar_p.predicted_us * 2.0 * model.n_layers) / 1e3
    base_prefill_ms = prefill_compute_ms + prefill_attn_ms + ar_prefill_ms + sched_overhead_ms

    # Sweep concurrency
    sweep: list[ServingSlaPoint] = []
    max_sla_c = 0
    for c in sorted({max(1, int(x)) for x in concurrencies}):
        kv_gb = kv_per_req_gb * c
        total_vram = weights_gb + runtime_overhead_gb + kv_gb
        fits_kv = (weights_gb + runtime_overhead_gb < total_vram_cap) and (c <= max_before_oom)

        # Decode step latency (TPOT): stream active weights once + read KV cache for c active users
        kv_step_bytes_per_gpu = (kv_per_req_bytes * c * 0.70) / tp_n  # average active context ~70% full
        total_step_bytes = active_weights_per_gpu_bytes + kv_step_bytes_per_gpu
        bw_tb_s = hw.cold_hbm_bw_tb_s(total_step_bytes) * 0.84  # practical continuous-batching HBM efficiency
        hbm_step_ms = (total_step_bytes / max(bw_tb_s * 1e12, 1e9)) * 1e3

        # Compute floor when batch c becomes large enough to cross the ridge point
        decode_flops_per_gpu = (2.0 * model.active_params_b * 1e9 * c) / tp_n
        comp_step_ms = (decode_flops_per_gpu / max(sustained_tflops * 1e12 * 0.72, 1e9)) * 1e3

        ar_decode_ms = 0.0
        if tp_n > 1:
            ar_d = simulate_allreduce(
                msg_bytes=int(c * model.hidden_dim * 2),
                num_gpus=tp_n,
                hw=hw,
            )
            ar_decode_ms = (ar_d.predicted_us * 2.0 * model.n_layers) / 1e3

        tpot_ms = max(hbm_step_ms, comp_step_ms) + ar_decode_ms + sched_overhead_ms
        # Continuous-batching chunked prefill queuing increases TTFT smoothly with concurrency
        ttft_ms = base_prefill_ms * (1.0 + 0.045 * max(0, c - 1)) + tpot_ms * min(c, 8) * 0.35

        tok_s_user = 1000.0 / max(tpot_ms, 0.1)
        total_tok_s = tok_s_user * c
        cost_1m_out = (1e6 / max(total_tok_s * 3600.0, 1.0)) * total_hourly

        sla_ok = fits_kv
        if max_ttft_ms is not None and ttft_ms > max_ttft_ms:
            sla_ok = False
        if max_tpot_ms is not None and tpot_ms > max_tpot_ms:
            sla_ok = False
        if sla_ok and c > max_sla_c:
            max_sla_c = c

        sweep.append(
            ServingSlaPoint(
                concurrency=c,
                fits_kv_cache=fits_kv,
                kv_cache_gb=kv_gb,
                total_vram_gb=total_vram,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                tok_s_per_user=tok_s_user,
                total_tok_s=total_tok_s,
                cost_per_1m_output_tokens_usd=cost_1m_out,
                sla_met=sla_ok,
            )
        )

    notes = [
        f"PagedAttention KV budget: {available_kv_gb:.1f} GB available ({kv_per_req_gb:.3f} GB/req at {seq_total} ctx, {kv_dt.upper()}).",
        f"KV-cache OOM cliff: up to {max_before_oom} concurrent requests before eviction/OOM.",
    ]
    if hw.calibration_status not in ("bare_metal_blind_validated", "bare_metal_calibrated"):
        notes.append(f"{hw.name} uses analytical curve pending bare-metal verify_gpu.py calibration.")

    if max_before_oom == 0:
        verdict = (
            f"OOM: {model.name} ({w_dtype.upper()}, {weights_gb:.1f} GB weights) does not fit on "
            f"{tp_n}x {gk.upper()} ({total_vram_cap:.1f} GB usable). Increase --tp or quantize weights."
        )
    elif max_sla_c > 0:
        best_pt = next(p for p in reversed(sweep) if p.concurrency == max_sla_c)
        verdict = (
            f"PASS up to {max_sla_c} concurrent users on {tp_n}x {gk.upper()} ({engine}): "
            f"TTFT {best_pt.ttft_ms:.0f} ms, TPOT {best_pt.tpot_ms:.1f} ms ({best_pt.tok_s_per_user:.1f} tok/s/user), "
            f"${best_pt.cost_per_1m_output_tokens_usd:.3f}/1M output tok."
        )
    else:
        first_fit = next((p for p in sweep if p.fits_kv_cache), sweep[0])
        verdict = (
            f"SLA MISSED on {tp_n}x {gk.upper()} (fits up to {max_before_oom} users, "
            f"but c=1 TTFT={first_fit.ttft_ms:.0f} ms, TPOT={first_fit.tpot_ms:.1f} ms). Increase --tp or relax SLA."
        )

    return ServingSlaReport(
        model_name=model.name,
        gpu_key=gk,
        gpu_name=hw.name,
        tp=tp_n,
        dtype=w_dtype,
        kv_dtype=kv_dt,
        prompt_len=prompt_len,
        output_len=output_len,
        engine=engine,
        weights_gb=weights_gb,
        runtime_overhead_gb=runtime_overhead_gb,
        available_kv_gb=available_kv_gb,
        usable_vram_gb=total_vram_cap,
        kv_per_req_gb=kv_per_req_gb,
        max_concurrent_before_oom=max_before_oom,
        max_sla_concurrency=max_sla_c,
        total_hourly_usd=total_hourly,
        max_ttft_ms=max_ttft_ms,
        max_tpot_ms=max_tpot_ms,
        sweep=sweep,
        verdict=verdict,
        notes=notes,
    )
