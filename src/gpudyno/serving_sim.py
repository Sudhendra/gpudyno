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

    # 1. Cold 16k prefill chunk (ms) — grounded in ceiling_physics_v2 §2(b)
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

    # 2. Warm forward (753 new tokens on ~80k prefix) — ceiling_physics_v2 §2(c)
    warm_gpu_ms = (
        11.3 / max(min(cfg.expert_hbm_eff + 0.10, 0.85), 0.35)
        + 1.5  # bf16 experts
        + 11.0  # FA3
        + (2.0 if cfg.routing_placement else 9.3)  # AR + straggler
        + (4.6 if cfg.dense_hbm_eff >= 0.65 else 16.0)  # dense
        + (2.0 if cfg.fuse_glue else 7.0)  # glue
    ) * node_mult
    warm_total_kb1_ms = warm_gpu_ms + cfg.warm_non_forward_ms

    # 3. Decode steps per concurrency — ceiling_physics_v2 §2(a)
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
