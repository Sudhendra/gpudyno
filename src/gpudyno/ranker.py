"""Phase 5: Candidate Ranker & Honest Same-Shape vs Cross-Shape Gate Evaluator.

Separates two fundamentally different evaluation tasks:
1. Cross-shape workload ordering (`evaluate_phase5_gate`): ordering different problem
   sizes/loads by physical speed-of-light (`sol_us`). Easy sanity check — NOT kernel ranking.
2. Same-shape candidate ranking (`evaluate_same_shape_ranking`): ordering DIFFERENT kernel
   implementations submitted for the EXACT SAME `(problem, case_name)`. Here theoretical
   `sol_us` is identical across candidates (`tau = 0.000`), honestly exposing why compile-time
   PTX/IR features + a 30-day H200 residual model are required.
"""

from __future__ import annotations

import math
import sqlite3
import statistics
from dataclasses import dataclass
from typing import Any

from .analytical import analyze_kernel_source
from .hardware import H200_SXM, H200Spec


@dataclass
class RankedCandidate:
    name: str
    predicted_score: float
    predicted_us: float | None
    sol_efficiency: float | None
    decision: str  # "TOP CANDIDATE", "PRUNE / LOWER PRIORITY", "ABSTAIN (time on H200)"
    rationale: str


@dataclass
class GateResult:
    problem: str
    num_items: int
    num_pairs: int
    kendall_tau: float
    pairwise_acc_all: float
    pairwise_acc_confident: float  # Excluding pairs within <6% noise floor
    confident_pairs: int
    abstained_pairs: int
    gate_passed: bool  # tau >= 0.5
    scope: str = "cross_shape_ordering"


@dataclass
class SameShapeAudit:
    problem: str
    num_cases: int
    candidates_per_case: int
    total_pairs: int
    median_spread_pct: float  # Real latency spread across implementations of the same shape
    sol_physics_tau: float  # Theoretical SoL is constant within a shape -> 0.000
    status: str  # "GAP" — requires PTX/IR features + residual ML trained on H200


def kendall_tau_b(x: list[float], y: list[float]) -> float:
    """Compute exact Kendall's tau-b rank correlation between two equal-length sequences."""
    n = len(x)
    if n < 2:
        return 0.0
    concordant = discordant = ties_x = ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[i] - x[j]
            dy = y[i] - y[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    return (concordant - discordant) / denom if denom > 0 else 0.0


def score_candidate_static(
    regs: int = 128,
    smem_bytes: int = 96 * 1024,
    spills_bytes: int = 0,
    grid_ctas: int = 132,
    cluster_size: int = 1,
    fences: int = 0,
    hw: H200Spec = H200_SXM,
) -> tuple[float, list[str]]:
    """Score a Hopper SM90A kernel candidate purely from compile-time / launch features."""
    notes: list[str] = []
    max_ctas_per_sm = min(
        hw.smem_per_sm_bytes // max(smem_bytes, 1024),
        hw.registers_per_sm // max(regs * 256, 1),
    )
    max_ctas_per_sm = max(1, min(8, max_ctas_per_sm))
    if cluster_size in hw.cluster_max_clusters:
        active_cap = hw.cluster_max_clusters[cluster_size] * cluster_size
    else:
        active_cap = hw.sm_count * max_ctas_per_sm
    waves = math.ceil(grid_ctas / max(active_cap, 1))
    wave_eff = min(1.0, grid_ctas / max(waves * active_cap, 1))

    score = 50.0 + 30.0 * wave_eff
    if spills_bytes > 0:
        pen = min(35.0, 8.0 + spills_bytes * 0.25)
        score -= pen
        notes.append(f"Register spill ({spills_bytes} B) -> -{pen:.1f} pts")
    if fences > 0:
        pen = min(15.0, fences * 2.5)
        score -= pen
        notes.append(f"{fences} GPU fences -> -{pen:.1f} pts")
    if regs > 200:
        score -= 6.0
        notes.append(f"High register pressure ({regs} regs/thread)")
    if smem_bytes > 200 * 1024 and cluster_size >= 4:
        score -= 5.0
        notes.append(f"Cluster size {cluster_size} at {smem_bytes//1024} KiB SMEM reduces active SMs")
    return round(max(0.0, min(100.0, score)), 2), notes


def rank_source_files(paths: list[str], hw: H200Spec = H200_SXM) -> list[RankedCandidate]:
    """Rank a list of CUDA / PTX / Triton candidate source files with abstention."""
    analyzed = [analyze_kernel_source(p, hw=hw) for p in paths]
    analyzed.sort(key=lambda a: a["static_sm90a_score"], reverse=True)
    best_score = analyzed[0]["static_sm90a_score"] if analyzed else 0.0
    out: list[RankedCandidate] = []
    for idx, a in enumerate(analyzed):
        gap_pct = (best_score - a["static_sm90a_score"]) / max(best_score, 1.0)
        if idx == 0:
            dec = "TOP CANDIDATE"
        elif gap_pct < hw.abstention_threshold:
            dec = "ABSTAIN (time on H200)"
        else:
            dec = "PRUNE / LOWER PRIORITY"
        rationale = "; ".join(a["hazards"]) if a["hazards"] else "Clean SM90A profile (WGMMA/TMA friendly)"
        out.append(
            RankedCandidate(
                name=a["file"],
                predicted_score=a["static_sm90a_score"],
                predicted_us=None,
                sol_efficiency=None,
                decision=dec,
                rationale=rationale,
            )
        )
    return out


def evaluate_phase5_gate(conn: sqlite3.Connection, hw: H200Spec = H200_SXM) -> list[GateResult]:
    """Evaluate cross-shape workload ordering (physics sanity check across distinct shapes/cases).

    NOTE: This averages each distinct `(problem, case_name)` first so repeated same-shape
    submissions do not inflate pair counts, and explicitly labels scope='cross_shape_ordering'.
    Use `evaluate_same_shape_ranking` for actual same-shape candidate ranking!
    """
    problems = [
        r["problem"]
        for r in conn.execute(
            "SELECT DISTINCT problem FROM kernels WHERE source='okc_judge_profile' AND sol_us IS NOT NULL AND median_us IS NOT NULL"
        ).fetchall()
    ]
    results: list[GateResult] = []
    for prob in problems:
        # Collapse to 1 row per distinct shape/case so cross-shape tau isn't inflated by repeats
        rows = conn.execute(
            "SELECT case_name, AVG(median_us) AS med_us, AVG(sol_us) AS sol_us "
            "FROM kernels WHERE source='okc_judge_profile' AND problem=? "
            "AND sol_us IS NOT NULL AND median_us IS NOT NULL "
            "GROUP BY case_name",
            (prob,),
        ).fetchall()
        if len(rows) < 4:
            continue
        preds = [float(r["sol_us"]) for r in rows]
        actuals = [float(r["med_us"]) for r in rows]
        tau = kendall_tau_b(preds, actuals)

        total_pairs = 0
        correct_all = 0
        conf_pairs = 0
        correct_conf = 0
        abstained = 0
        n = len(rows)
        for i in range(n):
            for j in range(i + 1, n):
                if actuals[i] == actuals[j]:
                    continue
                total_pairs += 1
                pred_rel_diff = abs(preds[i] - preds[j]) / max(min(preds[i], preds[j]), 1e-6)
                agree = (preds[i] - preds[j]) * (actuals[i] - actuals[j]) > 0
                if agree:
                    correct_all += 1
                if pred_rel_diff < hw.abstention_threshold:
                    abstained += 1
                else:
                    conf_pairs += 1
                    if agree:
                        correct_conf += 1

        results.append(
            GateResult(
                problem=prob,
                num_items=n,
                num_pairs=total_pairs,
                kendall_tau=round(tau, 3),
                pairwise_acc_all=round((correct_all / max(total_pairs, 1)) * 100.0, 1),
                pairwise_acc_confident=round((correct_conf / max(conf_pairs, 1)) * 100.0, 1),
                confident_pairs=conf_pairs,
                abstained_pairs=abstained,
                gate_passed=tau >= 0.5,
                scope="cross_shape_ordering",
            )
        )
    return results


def evaluate_same_shape_ranking(conn: sqlite3.Connection) -> list[SameShapeAudit]:
    """Evaluate ranking of DIFFERENT implementations on the EXACT SAME problem shape.

    Within a fixed `(problem, case_name)`, theoretical speed-of-light (`sol_us`) is identical
    for all candidate implementations (`tau = 0.000`). Reporting this honestly makes clear why
    pure roofline physics cannot settle same-shape kernel variants without PTX/IR features +
    a learned residual model trained on real H200 measurements.
    """
    problems = [
        r["problem"]
        for r in conn.execute(
            "SELECT DISTINCT problem FROM kernels WHERE source='okc_judge_profile' AND median_us IS NOT NULL"
        ).fetchall()
    ]
    audits: list[SameShapeAudit] = []
    for prob in problems:
        cases = conn.execute(
            "SELECT case_name, COUNT(DISTINCT job_id) AS njobs "
            "FROM kernels WHERE source='okc_judge_profile' AND problem=? AND median_us IS NOT NULL "
            "GROUP BY case_name HAVING COUNT(DISTINCT job_id) >= 2",
            (prob,),
        ).fetchall()
        if not cases:
            continue
        spreads: list[float] = []
        taus: list[float] = []
        total_pairs = 0
        cand_counts: list[int] = []
        for c in cases:
            rows = conn.execute(
                "SELECT job_id, median_us, sol_us FROM kernels "
                "WHERE source='okc_judge_profile' AND problem=? AND case_name=? AND median_us IS NOT NULL",
                (prob, c["case_name"]),
            ).fetchall()
            meds = [float(r["median_us"]) for r in rows]
            sols = [float(r["sol_us"]) if r["sol_us"] is not None else 0.0 for r in rows]
            n = len(meds)
            if n < 2:
                continue
            cand_counts.append(n)
            total_pairs += n * (n - 1) // 2
            mn, mx = min(meds), max(meds)
            if mn > 0:
                spreads.append(((mx - mn) / mn) * 100.0)
            taus.append(kendall_tau_b(sols, meds))

        if spreads:
            audits.append(
                SameShapeAudit(
                    problem=prob,
                    num_cases=len(spreads),
                    candidates_per_case=int(round(statistics.median(cand_counts))),
                    total_pairs=total_pairs,
                    median_spread_pct=round(statistics.median(spreads), 1),
                    sol_physics_tau=round(statistics.mean(taus), 3),
                    status="GAP (roofline blind to same-shape code diffs; needs PTX + residual ML)",
                )
            )
    return audits
