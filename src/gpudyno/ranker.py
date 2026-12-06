"""Phase 5: Candidate Ranker, Compiler-IR Same-Shape Pruner & Honest Gate Evaluator.

Separates two fundamentally different evaluation tasks:
1. Cross-shape workload ordering (`evaluate_phase5_gate`): ordering different problem
   sizes/loads by physical speed-of-light (`sol_us`).
2. Same-shape candidate ranking:
   - `evaluate_same_shape_ranking(conn)`: honestly audits why pure roofline physics has
     `tau = 0.000` on identical shapes (fixed FLOPs/bytes).
   - `rank_source_files(paths)` & `rank_kernel_candidates(paths)`: ranks CUDA, PTX, and
     Triton implementations of the same shape using compiler-IR features (`ptxas -v`
     registers/spills/SMEM, SM90A occupancy, WGMMA vs legacy MMA, TMA, Triton tile/stage
     configs) + optional calibrated pairwise ridge residual weights + conformal abstention.
"""

from __future__ import annotations

import math
import sqlite3
import statistics
from dataclasses import dataclass, field
from typing import Any

from .hardware import H200_SXM, H200Spec
from .ir_features import KernelIRFeatures, extract_kernel_ir_features


@dataclass
class RankedCandidate:
    name: str
    predicted_score: float
    predicted_us: float | None
    sol_efficiency: float | None
    decision: str  # "TOP CANDIDATE", "PRUNE / LOWER PRIORITY", "ABSTAIN (time on H200)"
    rationale: str
    analysis_mode: str = "ir_heuristic"
    occupancy_pct: float | None = None
    spill_bytes: int = 0
    confidence_gap_pct: float = 0.0
    strengths: list[str] = field(default_factory=list)
    hazards: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "predicted_score": round(self.predicted_score, 2),
            "predicted_us": round(self.predicted_us, 2) if self.predicted_us is not None else None,
            "sol_efficiency": round(self.sol_efficiency, 3) if self.sol_efficiency is not None else None,
            "decision": self.decision,
            "rationale": self.rationale,
            "analysis_mode": self.analysis_mode,
            "occupancy_pct": round(self.occupancy_pct, 1) if self.occupancy_pct is not None else None,
            "spill_bytes": self.spill_bytes,
            "confidence_gap_pct": round(self.confidence_gap_pct, 2),
            "strengths": self.strengths,
            "hazards": self.hazards,
        }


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


@dataclass
class PairwiseResidualModel:
    """Lightweight L2-regularized linear residual model for same-shape kernel ranking.

    Predicts log-latency residual `log(measured_us / baseline_us)` from `KernelIRFeatures.to_feature_vector()`.
    Lower predicted residual = faster kernel. Zero external ML dependencies (pure Python Gauss-Jordan).
    """

    weights: list[float]
    bias: float
    feature_means: list[float]
    feature_stds: list[float]
    conformal_q_log: float  # 90% conformal residual quantile in log-space for honest abstention
    n_samples: int

    def predict_log_residual(self, feat: KernelIRFeatures) -> float:
        vec = feat.to_feature_vector()
        normed = [(v - m) / s for v, m, s in zip(vec, self.feature_means, self.feature_stds)]
        return self.bias + sum(w * x for w, x in zip(self.weights, normed))

    def predict_speedup_ratio(self, cand_a: KernelIRFeatures, cand_b: KernelIRFeatures) -> tuple[float, bool]:
        """Return (pred_ratio_a_over_b, confident). Ratio < 1.0 means A is faster than B."""
        diff_log = self.predict_log_residual(cand_a) - self.predict_log_residual(cand_b)
        confident = abs(diff_log) >= max(self.conformal_q_log, 0.06)
        return math.exp(diff_log), confident


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve Ax = b via Gaussian elimination with partial pivoting."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        if abs(diag) < 1e-12:
            continue
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r != col:
                fac = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= fac * mat[col][j]
    return [mat[i][n] for i in range(n)]


def fit_same_shape_residual(
    samples: list[tuple[KernelIRFeatures, float]],
    ridge_lambda: float = 1.0,
) -> PairwiseResidualModel:
    """Fit a ridge residual model mapping compiler-IR features -> log(measured_us).

    Parameters
    ----------
    samples:
        List of `(KernelIRFeatures, measured_us)` pairs measured on real H200 silicon.
    """
    if len(samples) < 3:
        raise ValueError("At least 3 measured kernel samples are required to fit a residual model.")

    xs = [f.to_feature_vector() for f, _ in samples]
    ys = [math.log(max(us, 1e-6)) for _, us in samples]
    n = len(xs)
    d = len(xs[0])

    means = [sum(row[j] for row in xs) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((row[j] - means[j]) ** 2 for row in xs) / max(n - 1, 1)
        s = math.sqrt(var)
        stds.append(s if s > 1e-8 else 1.0)

    zn = [[(row[j] - means[j]) / stds[j] for j in range(d)] for row in xs]
    # Augment with bias term at index d
    p = d + 1
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for i in range(n):
        row = zn[i] + [1.0]
        yi = ys[i]
        for a in range(p):
            xty[a] += row[a] * yi
            for b in range(p):
                xtx[a][b] += row[a] * row[b]
    for j in range(d):
        xtx[j][j] += ridge_lambda

    sol = _solve_linear_system(xtx, xty)
    weights = sol[:d]
    bias = sol[d]

    abs_res = sorted(abs(ys[i] - (bias + sum(weights[j] * zn[i][j] for j in range(d)))) for i in range(n))
    q_idx = min(n - 1, int(math.ceil(0.90 * n)) - 1)
    q_log = max(0.06, abs_res[q_idx])

    return PairwiseResidualModel(
        weights=weights,
        bias=bias,
        feature_means=means,
        feature_stds=stds,
        conformal_q_log=q_log,
        n_samples=n,
    )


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


def rank_source_files(
    paths: list[str],
    hw: H200Spec = H200_SXM,
    residual_model: PairwiseResidualModel | None = None,
    ptxas_logs: dict[str, str] | None = None,
) -> list[RankedCandidate]:
    """Rank CUDA / PTX / Triton candidate source files using Compiler-IR features & conformal abstention."""
    feats = [
        extract_kernel_ir_features(
            p,
            hw=hw,
            ptxas_log=(ptxas_logs or {}).get(str(p)),
        )
        for p in paths
    ]
    if not feats:
        return []

    if residual_model is not None:
        # Sort by predicted log-latency residual ascending (lower = faster)
        scored = [(residual_model.predict_log_residual(f), f) for f in feats]
        scored.sort(key=lambda item: item[0])
        best_log, best_feat = scored[0]
        out: list[RankedCandidate] = []
        for idx, (pred_log, f) in enumerate(scored):
            # Convert log residual into a readable 0-100 relative score where best is ~90
            rel_slowdown = math.exp(pred_log - best_log) - 1.0
            display_score = max(0.0, min(100.0, 90.0 - rel_slowdown * 100.0))
            if idx == 0:
                dec = "TOP CANDIDATE"
                gap_pct = 0.0
            else:
                ratio, confident = residual_model.predict_speedup_ratio(best_feat, f)
                gap_pct = max(0.0, (1.0 / max(ratio, 1e-6) - 1.0) * 100.0)
                dec = "PRUNE / LOWER PRIORITY" if confident else "ABSTAIN (time on H200)"
            rationale = "; ".join(f.hazards) if f.hazards else ("; ".join(f.strengths) or "Calibrated residual ranking")
            out.append(
                RankedCandidate(
                    name=f.file_path,
                    predicted_score=display_score,
                    predicted_us=math.exp(pred_log),
                    sol_efficiency=None,
                    decision=dec,
                    rationale=rationale,
                    analysis_mode=f"calibrated_residual+{f.analysis_mode}",
                    occupancy_pct=f.theoretical_occupancy_pct,
                    spill_bytes=f.spill_bytes,
                    confidence_gap_pct=gap_pct,
                    strengths=f.strengths,
                    hazards=f.hazards,
                )
            )
        return out

    feats.sort(key=lambda a: a.ir_score, reverse=True)
    best_score = feats[0].ir_score
    out = []
    for idx, f in enumerate(feats):
        gap_pct = ((best_score - f.ir_score) / max(best_score, 1.0)) * 100.0
        if idx == 0:
            dec = "TOP CANDIDATE"
        elif (gap_pct / 100.0) < hw.abstention_threshold:
            dec = "ABSTAIN (time on H200)"
        else:
            dec = "PRUNE / LOWER PRIORITY"
        rationale = "; ".join(f.hazards) if f.hazards else ("; ".join(f.strengths) or "Clean SM90A IR profile")
        out.append(
            RankedCandidate(
                name=f.file_path,
                predicted_score=f.ir_score,
                predicted_us=None,
                sol_efficiency=None,
                decision=dec,
                rationale=rationale,
                analysis_mode=f.analysis_mode,
                occupancy_pct=f.theoretical_occupancy_pct,
                spill_bytes=f.spill_bytes,
                confidence_gap_pct=gap_pct,
                strengths=f.strengths,
                hazards=f.hazards,
            )
        )
    return out


def evaluate_phase5_gate(conn: sqlite3.Connection, hw: H200Spec = H200_SXM) -> list[GateResult]:
    """Evaluate cross-shape workload ordering (physics sanity check across distinct shapes/cases)."""
    problems = [
        r["problem"]
        for r in conn.execute(
            "SELECT DISTINCT problem FROM kernels WHERE source='okc_judge_profile' AND sol_us IS NOT NULL AND median_us IS NOT NULL"
        ).fetchall()
    ]
    results: list[GateResult] = []
    for prob in problems:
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
    """Evaluate ranking of DIFFERENT implementations on the EXACT SAME problem shape."""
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
