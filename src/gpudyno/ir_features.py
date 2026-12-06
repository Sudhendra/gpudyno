"""Compiler-IR & Kernel Feature Extractor for Hopper SM90A (CUDA, PTX, and Triton).

Extracts hardware-grounded microarchitectural features without requiring a GPU:
1. `ptxas -v` register, shared memory, spill, stack, and constant memory parser
   (runs live when `nvcc`/`ptxas` is installed, or parses pasted/logged compile output).
2. Comment-stripped CUDA/PTX instruction profile: WGMMA vs legacy MMA, TMA bulk async
   loads, cp.async, GPU fences, MEMBARs, barriers, MUFU special functions, atomics,
   launch bounds, and cluster dimensions.
3. Triton AST & `@triton.autotune` config parser: extracts `BLOCK_M/N/K`, `num_warps`,
   `num_stages`, `num_ctas`, estimates Hopper SMEM footprint & occupancy, and flags
   SM90A configuration traps (e.g. >228 KiB SMEM spill, <4 warps under-utilizing
   Hopper's 4 tensor-core partitions, non-WGMMA tile dims).
"""

from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .analytical import _strip_comments, compile_cuda_ptxas
from .hardware import H200_SXM, H200Spec


@dataclass
class KernelIRFeatures:
    file_path: str
    kind: str  # "cuda", "ptx", "triton"
    analysis_mode: str  # "ptxas_compiled", "ptxas_log", "triton_ast", "static_source_only"

    # Compiler / resource metrics
    registers_per_thread: int | None = None
    smem_bytes: int = 0
    spill_bytes: int = 0
    stack_bytes: int = 0
    estimated_warps_per_cta: int = 4
    cluster_size: int = 1
    theoretical_occupancy_pct: float = 0.0
    max_ctas_per_sm: int = 0

    # Microarchitectural instruction counters
    wgmma_ops: int = 0
    legacy_mma_ops: int = 0
    tma_ops: int = 0
    cp_async_ops: int = 0
    gpu_fences: int = 0
    membars: int = 0
    syncthreads: int = 0
    mufu_ops: int = 0
    atomics: int = 0
    local_spill_ops: int = 0
    has_dot: bool = False

    # Triton-specific metadata
    triton_configs: list[dict[str, Any]] = field(default_factory=list)
    best_triton_config: dict[str, Any] = field(default_factory=dict)

    # Derived score & diagnostics
    ir_score: float = 0.0
    hazards: list[str] = field(default_factory=list)
    strengths: list[str] = field(default_factory=list)
    ptxas_raw: dict[str, Any] | None = None

    def to_feature_vector(self) -> list[float]:
        """Fixed-order numeric vector for pairwise same-shape residual ML rankers."""
        return [
            float(self.registers_per_thread if self.registers_per_thread is not None else 128),
            float(self.smem_bytes) / 1024.0,
            float(self.spill_bytes),
            float(self.theoretical_occupancy_pct) / 100.0,
            float(self.wgmma_ops > 0),
            float(self.legacy_mma_ops > 0),
            float(self.tma_ops > 0),
            float(self.cp_async_ops > 0),
            float(self.gpu_fences),
            float(self.membars),
            float(self.syncthreads),
            float(self.atomics),
            float(self.mufu_ops),
            float(self.local_spill_ops),
            float(self.cluster_size),
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "file": self.file_path,
            "kind": self.kind,
            "analysis_mode": self.analysis_mode,
            "resources": {
                "registers_per_thread": self.registers_per_thread,
                "smem_bytes": self.smem_bytes,
                "smem_kib": round(self.smem_bytes / 1024.0, 1),
                "spill_bytes": self.spill_bytes,
                "stack_bytes": self.stack_bytes,
                "estimated_warps_per_cta": self.estimated_warps_per_cta,
                "cluster_size": self.cluster_size,
                "max_ctas_per_sm": self.max_ctas_per_sm,
                "theoretical_occupancy_pct": round(self.theoretical_occupancy_pct, 1),
            },
            "instructions": {
                "wgmma_ops": self.wgmma_ops,
                "legacy_mma_ops": self.legacy_mma_ops,
                "tma_ops": self.tma_ops,
                "cp_async_ops": self.cp_async_ops,
                "gpu_fences": self.gpu_fences,
                "membars": self.membars,
                "syncthreads": self.syncthreads,
                "mufu_ops": self.mufu_ops,
                "atomics": self.atomics,
                "local_spill_ops": self.local_spill_ops,
                "has_dot": self.has_dot,
            },
            "triton_configs": self.triton_configs,
            "best_triton_config": self.best_triton_config,
            "ir_score": round(self.ir_score, 2),
            "strengths": self.strengths,
            "hazards": self.hazards,
            "ptxas": self.ptxas_raw,
        }


def parse_ptxas_output(text: str) -> dict[str, Any]:
    """Parse `ptxas -v` or `nvcc -Xptxas=-v` stderr/stdout text into structured resource counts."""
    regs_m = re.search(r"Used\s+(\d+)\s+registers", text)
    smem_m = re.search(r"(\d+)\s+bytes\s+smem", text)
    cmem_m = re.search(r"(\d+)\s+bytes\s+cmem\[0\]", text)
    spill_st_m = re.search(r"(\d+)\s+bytes\s+spill\s+stores", text)
    spill_ld_m = re.search(r"(\d+)\s+bytes\s+spill\s+loads", text)
    stack_m = re.search(r"(\d+)\s+bytes\s+stack\s+frame", text)
    barriers_m = re.search(r"Used\s+\d+\s+registers,\s+(\d+)\s+barriers", text)

    regs = int(regs_m.group(1)) if regs_m else None
    smem = int(smem_m.group(1)) if smem_m else 0
    spill_st = int(spill_st_m.group(1)) if spill_st_m else 0
    spill_ld = int(spill_ld_m.group(1)) if spill_ld_m else 0
    stack = int(stack_m.group(1)) if stack_m else 0
    cmem = int(cmem_m.group(1)) if cmem_m else 0
    barriers = int(barriers_m.group(1)) if barriers_m else 0

    return {
        "parsed": regs is not None or smem_m is not None or spill_st_m is not None,
        "registers_per_thread": regs,
        "smem_bytes": smem,
        "spill_stores_bytes": spill_st,
        "spill_loads_bytes": spill_ld,
        "spill_bytes": spill_st + spill_ld,
        "stack_bytes": stack,
        "cmem0_bytes": cmem,
        "barriers": barriers,
    }


def compute_sm90a_occupancy(
    regs_per_thread: int | None,
    smem_bytes: int,
    warps_per_cta: int = 4,
    cluster_size: int = 1,
    hw: H200Spec = H200_SXM,
) -> tuple[int, float]:
    """Compute Hopper SM90A max resident CTAs/SM and theoretical warp occupancy (%)."""
    warps_per_cta = max(1, min(32, warps_per_cta))
    max_by_warps = hw.warps_per_sm_max // warps_per_cta

    if regs_per_thread and regs_per_thread > 0:
        # Hopper allocates registers per warp in 256-register granules (32 threads * 8 regs)
        regs_per_warp = math.ceil((regs_per_thread * 32) / 256.0) * 256
        regs_per_cta = regs_per_warp * warps_per_cta
        max_by_regs = hw.registers_per_sm // max(regs_per_cta, 1)
    else:
        max_by_regs = max_by_warps

    if smem_bytes > hw.smem_per_sm_bytes:
        return 0, 0.0
    if smem_bytes > 0:
        max_by_smem = hw.smem_per_sm_bytes // smem_bytes
    else:
        max_by_smem = max_by_warps

    max_ctas = max(0, min(32, max_by_warps, max_by_regs, max_by_smem))
    if cluster_size > 1 and cluster_size in hw.cluster_max_clusters:
        # Cluster co-scheduling reduces effective SM residency
        cluster_ratio = (hw.cluster_max_clusters[cluster_size] * cluster_size) / float(hw.sm_count)
        occ_pct = min(100.0, (max_ctas * warps_per_cta / float(hw.warps_per_sm_max)) * 100.0 * cluster_ratio)
    else:
        occ_pct = min(100.0, (max_ctas * warps_per_cta / float(hw.warps_per_sm_max)) * 100.0)
    return max_ctas, occ_pct


def _safe_eval_const(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant):
        if isinstance(node.operand.value, (int, float)):
            return -node.operand.value
    return None


def _extract_triton_configs(tree: ast.AST) -> list[dict[str, Any]]:
    """Parse `triton.Config({...}, num_warps=..., num_stages=..., num_ctas=...)` calls from AST."""
    configs: list[dict[str, Any]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        cname = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if cname != "Config":
            continue
        cfg: dict[str, Any] = {}
        if node.args and isinstance(node.args[0], ast.Dict):
            for k_n, v_n in zip(node.args[0].keys, node.args[0].values):
                kv = _safe_eval_const(k_n) if k_n is not None else None
                vv = _safe_eval_const(v_n)
                if isinstance(kv, str) and vv is not None:
                    cfg[kv] = vv
        for kw in node.keywords:
            if kw.arg:
                val = _safe_eval_const(kw.value)
                if val is not None:
                    cfg[kw.arg] = val
        if cfg:
            configs.append(cfg)
    return configs


def _estimate_triton_smem_bytes(cfg: dict[str, Any], dtype_bytes: int = 2) -> int:
    bm = int(cfg.get("BLOCK_M") or cfg.get("BLOCK_SIZE_M") or 0)
    bn = int(cfg.get("BLOCK_N") or cfg.get("BLOCK_SIZE_N") or 0)
    bk = int(cfg.get("BLOCK_K") or cfg.get("BLOCK_SIZE_K") or 0)
    stages = int(cfg.get("num_stages") or 2)
    if bm and bn and bk:
        # Pipeline stages buffer (A tile + B tile) in SMEM; stages-1 active buffers in flight
        tile_bytes = (bm * bk + bk * bn) * dtype_bytes
        return tile_bytes * max(1, stages)
    bs = int(cfg.get("BLOCK_SIZE") or cfg.get("BLOCK_N") or 0)
    if bs:
        return bs * dtype_bytes * max(1, stages)
    return 0


def _score_ir_features(feat: KernelIRFeatures, hw: H200Spec) -> tuple[float, list[str], list[str]]:
    score = 62.0
    hazards: list[str] = []
    strengths: list[str] = []

    # 1. Occupancy & resource feasibility
    if feat.smem_bytes > hw.smem_per_sm_bytes:
        score -= 35.0
        hazards.append(
            f"Shared memory ({feat.smem_bytes // 1024} KiB) exceeds Hopper SM90A {hw.smem_per_sm_bytes // 1024} KiB limit."
        )
    elif feat.max_ctas_per_sm == 0 and feat.registers_per_thread is not None:
        score -= 30.0
        hazards.append(
            f"Resource overflow ({feat.registers_per_thread} regs/thread, {feat.estimated_warps_per_cta} warps): 0 resident CTAs/SM."
        )
    elif feat.theoretical_occupancy_pct >= 50.0:
        score += 8.0
        strengths.append(f"Healthy Hopper SM90A occupancy ({feat.theoretical_occupancy_pct:.0f}%, {feat.max_ctas_per_sm} CTA/SM).")
    elif 0.0 < feat.theoretical_occupancy_pct < 25.0 and not feat.has_dot and feat.wgmma_ops == 0:
        score -= 8.0
        hazards.append(f"Low SM90A theoretical occupancy ({feat.theoretical_occupancy_pct:.0f}%); latency hiding may stall.")

    # 2. Register spills & register pressure
    if feat.spill_bytes > 0:
        pen = min(34.0, 12.0 + 0.35 * feat.spill_bytes)
        score -= pen
        hazards.append(f"ptxas confirmed register spill ({feat.spill_bytes} B -> HBM/L1 local traffic).")
    elif feat.local_spill_ops > 0:
        pen = min(28.0, 8.0 + 4.0 * feat.local_spill_ops)
        score -= pen
        hazards.append(f"{feat.local_spill_ops} local-memory spill instruction(s) detected.")

    if feat.registers_per_thread is not None and feat.registers_per_thread > 200:
        score -= 6.0
        hazards.append(f"High register pressure ({feat.registers_per_thread} regs/thread > 200).")

    # 3. Hopper Tensor Core & Async Memory adoption
    if feat.wgmma_ops > 0:
        score += 14.0
        strengths.append(f"Uses native Hopper WGMMA async tensor core instructions ({feat.wgmma_ops}).")
    elif feat.legacy_mma_ops > 0:
        score -= 8.0
        hazards.append(
            f"Uses legacy Ampere warp-level mma.sync ({feat.legacy_mma_ops}) instead of Hopper warpgroup wgmma.mma_async."
        )

    if feat.tma_ops > 0:
        score += 10.0
        strengths.append(f"Uses Hopper TMA bulk tensor transfers ({feat.tma_ops}).")
    elif feat.cp_async_ops > 0:
        score += 4.0
        strengths.append(f"Uses async shared-memory copy pipeline ({feat.cp_async_ops} cp.async ops).")

    # 4. Synchronization & Hopper microarch traps (H200_MEASURED_FACTS.md)
    if feat.gpu_fences > 2:
        pen = min(16.0, 2.5 * feat.gpu_fences)
        score -= pen
        hazards.append(f"{feat.gpu_fences} GPU-scope fences (~0.13 us each; avoid inside inner loops).")
    if feat.membars > 0:
        pen = min(14.0, 4.5 * feat.membars)
        score -= pen
        hazards.append(f"{feat.membars} MEMBAR.GPU / __threadfence_system (~0.9 us stall per release).")
    if feat.syncthreads > 6:
        score -= min(10.0, 1.2 * (feat.syncthreads - 4))
        hazards.append(f"Heavy CTA barrier count ({feat.syncthreads} __syncthreads/bar.sync).")
    if feat.atomics > 2:
        score -= min(10.0, 2.0 * feat.atomics)
        hazards.append(f"{feat.atomics} global atomic/reduction ops (17 ns L2 serialization if same address).")
    if feat.mufu_ops > 6:
        score -= 5.0
        hazards.append(f"{feat.mufu_ops} MUFU exp2 ops (Hopper ceiling is 16 ops/clk/SM).")

    # 5. Triton Hopper-specific tile checks
    if feat.kind == "triton" and feat.best_triton_config:
        cfg = feat.best_triton_config
        nw = int(cfg.get("num_warps") or 4)
        ns = int(cfg.get("num_stages") or 2)
        bm = int(cfg.get("BLOCK_M") or cfg.get("BLOCK_SIZE_M") or 0)
        bn = int(cfg.get("BLOCK_N") or cfg.get("BLOCK_SIZE_N") or 0)
        if feat.has_dot and nw < 4:
            score -= 10.0
            hazards.append(f"Triton num_warps={nw} < 4 under-utilizes Hopper's 4 Tensor Core partitions per SM.")
        if feat.has_dot and nw in (4, 8):
            score += 6.0
            strengths.append(f"Triton num_warps={nw} aligns cleanly with Hopper warpgroup (4-warp) scheduling.")
        if feat.has_dot and bm and bm >= 64 and bn and bn >= 64:
            score += 8.0
            strengths.append(f"Tile shape ({bm}x{bn}) is WGMMA-friendly (>=64x64).")
        elif feat.has_dot and (0 < bm < 64 or 0 < bn < 64):
            score -= 7.0
            hazards.append(f"Small GEMM tile ({bm}x{bn}) prevents optimal Hopper WGMMA m64nNk16 utilization.")
        if ns >= 3 and feat.smem_bytes <= hw.smem_per_sm_bytes:
            score += 5.0
            strengths.append(f"Multi-stage software pipeline (num_stages={ns}) hides HBM3e latency.")
        elif feat.has_dot and ns <= 1:
            score -= 6.0
            hazards.append("num_stages=1 disables async memory/compute pipelining.")

    return round(max(0.0, min(100.0, score)), 2), hazards, strengths


def extract_kernel_ir_features(
    path: Path | str,
    hw: H200Spec = H200_SXM,
    run_ptxas: bool = True,
    ptxas_log: str | None = None,
) -> KernelIRFeatures:
    """Extract compiler-IR & microarchitectural features from a .cu, .ptx, or Triton .py kernel."""
    p = Path(path)
    raw = p.read_text(errors="replace")
    suffix = p.suffix.lower()
    stripped = _strip_comments(raw, suffix)

    if suffix == ".py":
        kind = "triton"
        mode = "triton_ast"
        triton_configs: list[dict[str, Any]] = []
        try:
            tree = ast.parse(raw)
            triton_configs = _extract_triton_configs(tree)
        except SyntaxError:
            triton_configs = []

        # Pick best feasible Triton config (preferring <= 228 KiB SMEM and highest stages/tile)
        best_cfg: dict[str, Any] = {}
        best_smem = 0
        if triton_configs:
            scored_cfgs: list[tuple[int, int, dict[str, Any]]] = []
            for c in triton_configs:
                sm = _estimate_triton_smem_bytes(c)
                feasible = 1 if sm <= hw.smem_per_sm_bytes else 0
                stages = int(c.get("num_stages") or 2)
                bm = int(c.get("BLOCK_M") or c.get("BLOCK_SIZE_M") or 0)
                scored_cfgs.append((feasible, stages * 1000 + bm, c))
            scored_cfgs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            best_cfg = scored_cfgs[0][2]
            best_smem = _estimate_triton_smem_bytes(best_cfg)

        warps = int(best_cfg.get("num_warps") or 4)
        ctas = int(best_cfg.get("num_ctas") or 1)
        has_dot = bool(re.search(r"tl\.dot\s*\(|tl\.dot_scaled\s*\(", stripped))
        tma_ops = len(re.findall(r"make_tensor_descriptor|tl\._experimental_descriptor_load|tl\.make_block_ptr", stripped))
        mufu_ops = len(re.findall(r"tl\.exp\b|tl\.exp2\b|tl\.math\.exp", stripped))
        atomics = len(re.findall(r"tl\.atomic_add|tl\.atomic_max|tl\.atomic_cas", stripped))
        syncthreads = len(re.findall(r"tl\.debug_barrier", stripped))
        # Estimate typical register usage for Triton GEMM vs elementwise
        est_regs = 168 if has_dot else 48
        max_ctas, occ = compute_sm90a_occupancy(est_regs, best_smem, warps_per_cta=warps, cluster_size=ctas, hw=hw)

        feat = KernelIRFeatures(
            file_path=str(p),
            kind=kind,
            analysis_mode=mode,
            registers_per_thread=est_regs,
            smem_bytes=best_smem,
            spill_bytes=0,
            estimated_warps_per_cta=warps,
            cluster_size=ctas,
            theoretical_occupancy_pct=occ,
            max_ctas_per_sm=max_ctas,
            wgmma_ops=1 if (has_dot and warps >= 4 and int(best_cfg.get("BLOCK_M") or 64) >= 64) else 0,
            tma_ops=tma_ops,
            syncthreads=syncthreads,
            mufu_ops=mufu_ops,
            atomics=atomics,
            has_dot=has_dot,
            triton_configs=triton_configs,
            best_triton_config=best_cfg,
        )
        feat.ir_score, feat.hazards, feat.strengths = _score_ir_features(feat, hw)
        return feat

    # CUDA (.cu/.cuh) or PTX (.ptx)
    kind = "ptx" if suffix == ".ptx" else "cuda"
    ptxas_raw: dict[str, Any] | None = None
    mode = "static_source_only"

    if ptxas_log:
        parsed = parse_ptxas_output(ptxas_log)
        if parsed["parsed"]:
            ptxas_raw = {**parsed, "compiled": True, "compiler": "ptxas_log"}
            mode = "ptxas_log"
    elif run_ptxas and suffix in (".cu", ".ptx"):
        ptxas_raw = compile_cuda_ptxas(p)
        if ptxas_raw and ptxas_raw.get("compiled"):
            mode = "ptxas_compiled"

    # Extract launch bounds & cluster dims from source
    lb_m = re.search(r"__launch_bounds__\s*\(\s*(\d+)", stripped)
    threads_per_cta = int(lb_m.group(1)) if lb_m else 128
    warps = max(1, math.ceil(threads_per_cta / 32.0))

    cl_m = re.search(r"__cluster_dims__\s*\(\s*(\d+)\s*(?:,\s*(\d+)\s*(?:,\s*(\d+))?)?\s*\)", stripped)
    if cl_m:
        cluster_size = int(cl_m.group(1)) * int(cl_m.group(2) or 1) * int(cl_m.group(3) or 1)
    else:
        req_m = re.search(r"\.reqnctapercluster\s+(\d+)", stripped)
        cluster_size = int(req_m.group(1)) if req_m else 1

    # Static shared memory array estimation when ptxas wasn't available
    est_smem = 0
    if ptxas_raw and ptxas_raw.get("smem_bytes") is not None:
        est_smem = int(ptxas_raw["smem_bytes"])
    else:
        for m_sh in re.finditer(r"__shared__\s+\w+\s+\w+\s*\[\s*(\d+)\s*\]", stripped):
            est_smem += int(m_sh.group(1)) * 2  # approximate 2 bytes/elem

    regs = ptxas_raw.get("registers_per_thread") if ptxas_raw else None
    spills = int(ptxas_raw.get("spill_bytes") or 0) if ptxas_raw else 0
    stack = int(ptxas_raw.get("stack_bytes") or 0) if ptxas_raw else 0
    max_ctas, occ = compute_sm90a_occupancy(regs, est_smem, warps_per_cta=warps, cluster_size=cluster_size, hw=hw)

    feat = KernelIRFeatures(
        file_path=str(p),
        kind=kind,
        analysis_mode=mode,
        registers_per_thread=regs,
        smem_bytes=est_smem,
        spill_bytes=spills,
        stack_bytes=stack,
        estimated_warps_per_cta=warps,
        cluster_size=cluster_size,
        theoretical_occupancy_pct=occ,
        max_ctas_per_sm=max_ctas,
        wgmma_ops=len(re.findall(r"wgmma\.mma_async|HGMMA", stripped)),
        legacy_mma_ops=len(re.findall(r"\bmma\.sync\.aligned\b|wmma::mma_sync", stripped)),
        tma_ops=len(re.findall(r"cp\.async\.bulk\.tensor|make_tensor_descriptor|tma_load|tma_store", stripped, re.IGNORECASE)),
        cp_async_ops=len(re.findall(r"cp\.async\.(?:ca|cg)", stripped)),
        gpu_fences=len(re.findall(r"fence\.acq_rel\.gpu|__threadfence\s*\(", stripped)),
        membars=len(re.findall(r"membar\.gpu|__threadfence_system", stripped, re.IGNORECASE)),
        syncthreads=len(re.findall(r"__syncthreads|bar\.sync", stripped)),
        mufu_ops=len(re.findall(r"ex2\.approx|__expf|exp2f", stripped)),
        atomics=len(re.findall(r"red\.global|atomicAdd|red\.v4\.f32", stripped)),
        local_spill_ops=len(re.findall(r"\.local\s+\.|ld\.local|st\.local", stripped)),
        has_dot=bool(re.search(r"wgmma\.mma_async|mma\.sync|wmma::", stripped)),
        ptxas_raw=ptxas_raw,
    )
    feat.ir_score, feat.hazards, feat.strengths = _score_ir_features(feat, hw)
    return feat
