"""Automated traffic-to-EAGLE-3 draft compiler (`gpudyno jit compile`).

Takes captured production traffic JSONL and compiles a reproducible, leak-proof
training + 3-way verification workspace targeting:
  - SGLang via `sgl-project/SpecForge` (EAGLE-3 / P-EAGLE)
  - vLLM   via `vllm-project/Speculators` (EAGLE-3 / P-EAGLE)

Crucial guarantees:
  1. Prefix/session-grouped 80/20 split -> ZERO group overlap between train & holdout.
  2. Frozen `holdout.jsonl` SHA-256 recorded in `split_manifest.json` so `gpudyno jit verify`
     can prove the evaluation traffic was never seen during draft compilation.
  3. Nested scaling-law slices inside `train.jsonl` (e.g. 1k / 5k / 20k / all) all scored
     against the exact same frozen holdout.
  4. CPU pre-flight VRAM gate checks target + EAGLE-3 draft + KV headroom before burning GPU hours.
"""

from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import stat
import subprocess
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .proxy import analyze_traffic_records
from .schema import (
    SplitManifest,
    TrafficRecord,
    load_traffic_jsonl,
    stable_text_hash,
    utc_now_iso,
    write_traffic_jsonl,
)

# Reference generic off-the-shelf EAGLE-3 checkpoints for apples-to-apples 3-way benchmarking
# (Stock vs Generic EAGLE-3 vs gpudyno Traffic-Compiled EAGLE-3).
GENERIC_EAGLE3_BASELINES: dict[str, str] = {
    "meta-llama/llama-3.3-70b-instruct": "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B",
    "llama-3.3-70b": "yuhuili/EAGLE3-LLaMA3.3-Instruct-70B",
    "meta-llama/meta-llama-3-8b-instruct": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    "llama-3-8b": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
    "qwen/qwen3-8b": "AngelSlim/Qwen3-8B_eagle3",
    "qwen-3-8b": "AngelSlim/Qwen3-8B_eagle3",
    "qwen/qwen3-32b": "AngelSlim/Qwen3-32B_eagle3",
    "qwen-3-32b": "AngelSlim/Qwen3-32B_eagle3",
    "qwen/qwen3-30b-a3b": "AngelSlim/Qwen3-30B-A3B_eagle3",
    "qwen-3-30b-a3b": "AngelSlim/Qwen3-30B-A3B_eagle3",
    "deepseek-ai/deepseek-r1-distill-llama-8b": "yuhuili/EAGLE3-DeepSeek-R1-Distill-LLaMA-8B",
}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def split_traffic_leak_proof(
    records: list[TrafficRecord],
    holdout_ratio: float = 0.20,
    seed: int = 42,
    source_path: str = "<memory>",
) -> tuple[list[TrafficRecord], list[TrafficRecord], SplitManifest]:
    """Deterministically split traffic into train/holdout grouped by session/prefix key.

    Guarantees ZERO group_key overlap between train and holdout so repeated multi-turn
    prompts or identical user tasks never leak across the evaluation boundary.
    """
    if not (0.05 <= holdout_ratio <= 0.50):
        raise ValueError(f"holdout_ratio must be in [0.05, 0.50], got {holdout_ratio}")

    valid = [r for r in records if r.status_code == 200 and r.completion_text.strip()]
    if len(valid) < 2:
        raise ValueError(f"Need at least 2 valid completions to build a train/holdout split (got {len(valid)}).")

    grouped: dict[str, list[TrafficRecord]] = defaultdict(list)
    for idx, rec in enumerate(valid):
        gk = rec.group_key or rec.prefix_hash or stable_text_hash(json.dumps(rec.messages, sort_keys=True) + f"#{idx}")
        grouped[gk].append(rec)

    if len(grouped) < 2:
        # All records collapsed into a single identical group_key; fall back to per-request deterministic grouping
        grouped = {f"req_{i}_{r.request_id}": [r] for i, r in enumerate(valid)}

    # Deterministic hash ordering of groups (independent of input timestamp order)
    ordered_keys = sorted(
        grouped.keys(),
        key=lambda k: hashlib.sha256(f"{seed}:{k}".encode("utf-8")).hexdigest(),
    )

    target_holdout = max(1, int(round(len(valid) * holdout_ratio)))
    holdout_keys: set[str] = set()
    holdout_recs: list[TrafficRecord] = []
    train_recs: list[TrafficRecord] = []

    for i, gk in enumerate(ordered_keys):
        remaining_groups = len(ordered_keys) - i
        # Never starve train set of at least 1 group
        if len(holdout_recs) < target_holdout and remaining_groups > 1:
            holdout_keys.add(gk)
            holdout_recs.extend(grouped[gk])
        else:
            train_recs.extend(grouped[gk])

    train_keys = set(ordered_keys) - holdout_keys
    overlap = len(train_keys & holdout_keys)
    assert overlap == 0, f"Internal split invariant broken: overlap={overlap}"

    manifest = SplitManifest(
        source_path=source_path,
        created_utc=utc_now_iso(),
        total_valid_records=len(valid),
        train_count=len(train_recs),
        holdout_count=len(holdout_recs),
        holdout_ratio=round(len(holdout_recs) / len(valid), 4),
        train_groups=len(train_keys),
        holdout_groups=len(holdout_keys),
        group_overlap_count=overlap,
        holdout_sha256="",  # Filled once written to disk
        train_sha256="",
    )
    return train_recs, holdout_recs, manifest


def _to_specforge_sharegpt(rec: TrafficRecord) -> dict[str, Any]:
    """Convert TrafficRecord to ShareGPT conversation schema used by `sgl-project/SpecForge`."""
    role_map = {"system": "system", "user": "human", "assistant": "gpt"}
    convs: list[dict[str, str]] = []
    for m in rec.messages:
        role = role_map.get(str(m.get("role", "user")).lower(), "human")
        val = str(m.get("content", ""))
        if val:
            convs.append({"from": role, "value": val})
    convs.append({"from": "gpt", "value": rec.completion_text})
    return {
        "id": rec.request_id,
        "conversations": convs,
    }


def _to_speculators_messages(rec: TrafficRecord) -> dict[str, Any]:
    """Convert TrafficRecord to OpenAI messages schema used by `vllm-project/Speculators`."""
    msgs = [{"role": str(m.get("role", "user")), "content": str(m.get("content", ""))} for m in rec.messages]
    msgs.append({"role": "assistant", "content": rec.completion_text})
    return {
        "id": rec.request_id,
        "messages": msgs,
    }


def _write_jsonl_dicts(rows: list[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def _make_executable(path: Path) -> None:
    st = os.stat(path)
    os.chmod(path, st.st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


@dataclass
class CompileBuildResult:
    """Output manifest from `gpudyno jit compile`."""

    status: str  # "WORKSPACE_READY" | "EXECUTED_OK" | "EXECUTED_FAILED" | "VRAM_OOM"
    out_dir: str
    target_model: str
    generic_eagle3_baseline: str
    engine: str
    backend: str
    algorithm: str
    gpu_key: str
    dtype: str
    num_speculative_tokens: int
    split_manifest: dict[str, Any]
    traffic_analysis: dict[str, Any]
    files: dict[str, str] = field(default_factory=dict)
    commands: dict[str, str] = field(default_factory=dict)
    execution: dict[str, Any] | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compile_traffic_draft(
    traffic_jsonl: Path,
    out_dir: Path,
    target_model: str,
    engine: str = "sglang",
    backend: str = "specforge",
    algorithm: str = "eagle3",
    gpu_key: str = "h200",
    dtype: str = "fp8",
    holdout_ratio: float = 0.20,
    seed: int = 42,
    epochs: int = 3,
    learning_rate: float = 1e-4,
    num_speculative_tokens: int = 5,
    generic_draft_model: str | None = None,
    scaling_sizes: tuple[int, ...] = (1000, 5000, 20000, 100000),
    execute: bool = False,
    allow_oom_override: bool = False,
) -> CompileBuildResult:
    """Build (and optionally execute) an EAGLE-3 / P-EAGLE traffic compilation workspace."""
    eng = engine.lower().strip()
    if eng not in ("sglang", "vllm"):
        raise ValueError(f"Unsupported engine '{engine}'. Choose 'sglang' or 'vllm'.")
    bk = backend.lower().strip()
    if bk not in ("specforge", "speculators"):
        raise ValueError(f"Unsupported backend '{backend}'. Choose 'specforge' or 'speculators'.")
    alg = algorithm.lower().strip()
    if alg not in ("eagle3", "p-eagle"):
        raise ValueError(f"Unsupported algorithm '{algorithm}'. Choose 'eagle3' or 'p-eagle'.")

    src_path = Path(traffic_jsonl)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    records = load_traffic_jsonl(src_path)
    analysis = analyze_traffic_records(
        records,
        source_path=str(src_path),
        target_model=target_model,
        gpu_key=gpu_key,
        dtype=dtype,
    )

    train_recs, holdout_recs, split = split_traffic_leak_proof(
        records,
        holdout_ratio=holdout_ratio,
        seed=seed,
        source_path=str(src_path),
    )

    train_raw_path = write_traffic_jsonl(train_recs, out / "train.jsonl")
    holdout_raw_path = write_traffic_jsonl(holdout_recs, out / "holdout.jsonl")
    split.train_sha256 = _file_sha256(train_raw_path)
    split.holdout_sha256 = _file_sha256(holdout_raw_path)

    # Export backend-specific training datasets
    sf_rows = [_to_specforge_sharegpt(r) for r in train_recs]
    sp_rows = [_to_speculators_messages(r) for r in train_recs]
    sf_train_path = _write_jsonl_dicts(sf_rows, out / "train_specforge.jsonl")
    sp_train_path = _write_jsonl_dicts(sp_rows, out / "train_speculators.jsonl")

    # Emit nested scaling-law slices inside train only (all share identical frozen holdout.jsonl)
    slices_dir = out / "slices"
    slices_dir.mkdir(exist_ok=True)
    emitted_slices: dict[str, int] = {}
    for n in scaling_sizes:
        if n < len(train_recs):
            key = f"n_{n}"
            _write_jsonl_dicts(sf_rows[:n], slices_dir / f"train_specforge_{key}.jsonl")
            _write_jsonl_dicts(sp_rows[:n], slices_dir / f"train_speculators_{key}.jsonl")
            emitted_slices[key] = n
    # Always emit a full slice + a 50% slice for small smoke tests
    if len(train_recs) >= 4 and not emitted_slices:
        half = len(train_recs) // 2
        _write_jsonl_dicts(sf_rows[:half], slices_dir / f"train_specforge_n_{half}.jsonl")
        _write_jsonl_dicts(sp_rows[:half], slices_dir / f"train_speculators_n_{half}.jsonl")
        emitted_slices[f"n_{half}"] = half
    emitted_slices[f"n_{len(train_recs)}_all"] = len(train_recs)
    split.scaling_slices = emitted_slices

    split_path = out / "split_manifest.json"
    split_path.write_text(json.dumps(split.to_dict(), indent=2), encoding="utf-8")

    draft_out_dir = out / "compiled_draft"
    generic_ref = (
        generic_draft_model
        or GENERIC_EAGLE3_BASELINES.get(target_model.lower())
        or "<SET_GENERIC_EAGLE3_HF_MODEL>"
    )

    q_target = shlex.quote(target_model)
    q_generic = shlex.quote(generic_ref)
    q_draft_dir = shlex.quote(str(draft_out_dir.resolve()))
    q_sf_data = shlex.quote(str(sf_train_path.resolve()))
    q_sp_data = shlex.quote(str(sp_train_path.resolve()))
    q_holdout = shlex.quote(str(holdout_raw_path.resolve()))

    # Training scripts (SpecForge for SGLang, Speculators for vLLM)
    specforge_script = out / "train_specforge.sh"
    specforge_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# Generated by `gpudyno jit compile` (Apache-2.0)\n"
        "# Requires: https://github.com/sgl-project/SpecForge installed on a CUDA GPU node\n"
        f"TARGET_MODEL={q_target}\n"
        f"TRAIN_DATA={q_sf_data}\n"
        f"OUTPUT_DIR={q_draft_dir}\n"
        f"EPOCHS=${{EPOCHS:-{epochs}}}\n"
        f"LR=${{LR:-{learning_rate}}}\n"
        "GPUS=${GPUS:-1}\n"
        f"ALGORITHM=${{ALGORITHM:-{alg}}}\n"
        "\n"
        'echo "[gpudyno jit] Starting SpecForge ${ALGORITHM} compilation -> ${OUTPUT_DIR}"\n'
        "torchrun --standalone --nproc_per_node=\"${GPUS}\" \\\n"
        "  -m specforge.scripts.train_eagle3_online \\\n"
        "  --target-model-path \"${TARGET_MODEL}\" \\\n"
        "  --train-data-path \"${TRAIN_DATA}\" \\\n"
        "  --output-dir \"${OUTPUT_DIR}\" \\\n"
        "  --num-epochs \"${EPOCHS}\" \\\n"
        "  --learning-rate \"${LR}\" \\\n"
        "  --tp-size \"${GPUS}\"\n",
        encoding="utf-8",
    )
    _make_executable(specforge_script)

    speculators_script = out / "train_speculators.sh"
    speculators_script.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "# Generated by `gpudyno jit compile` (Apache-2.0)\n"
        "# Requires: https://github.com/vllm-project/speculators installed on a CUDA GPU node\n"
        f"TARGET_MODEL={q_target}\n"
        f"TRAIN_DATA={q_sp_data}\n"
        f"OUTPUT_DIR={q_draft_dir}\n"
        f"EPOCHS=${{EPOCHS:-{epochs}}}\n"
        f"LR=${{LR:-{learning_rate}}}\n"
        "\n"
        'echo "[gpudyno jit] Starting vLLM Speculators EAGLE-3 compilation -> ${OUTPUT_DIR}"\n'
        "speculators train eagle3 \\\n"
        "  --verifier-name-or-path \"${TARGET_MODEL}\" \\\n"
        "  --train-data-path \"${TRAIN_DATA}\" \\\n"
        "  --output-dir \"${OUTPUT_DIR}\" \\\n"
        "  --num-train-epochs \"${EPOCHS}\" \\\n"
        "  --learning-rate \"${LR}\"\n",
        encoding="utf-8",
    )
    _make_executable(speculators_script)

    # 3-way apples-to-apples serving scripts (Stock vs Generic EAGLE-3 vs Traffic-Compiled EAGLE-3)
    if eng == "sglang":
        serve_stock_cmd = (
            f"python3 -m sglang.launch_server --model-path {q_target} --port 30000 --host 0.0.0.0"
        )
        serve_generic_cmd = (
            f"python3 -m sglang.launch_server --model-path {q_target} "
            f"--speculative-algorithm EAGLE3 --speculative-draft-model-path {q_generic} "
            f"--speculative-num-steps {num_speculative_tokens} --port 30001 --host 0.0.0.0"
        )
        serve_compiled_cmd = (
            f"python3 -m sglang.launch_server --model-path {q_target} "
            f"--speculative-algorithm EAGLE3 --speculative-draft-model-path {q_draft_dir} "
            f"--speculative-num-steps {num_speculative_tokens} --port 30002 --host 0.0.0.0"
        )
    else:
        parallel_flag = "true" if alg == "p-eagle" else "false"
        gen_cfg = shlex.quote(
            json.dumps(
                {
                    "method": "eagle3",
                    "model": generic_ref,
                    "num_speculative_tokens": num_speculative_tokens,
                    "parallel_drafting": alg == "p-eagle",
                }
            )
        )
        comp_cfg = shlex.quote(
            json.dumps(
                {
                    "method": "eagle3",
                    "model": str(draft_out_dir.resolve()),
                    "num_speculative_tokens": num_speculative_tokens,
                    "parallel_drafting": alg == "p-eagle",
                }
            )
        )
        serve_stock_cmd = f"vllm serve {q_target} --port 30000 --host 0.0.0.0"
        serve_generic_cmd = (
            f"vllm serve {q_target} --speculative-config {gen_cfg} --port 30001 --host 0.0.0.0"
        )
        serve_compiled_cmd = (
            f"vllm serve {q_target} --speculative-config {comp_cfg} --port 30002 --host 0.0.0.0"
        )
        _ = parallel_flag

    for fname, cmd_str in (
        ("serve_stock.sh", serve_stock_cmd),
        ("serve_generic_eagle3.sh", serve_generic_cmd),
        ("serve_jit_compiled.sh", serve_compiled_cmd),
    ):
        sp = out / fname
        sp.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\nexec {cmd_str}\n", encoding="utf-8")
        _make_executable(sp)

    verify_cmd = (
        f"gpudyno jit verify --holdout {q_holdout} --split-manifest {shlex.quote(str(split_path.resolve()))} "
        f"--stock http://127.0.0.1:30000 --generic http://127.0.0.1:30001 "
        f"--compiled http://127.0.0.1:30002 --gpu {shlex.quote(gpu_key)} "
        f"--out {shlex.quote(str((out / 'dyno_verification.json').resolve()))}"
    )
    verify_script = out / "verify_3way.sh"
    verify_script.write_text(f"#!/usr/bin/env bash\nset -euo pipefail\nexec {verify_cmd}\n", encoding="utf-8")
    _make_executable(verify_script)

    notes: list[str] = [
        f"Leak-proof split verified: {split.train_groups} train groups, {split.holdout_groups} holdout groups, 0 overlap.",
        f"Frozen holdout SHA-256: {split.holdout_sha256[:16]}...",
        f"Scaling-law slices emitted: {', '.join(f'{k}={v}' for k, v in split.scaling_slices.items())}",
    ]

    status = "WORKSPACE_READY"
    execution_info: dict[str, Any] | None = None

    if not analysis.draft_fits_vram and not allow_oom_override:
        status = "VRAM_OOM"
        notes.append(
            f"Pre-flight VRAM gate failed: {analysis.target_weights_gb:.1f} GB weights + "
            f"{analysis.eagle3_draft_gb:.1f} GB draft exceeds 1x {gpu_key.upper()} ({analysis.gpu_vram_gb:.0f} GB). "
            "Pass --allow-oom-override for multi-GPU TP runs."
        )
    elif execute:
        chosen_script = specforge_script if bk == "specforge" else speculators_script
        required_bin = "torchrun" if bk == "specforge" else "speculators"
        if not shutil.which(required_bin):
            status = "EXECUTED_FAILED"
            execution_info = {
                "ran": False,
                "error": f"Required binary `{required_bin}` not found on PATH. Run {chosen_script} on your GPU node.",
            }
        else:
            proc = subprocess.run([str(chosen_script)], capture_output=True, text=True)
            status = "EXECUTED_OK" if proc.returncode == 0 else "EXECUTED_FAILED"
            execution_info = {
                "ran": True,
                "returncode": proc.returncode,
                "stdout_tail": proc.stdout[-2000:],
                "stderr_tail": proc.stderr[-2000:],
            }

    res = CompileBuildResult(
        status=status,
        out_dir=str(out.resolve()),
        target_model=target_model,
        generic_eagle3_baseline=generic_ref,
        engine=eng,
        backend=bk,
        algorithm=alg,
        gpu_key=gpu_key.lower(),
        dtype=dtype.lower(),
        num_speculative_tokens=num_speculative_tokens,
        split_manifest=split.to_dict(),
        traffic_analysis=analysis.to_dict(),
        files={
            "train_raw": str(train_raw_path.resolve()),
            "holdout_raw": str(holdout_raw_path.resolve()),
            "train_specforge": str(sf_train_path.resolve()),
            "train_speculators": str(sp_train_path.resolve()),
            "split_manifest": str(split_path.resolve()),
            "train_specforge_script": str(specforge_script.resolve()),
            "train_speculators_script": str(speculators_script.resolve()),
            "verify_script": str(verify_script.resolve()),
        },
        commands={
            "train": str((specforge_script if bk == "specforge" else speculators_script).resolve()),
            "serve_stock": serve_stock_cmd,
            "serve_generic_eagle3": serve_generic_cmd,
            "serve_jit_compiled": serve_compiled_cmd,
            "verify_3way": verify_cmd,
        },
        execution=execution_info,
        notes=notes,
    )
    (out / "compile_manifest.json").write_text(json.dumps(res.to_dict(), indent=2), encoding="utf-8")
    return res


def generate_synthetic_domain_trace(
    out_path: Path,
    domain: str = "coding_agent",
    count: int = 120,
    model: str = "meta-llama/Llama-3.3-70B-Instruct",
) -> Path:
    """Generate a realistic structured domain traffic trace for offline testing & smoke benchmarks.

    Domains:
      - `coding_agent`: unified git diffs & tool calls over recurring Python/TypeScript files
      - `json_tools`: strict JSON API extraction & enterprise work-order triage records
      - `sql_analytics`: recurring SQL analytical queries over standardized warehouse schemas
    """
    dom = domain.lower().strip()
    if dom not in ("coding_agent", "json_tools", "sql_analytics"):
        raise ValueError(f"Unsupported domain '{domain}'. Choose coding_agent, json_tools, or sql_analytics.")

    records: list[TrafficRecord] = []
    if dom == "coding_agent":
        sys_prompt = (
            "You are a senior systems coding agent. Respond ONLY with a unified diff patch and a "
            "structured JSON tool_call block verifying pytest."
        )
        modules = ["auth.py", "router.py", "cache.py", "billing.py", "scheduler.py", "metrics.py"]
        for i in range(count):
            mod = modules[i % len(modules)]
            session_id = i // 2  # Pairs of turns share a group_key to exercise leak-proof splitting
            user_prompt = (
                f"[task-{session_id:04d}] Fix timeout and retry handling in src/service/{mod} "
                f"for batch_size={(i % 8) + 1} with strict exponential backoff."
            )
            comp = (
                f"```diff\n--- a/src/service/{mod}\n+++ b/src/service/{mod}\n"
                f"@@ -42,6 +42,10 @@ def dispatch_request(client, payload, retries=3):\n"
                f"-    return client.send(payload)\n"
                f"+    for attempt in range(retries):\n"
                f"+        try:\n"
                f"+            return client.send(payload, timeout=15.0)\n"
                f"+        except TimeoutError:\n"
                f"+            if attempt == retries - 1:\n"
                f"+                raise\n"
                f"+            backoff_sleep(attempt, base=0.25)\n"
                f"```\n"
                f'<tool_call>{{"tool":"run_pytest","args":{{"path":"tests/test_{mod}","k":"timeout_{session_id}"}}}}</tool_call>'
            )
            sys_h = stable_text_hash(sys_prompt)
            pref_h = stable_text_hash(f"{sys_prompt}\n---\n{user_prompt[:64]}")
            grp_h = stable_text_hash(f"{sys_h}|task-{session_id:04d}")
            records.append(
                TrafficRecord(
                    request_id=f"syn_code_{i:05d}",
                    ts_utc=utc_now_iso(),
                    endpoint="/v1/chat/completions",
                    model=model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    completion_text=comp,
                    prompt_tokens=320 + (i % 40),
                    completion_tokens=145 + (i % 18),
                    ttft_ms=112.0 + (i % 15),
                    tpot_ms=18.5 + (i % 5) * 0.3,
                    total_ms=2800.0 + (i % 100),
                    stream=True,
                    status_code=200,
                    system_hash=sys_h,
                    prefix_hash=pref_h,
                    group_key=grp_h,
                )
            )
    elif dom == "json_tools":
        sys_prompt = (
            "Classify incoming facility work orders and emit strict JSON with keys: "
            "category, priority, sla_hours, dispatch_team, requires_shutdown, summary."
        )
        cats = ["HVAC", "ELECTRICAL", "PLUMBING", "ELEVATOR", "SECURITY"]
        teams = ["mech_ops", "grid_ops", "water_ops", "vert_ops", "sec_ops"]
        for i in range(count):
            c_idx = i % len(cats)
            bldg = f"BLDG-{(i // 3) % 25:03d}"
            user_prompt = f"WorkOrder #{10000 + i} site={bldg}: sensor alarm triggered on unit {c_idx + 1}."
            comp = json.dumps(
                {
                    "category": cats[c_idx],
                    "priority": "P1" if (i % 4 == 0) else "P2",
                    "sla_hours": 4 if (i % 4 == 0) else 24,
                    "dispatch_team": teams[c_idx],
                    "requires_shutdown": (i % 4 == 0),
                    "summary": f"Inspect {cats[c_idx]} unit {c_idx + 1} at {bldg} and verify sensor reset.",
                },
                separators=(",", ":"),
            )
            sys_h = stable_text_hash(sys_prompt)
            grp_h = stable_text_hash(f"{sys_h}|{bldg}")
            records.append(
                TrafficRecord(
                    request_id=f"syn_json_{i:05d}",
                    ts_utc=utc_now_iso(),
                    endpoint="/v1/chat/completions",
                    model=model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    completion_text=comp,
                    prompt_tokens=180 + (i % 25),
                    completion_tokens=72 + (i % 10),
                    ttft_ms=85.0 + (i % 10),
                    tpot_ms=17.8 + (i % 4) * 0.2,
                    total_ms=1380.0 + (i % 80),
                    stream=True,
                    status_code=200,
                    system_hash=sys_h,
                    prefix_hash=stable_text_hash(sys_prompt + bldg),
                    group_key=grp_h,
                )
            )
    else:
        sys_prompt = "Generate DuckDB/Postgres SQL for warehouse analytics over table gpu_telemetry_runs."
        skus = ["h200", "h100", "b200", "a100", "l40s"]
        for i in range(count):
            sku = skus[i % len(skus)]
            win = 7 * ((i % 4) + 1)
            user_prompt = f"Query #{i}: compute p95 latency and total GPU cost for {sku} over last {win} days."
            comp = (
                "```sql\n"
                "SELECT gpu_sku, model_id, COUNT(*) AS runs,\n"
                "       PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY tpot_ms) AS p95_tpot_ms,\n"
                "       ROUND(SUM(gpu_seconds / 3600.0 * hourly_usd), 2) AS total_usd\n"
                "FROM gpu_telemetry_runs\n"
                f"WHERE gpu_sku = '{sku}' AND started_at >= NOW() - INTERVAL '{win} days'\n"
                "GROUP BY 1, 2\n"
                "ORDER BY total_usd DESC\n"
                "LIMIT 25;\n"
                "```"
            )
            sys_h = stable_text_hash(sys_prompt)
            grp_h = stable_text_hash(f"{sys_h}|q_{i // 2}")
            records.append(
                TrafficRecord(
                    request_id=f"syn_sql_{i:05d}",
                    ts_utc=utc_now_iso(),
                    endpoint="/v1/chat/completions",
                    model=model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    completion_text=comp,
                    prompt_tokens=210 + (i % 20),
                    completion_tokens=96 + (i % 12),
                    ttft_ms=92.0 + (i % 12),
                    tpot_ms=18.2 + (i % 4) * 0.25,
                    total_ms=1840.0 + (i % 90),
                    stream=True,
                    status_code=200,
                    system_hash=sys_h,
                    prefix_hash=stable_text_hash(sys_prompt + sku),
                    group_key=grp_h,
                )
            )

    return write_traffic_jsonl(records, out_path)
