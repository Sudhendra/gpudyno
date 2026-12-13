"""Zero-edit drop-in PyTorch execution wrapper (`gpudyno wrap -- python train.py`).

Injects a temporary `sitecustomize.py` ahead of `PYTHONPATH` so any unmodified
PyTorch training or inference command runs inside `FakeTensorMode` on CPU with
zero GPU allocation, captures GPU ops/VRAM/crashes, and prints a gpudyno report.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from .hardware import SPECS

_SITECUSTOMIZE_TEMPLATE = r'''
import atexit
import json
import os
import sys
import traceback
from pathlib import Path

_OUT_PATH = os.environ.get("GPUDYNO_WRAP_OUT")
_GPU_KEY = os.environ.get("GPUDYNO_WRAP_GPU", "h200")
_MAX_OPS = int(os.environ.get("GPUDYNO_WRAP_MAX_OPS", "2500"))
_PKG_SRC = os.environ.get("GPUDYNO_WRAP_SRC", "")
if _PKG_SRC and _PKG_SRC not in sys.path:
    sys.path.insert(0, _PKG_SRC)

_STATE = {"ops": [], "peak_bytes": 0, "live_bytes": 0, "seen": set(), "refs": [], "stopped": False, "error": None}
_ACTIVE_CMS = []


def _install_gpudyno_wrap():
    try:
        import torch
        from torch._subclasses.fake_tensor import FakeTensorMode
        from torch.overrides import TorchFunctionMode
        from torch.utils._python_dispatch import TorchDispatchMode
        from gpudyno.analytical import simulate_elementwise, simulate_gemm
        from gpudyno.hardware import SPECS
        from gpudyno.tracer import (
            _CREATION_OP_PREFIXES,
            _FREE_OP_PREFIXES,
            _REDUCTION_OPS,
            _collect_tensors,
            _dtype_str_from_torch,
            _rewrite_cuda_args,
            _shim_cuda_for_cpu_dryrun,
            _tensor_nbytes,
        )
    except Exception as exc:
        _STATE["error"] = f"InitError: {exc}"
        return

    hw = SPECS.get(_GPU_KEY, SPECS["h200"])
    shim_cm = _shim_cuda_for_cpu_dryrun(torch)
    shim_cm.__enter__()
    fake_cm = FakeTensorMode(allow_non_fake_inputs=True)
    fake_cm.__enter__()

    class _WrapCudaRewriteMode(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            a2, kw2 = _rewrite_cuda_args(args, kwargs or {})
            return func(*a2, **kw2)

    fn_cm = _WrapCudaRewriteMode()
    fn_cm.__enter__()
    _ACTIVE_CMS.extend([shim_cm, fake_cm, fn_cm])

    class _WrapAtenMode(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            out = func(*args, **kwargs)
            if _STATE["stopped"]:
                return out
            op_str = str(func)
            if any(op_str.startswith(p) for p in _FREE_OP_PREFIXES) or any(
                op_str.startswith(p) for p in _CREATION_OP_PREFIXES
            ):
                return out
            in_t, out_t = [], []
            _collect_tensors(args, in_t, torch)
            _collect_tensors(kwargs, in_t, torch)
            _collect_tensors(out, out_t, torch)
            for t in out_t:
                try:
                    sid = id(t.untyped_storage())
                    if sid not in _STATE["seen"]:
                        _STATE["seen"].add(sid)
                        _STATE["refs"].append(t.untyped_storage())
                        _STATE["live_bytes"] += _tensor_nbytes(t)
                        if _STATE["live_bytes"] > _STATE["peak_bytes"]:
                            _STATE["peak_bytes"] = _STATE["live_bytes"]
                except Exception:
                    pass
            in_b = sum(_tensor_nbytes(t) for t in in_t)
            out_b = sum(_tensor_nbytes(t) for t in out_t)
            short = op_str.split(".")[1] if "." in op_str else op_str
            sim = None
            label = f"aten.{short}"
            if short == "mm" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                a, b = args[0], args[1]
                dt = _dtype_str_from_torch(a.dtype)
                sim = simulate_gemm(m=int(a.shape[0]), n=int(b.shape[1]), k=int(a.shape[1]), dtype=dt, hw=hw)
                label = f"gemm({a.shape[0]}x{a.shape[1]}@{b.shape[1]}, {dt})"
            elif short == "addmm" and len(args) >= 3 and isinstance(args[1], torch.Tensor) and isinstance(args[2], torch.Tensor):
                a, b = args[1], args[2]
                dt = _dtype_str_from_torch(a.dtype)
                sim = simulate_gemm(m=int(a.shape[0]), n=int(b.shape[1]), k=int(a.shape[1]), dtype=dt, hw=hw)
                label = f"addmm({a.shape[0]}x{a.shape[1]}@{b.shape[1]}, {dt})"
            elif short == "bmm" and len(args) >= 2 and isinstance(args[0], torch.Tensor) and isinstance(args[1], torch.Tensor):
                a, b = args[0], args[1]
                dt = _dtype_str_from_torch(a.dtype)
                sim = simulate_gemm(m=int(a.shape[1]), n=int(b.shape[2]), k=int(a.shape[2]), batch=int(a.shape[0]), dtype=dt, hw=hw)
                label = f"bmm({a.shape[0]}x{a.shape[1]}x{a.shape[2]}@{b.shape[2]}, {dt})"
            elif (in_b + out_b) > 0:
                sim = simulate_elementwise(
                    bytes_read=max(in_b, 1),
                    bytes_write=max(out_b, 1),
                    is_reduction=(short in _REDUCTION_OPS),
                    hw=hw,
                )
            if sim is not None:
                _STATE["ops"].append(
                    {
                        "label": label,
                        "predicted_us": round(sim.predicted_us, 3),
                        "sol_us": round(sim.sol_us, 3),
                        "bottleneck": sim.bottleneck,
                    }
                )
                if len(_STATE["ops"]) >= _MAX_OPS:
                    _STATE["stopped"] = True
            return out

    disp_cm = _WrapAtenMode()
    disp_cm.__enter__()
    _ACTIVE_CMS.append(disp_cm)

    def _finish():
        if not _OUT_PATH:
            return
        ops = _STATE["ops"]
        total_us = sum(o["predicted_us"] for o in ops)
        sol_us = sum(o["sol_us"] for o in ops)
        vram_gb = _STATE["peak_bytes"] / 1e9
        bneck = max(ops, key=lambda o: o["predicted_us"])["bottleneck"] if ops else "NO_OPS"
        payload = {
            "gpu_key": _GPU_KEY,
            "gpu_name": hw.name,
            "status": "OOM" if vram_gb > hw.hbm_capacity_gb * 0.94 else ("OK" if ops else "NO_OPS"),
            "ops_traced": len(ops),
            "op_limit_reached": _STATE["stopped"],
            "total_us": round(total_us, 2),
            "sol_us": round(sol_us, 2),
            "overall_sol_pct": round((sol_us / total_us) * 100.0, 1) if total_us > 0 else 0.0,
            "peak_vram_gb": round(vram_gb, 3),
            "hbm_capacity_gb": hw.hbm_capacity_gb,
            "primary_bottleneck": bneck,
            "top_ops": sorted(ops, key=lambda o: o["predicted_us"], reverse=True)[:8],
            "error": _STATE["error"],
        }
        Path(_OUT_PATH).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    atexit.register(_finish)


if _OUT_PATH:
    _install_gpudyno_wrap()
'''


def wrap_python_command(
    command: list[str],
    gpu: str = "h200",
    max_ops: int = 2500,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Run an unmodified Python/PyTorch command under FakeTensorMode on CPU and return gpudyno report."""
    gk = gpu.lower()
    if gk not in SPECS:
        raise ValueError(f"Unsupported GPU '{gpu}'. Choose from: {', '.join(SPECS.keys())}")
    if not command:
        raise ValueError("Provide a command after `--`, e.g. `gpudyno wrap -- python train.py`.")

    cmd = list(command)
    if cmd[0] in ("python", "python3"):
        cmd[0] = sys.executable

    pkg_src = str(Path(__file__).resolve().parents[1])
    with tempfile.TemporaryDirectory(prefix="gpudyno_wrap_") as td:
        td_path = Path(td)
        (td_path / "sitecustomize.py").write_text(_SITECUSTOMIZE_TEMPLATE, encoding="utf-8")
        out_json = td_path / "wrap_report.json"

        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{td_path}{os.pathsep}{pkg_src}" + (f"{os.pathsep}{existing_pp}" if existing_pp else "")
        env["GPUDYNO_WRAP_OUT"] = str(out_json)
        env["GPUDYNO_WRAP_GPU"] = gk
        env["GPUDYNO_WRAP_MAX_OPS"] = str(max_ops)
        env["GPUDYNO_WRAP_SRC"] = pkg_src

        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s)
        report: dict[str, Any] = {}
        if out_json.exists():
            report = json.loads(out_json.read_text(encoding="utf-8"))
        else:
            report = {
                "gpu_key": gk,
                "gpu_name": SPECS[gk].name,
                "status": "CRASH_DETECTED" if proc.returncode != 0 else "NO_OPS",
                "ops_traced": 0,
                "total_us": 0.0,
                "peak_vram_gb": 0.0,
                "hbm_capacity_gb": SPECS[gk].hbm_capacity_gb,
                "primary_bottleneck": "RUNTIME_ERROR" if proc.returncode != 0 else "NO_OPS",
            }
        report["command"] = command
        report["exit_code"] = proc.returncode
        if proc.returncode != 0:
            report["status"] = "CRASH_DETECTED"
            report["stderr_tail"] = "\n".join(proc.stderr.splitlines()[-15:])
        return report
