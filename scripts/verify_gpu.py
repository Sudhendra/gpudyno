#!/usr/bin/env python3
"""Standalone Multi-GPU Bare-Metal Verification, Calibration & Hardware Certifier Probe (`gpudyno`).

Run on any NVIDIA GPU (B200, H200, H100, A100, L40S, or custom CUDA GPU) on RunPod, Modal, Lambda, or bare metal:
    python3 verify_gpu.py --soak 60 --out gpu_certified_receipt.json

Then score accuracy & issue a signed hardware certificate locally on CPU:
    gpudyno compare gpu_certified_receipt.json
    gpudyno certify gpu_certified_receipt.json
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore", category=FutureWarning)

SKU_THRESHOLDS = {
    "b200": {"hbm_fail": 5.80, "plim_fail": 900.0, "sm_fail": 1750.0, "droop_fail": 12.0},
    "h200": {"hbm_fail": 4.00, "plim_fail": 650.0, "sm_fail": 1800.0, "droop_fail": 12.0},
    "h100": {"hbm_fail": 2.65, "plim_fail": 650.0, "sm_fail": 1800.0, "droop_fail": 12.0},
    "h100_pcie": {"hbm_fail": 1.55, "plim_fail": 315.0, "sm_fail": 1600.0, "droop_fail": 14.0},
    "a100": {"hbm_fail": 1.55, "plim_fail": 350.0, "sm_fail": 1300.0, "droop_fail": 15.0},
    "a100_pcie": {"hbm_fail": 1.45, "plim_fail": 270.0, "sm_fail": 1300.0, "droop_fail": 15.0},
    "l40s": {"hbm_fail": 0.54, "plim_fail": 315.0, "sm_fail": 2300.0, "droop_fail": 15.0},
}


def _detect_gpu_key(gpu_name, plim_w=None):
    low = (gpu_name or "").lower()
    if "b200" in low:
        return "b200"
    if "h200" in low:
        return "h200"
    if "h100" in low:
        if "pcie" in low or "nvl" in low or (plim_w is not None and plim_w <= 420.0):
            return "h100_pcie"
        return "h100"
    if "a100" in low:
        if "pcie" in low or (plim_w is not None and plim_w <= 320.0 and "sxm" not in low):
            return "a100_pcie"
        return "a100"
    if "l40s" in low:
        return "l40s"
    return "custom"


def _sdpa_gqa(q, k, v, is_causal=True):
    """Call PyTorch SDPA with native enable_gqa on PyTorch 2.5+, or repeat_interleave fallback on 2.4."""
    qh, kvh = q.shape[1], k.shape[1]
    if qh == kvh:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    try:
        return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)
    except TypeError:
        rep = qh // kvh
        return F.scaled_dot_product_attention(
            q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=is_causal
        )

THROTTLE_BITS = {
    0x0000000000000001: "GPU_IDLE",
    0x0000000000000002: "APPLICATIONS_CLOCKS_SETTING",
    0x0000000000000004: "SW_POWER_CAP",
    0x0000000000000008: "HW_SLOWDOWN",
    0x0000000000000010: "SYNC_BOOST",
    0x0000000000000020: "SW_THERMAL_SLOWDOWN",
    0x0000000000000040: "HW_THERMAL_SLOWDOWN",
    0x0000000000000080: "HW_POWER_BRAKE",
    0x0000000000000100: "DISPLAY_CLOCK_SETTING",
}


def decode_throttles(mask):
    """Decode NVML throttle bitmask into human names, excluding benign GPU_IDLE (0x1)."""
    if isinstance(mask, str):
        try:
            mask = int(mask, 16) if mask.startswith("0x") else int(mask)
        except Exception:
            return []
    out = []
    for bit, name in THROTTLE_BITS.items():
        if bit == 0x1:
            continue
        if mask & bit:
            out.append(name)
    return out


def query_nvidia_smi(fields):
    cmd = ["nvidia-smi", f"--query-gpu={','.join(fields)}", "--format=csv,noheader,nounits"]
    out = subprocess.check_output(cmd, text=True).strip().splitlines()[0]
    return [x.strip() for x in out.split(",")]


def compute_canonical_sha256(receipt):
    payload = {k: v for k, v in receipt.items() if k != "integrity"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class NVMLSampler:
    """High-frequency (20 Hz pynvml, or 4 Hz nvidia-smi fallback) GPU telemetry + ECC sampler."""

    FIELDS = [
        "clocks.current.sm",
        "clocks.current.memory",
        "power.draw.instant",
        "power.limit",
        "temperature.gpu",
        "pstate",
        "clocks_event_reasons.active",
    ]

    def __init__(self):
        self.samples = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._nvml = None
        self._handle = None
        self.sampler_backend = "nvidia-smi-4hz"
        self.energy_start_mj = None
        self.energy_end_mj = None
        self.ecc_before = None
        self.ecc_after = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self._nvml = pynvml
            self.sampler_backend = "pynvml-20hz"
        except Exception:
            self._nvml = None

    def read_ecc_counts(self):
        if self._nvml is not None:
            nv = self._nvml
            h = self._handle
            try:
                sbe = int(nv.nvmlDeviceGetTotalEccErrors(h, nv.NVML_MEMORY_ERROR_TYPE_CORRECTED, nv.NVML_VOLATILE_ECC))
                dbe = int(nv.nvmlDeviceGetTotalEccErrors(h, nv.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, nv.NVML_VOLATILE_ECC))
                return {"sbe": sbe, "dbe": dbe, "source": "pynvml"}
            except Exception:
                pass
        try:
            vals = query_nvidia_smi(["ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total"])
            sbe = int(vals[0]) if vals[0].isdigit() else 0
            dbe = int(vals[1]) if vals[1].isdigit() else 0
            return {"sbe": sbe, "dbe": dbe, "source": "nvidia-smi"}
        except Exception:
            return None

    def start(self):
        self.ecc_before = self.read_ecc_counts()
        if self._nvml is not None:
            try:
                self.energy_start_mj = self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
            except Exception:
                pass
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.ecc_after = self.read_ecc_counts()
        if self._nvml is not None:
            try:
                self.energy_end_mj = self._nvml.nvmlDeviceGetTotalEnergyConsumption(self._handle)
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def ecc_summary(self):
        if not self.ecc_before or not self.ecc_after:
            return {"available": False}
        return {
            "available": True,
            "source": self.ecc_after.get("source", "unknown"),
            "sbe_before": self.ecc_before["sbe"],
            "sbe_after": self.ecc_after["sbe"],
            "sbe_delta": max(0, self.ecc_after["sbe"] - self.ecc_before["sbe"]),
            "dbe_before": self.ecc_before["dbe"],
            "dbe_after": self.ecc_after["dbe"],
            "dbe_delta": max(0, self.ecc_after["dbe"] - self.ecc_before["dbe"]),
        }

    def _run(self):
        if self._nvml is not None:
            nv = self._nvml
            h = self._handle
            while not self._stop.is_set():
                try:
                    sm_clk = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_SM))
                    mem_clk = float(nv.nvmlDeviceGetClockInfo(h, nv.NVML_CLOCK_MEM))
                    pwr = float(nv.nvmlDeviceGetPowerUsage(h)) / 1000.0
                    plim = float(nv.nvmlDeviceGetEnforcedPowerLimit(h)) / 1000.0
                    temp = float(nv.nvmlDeviceGetTemperature(h, nv.NVML_TEMPERATURE_GPU))
                    mask = int(nv.nvmlDeviceGetCurrentClocksThrottleReasons(h))
                    self.samples.append({
                        "ts": time.time(),
                        "sm_clk_mhz": sm_clk,
                        "mem_clk_mhz": mem_clk,
                        "power_w": pwr,
                        "power_limit_w": plim,
                        "temp_c": temp,
                        "throttle_names": decode_throttles(mask),
                    })
                except Exception:
                    pass
                time.sleep(0.05)
        else:
            while not self._stop.is_set():
                try:
                    vals = query_nvidia_smi(self.FIELDS)
                    self.samples.append({
                        "ts": time.time(),
                        "sm_clk_mhz": float(vals[0]),
                        "mem_clk_mhz": float(vals[1]),
                        "power_w": float(vals[2]),
                        "power_limit_w": float(vals[3]),
                        "temp_c": float(vals[4]),
                        "throttle_names": decode_throttles(vals[6]),
                    })
                except Exception:
                    pass
                time.sleep(0.25)

    def window_summary(self, t_start, t_end):
        win = [s for s in self.samples if t_start <= s["ts"] <= t_end]
        if not win:
            return {}
        throttles = sorted({t for s in win for t in s.get("throttle_names", [])})
        return {
            "n_samples": len(win),
            "sm_clk_med_mhz": round(statistics.median([s["sm_clk_mhz"] for s in win]), 1),
            "sm_clk_min_mhz": round(min(s["sm_clk_mhz"] for s in win), 1),
            "power_med_w": round(statistics.median([s["power_w"] for s in win]), 1),
            "power_max_w": round(max(s["power_w"] for s in win), 1),
            "temp_max_c": round(max(s["temp_c"] for s in win), 1),
            "throttles": throttles,
        }

    def summary(self):
        if not self.samples:
            return {}
        def stats(k):
            v = [s[k] for s in self.samples if isinstance(s.get(k), (int, float))]
            return {"min": round(min(v), 2), "median": round(statistics.median(v), 2), "max": round(max(v), 2)} if v else None
        throttles = sorted({t for s in self.samples for t in s.get("throttle_names", [])})
        energy_j = (
            round((self.energy_end_mj - self.energy_start_mj) / 1000.0, 2)
            if (self.energy_start_mj is not None and self.energy_end_mj is not None)
            else None
        )
        return {
            "backend": self.sampler_backend,
            "n_samples": len(self.samples),
            "sm_clock_mhz": stats("sm_clk_mhz"),
            "mem_clock_mhz": stats("mem_clk_mhz"),
            "power_w": stats("power_w"),
            "power_limit_w": stats("power_limit_w"),
            "temp_c": stats("temp_c"),
            "active_throttles": throttles,
            "energy_joules": energy_j,
        }


class BenchLlamaBlock(nn.Module):
    """Held-out Llama-style GQA + SwiGLU Transformer block (fused or unfused RMSNorm)."""

    def __init__(self, hidden, inter, n_q_heads, n_kv_heads, head_dim, fused_norm=True):
        super().__init__()
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.fused_norm = fused_norm
        self.norm1_w = nn.Parameter(torch.ones(hidden))
        self.norm2_w = nn.Parameter(torch.ones(hidden))
        self.qkv = nn.Linear(hidden, (n_q_heads + 2 * n_kv_heads) * head_dim, bias=False)
        self.o_proj = nn.Linear(n_q_heads * head_dim, hidden, bias=False)
        self.gate_up = nn.Linear(hidden, 2 * inter, bias=False)
        self.down = nn.Linear(inter, hidden, bias=False)

    def _norm(self, x, w):
        if self.fused_norm and hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), w, 1e-6)
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w

    def forward(self, x):
        b, s, _ = x.shape
        h = self._norm(x, self.norm1_w)
        qkv = self.qkv(h)
        q_dim = self.n_q_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v = torch.split(qkv, [q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(b, s, self.n_q_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        attn = _sdpa_gqa(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, s, q_dim)
        x = x + self.o_proj(attn)
        h2 = self._norm(x, self.norm2_w)
        gate, up = self.gate_up(h2).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


def flush_l2(buf):
    buf.zero_()


def bench_graph(fn, flush_buf, sampler, warmup=8, repeats=30):
    """Time a callable inside a CUDA Graph with cold-L2 flush and per-op NVML window."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()

    t0 = time.time()
    runs_us = []
    for _ in range(repeats):
        flush_l2(flush_buf)
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        g.replay()
        e.record()
        torch.cuda.synchronize()
        runs_us.append(s.elapsed_time(e) * 1000.0)
    t1 = time.time()
    runs_sorted = sorted(runs_us)
    return {
        "median_us": statistics.median(runs_sorted),
        "p10_us": runs_sorted[int(0.1 * len(runs_sorted))],
        "p90_us": runs_sorted[min(len(runs_sorted) - 1, int(0.9 * len(runs_sorted)))],
        "runs_us": [round(x, 3) for x in runs_us],
        "telemetry": sampler.window_summary(t0, t1),
    }


def run_thermal_soak(duration_s, sampler, droop_fail_pct=12.0, vram_gb=80.0):
    """Sustained BF16 GEMM thermal ramp to catch first-minute throttling cliffs."""
    if duration_s <= 0:
        return None
    dim = 8192 if vram_gb >= 24.0 else 4096
    a = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
    b = torch.randn((dim, dim), dtype=torch.bfloat16, device="cuda")
    t_start = time.time()
    iters = 0
    while (time.time() - t_start) < duration_s:
        _ = torch.matmul(a, b)
        iters += 1
        if iters % 8 == 0:
            torch.cuda.synchronize()
    torch.cuda.synchronize()
    t_end = time.time()
    del a, b

    win = [s for s in sampler.samples if t_start <= s["ts"] <= t_end]
    if not win:
        return {"duration_s": round(t_end - t_start, 2), "iterations": iters, "n_samples": 0}
    n = len(win)
    first_slice = win[: max(1, n // 5)]
    last_slice = win[-max(1, n // 4):]
    init_clk = statistics.median([s["sm_clk_mhz"] for s in first_slice])
    sust_clk = statistics.median([s["sm_clk_mhz"] for s in last_slice])
    droop_pct = max(0.0, (init_clk - sust_clk) / max(init_clk, 1.0) * 100.0)
    throttles = sorted({t for s in win for t in s.get("throttle_names", [])})
    thermal_th = [t for t in throttles if "THERMAL" in t or "POWER_BRAKE" in t or "HW_SLOWDOWN" in t]
    max_temp = max(s["temp_c"] for s in win)
    return {
        "duration_s": round(t_end - t_start, 2),
        "iterations": iters,
        "n_samples": n,
        "initial_sm_clk_mhz": round(init_clk, 1),
        "sustained_sm_clk_mhz": round(sust_clk, 1),
        "min_sm_clk_mhz": round(min(s["sm_clk_mhz"] for s in win), 1),
        "clock_droop_pct": round(droop_pct, 2),
        "max_temp_c": round(max_temp, 1),
        "median_power_w": round(statistics.median([s["power_w"] for s in win]), 1),
        "throttles": throttles,
        "thermal_cliff_detected": bool(droop_pct > droop_fail_pct or max_temp >= 87.0 or thermal_th),
    }


def run_host_io_checks(io_dir=None, net_url=None):
    """Measure PCIe H2D/D2H pinned bandwidth, local NVMe read/write, and optional network speed."""
    out = {}
    # 1. PCIe H2D / D2H (256 MiB pinned host buffer)
    try:
        n_bytes = 256 * 1024 * 1024
        host_t = torch.empty(n_bytes // 4, dtype=torch.float32, pin_memory=True)
        dev_t = torch.empty(n_bytes // 4, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
        h2d_times, d2h_times = [], []
        for _ in range(5):
            t0 = time.perf_counter()
            dev_t.copy_(host_t, non_blocking=False)
            torch.cuda.synchronize()
            h2d_times.append(time.perf_counter() - t0)
            t1 = time.perf_counter()
            host_t.copy_(dev_t, non_blocking=False)
            torch.cuda.synchronize()
            d2h_times.append(time.perf_counter() - t1)
        out["pcie_h2d_gb_s"] = round((n_bytes / statistics.median(h2d_times)) / 1e9, 2)
        out["pcie_d2h_gb_s"] = round((n_bytes / statistics.median(d2h_times)) / 1e9, 2)
        del host_t, dev_t
    except Exception as exc:
        out["pcie_error"] = str(exc)

    # 2. Local NVMe sequential write & read (128 MiB temp file, auto-deleted)
    try:
        chunk = os.urandom(4 * 1024 * 1024)
        chunks = 32  # 128 MiB
        total_b = len(chunk) * chunks
        with tempfile.NamedTemporaryFile(dir=io_dir, prefix="gpudyno_io_", delete=True) as tf:
            t0 = time.perf_counter()
            for _ in range(chunks):
                tf.write(chunk)
            tf.flush()
            os.fsync(tf.fileno())
            w_s = max(time.perf_counter() - t0, 1e-6)

            # Advise Linux kernel to drop page cache so read speed reflects real storage, not RAM cache
            if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                try:
                    os.posix_fadvise(tf.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                except Exception:
                    pass
            tf.seek(0)
            t1 = time.perf_counter()
            while tf.read(4 * 1024 * 1024):
                pass
            r_s = max(time.perf_counter() - t1, 1e-6)
        out["disk_write_mb_s"] = round((total_b / w_s) / 1e6, 1)
        out["disk_read_mb_s"] = round((total_b / r_s) / 1e6, 1)
    except Exception as exc:
        out["disk_error"] = str(exc)

    # 3. Optional outbound network check
    if net_url:
        try:
            t0 = time.perf_counter()
            req = urllib.request.Request(net_url, headers={"User-Agent": "gpudyno-certifier/3"})
            total_net = 0
            with urllib.request.urlopen(req, timeout=15) as resp:
                while total_net < 32 * 1024 * 1024:
                    buf = resp.read(1024 * 1024)
                    if not buf:
                        break
                    total_net += len(buf)
            dt_s = max(time.perf_counter() - t0, 1e-6)
            out["net_download_mb_s"] = round((total_net / dt_s) / 1e6, 1)
        except Exception as exc:
            out["net_error"] = str(exc)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", "--output", dest="out", default="gpu_measured_receipt.json")
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--soak", type=float, default=60.0, help="Sustained thermal soak seconds (default: 60)")
    ap.add_argument("--no-io-check", action="store_true", help="Skip PCIe and local NVMe I/O checks")
    ap.add_argument("--io-dir", default=None, help="Directory for local NVMe temp I/O test")
    ap.add_argument("--net-url", default=None, help="Optional URL for network throughput probe")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required!"
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    vram_gb = round(props.total_memory / 1e9, 2)

    try:
        smi = query_nvidia_smi([
            "uuid", "serial", "name", "pci.bus_id", "vbios_version",
            "driver_version", "clocks.max.sm", "clocks.max.memory", "memory.total", "power.default_limit"
        ])
    except Exception:
        smi = ["unknown"] * 10

    try:
        default_plim = float(smi[9])
    except Exception:
        default_plim = None

    triton_ver = None
    try:
        import triton
        triton_ver = getattr(triton, "__version__", "installed")
    except Exception:
        pass

    gpu_key = _detect_gpu_key(props.name, plim_w=default_plim)
    cc = f"sm_{props.major}{props.minor}"
    machine = {
        "gpu_uuid": smi[0],
        "gpu_serial": smi[1],
        "gpu_name": props.name,
        "gpu_key": gpu_key,
        "compute_capability": cc,
        "pci_bus_id": smi[3],
        "vbios": smi[4],
        "driver": smi[5],
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "torch": torch.__version__,
        "triton": triton_ver,
        "python": platform.python_version(),
        "sm_count": props.multi_processor_count,
        "l2_bytes": props.L2_cache_size,
        "total_mem_gb": vram_gb,
        "max_sm_clock_mhz": smi[6],
        "max_mem_clock_mhz": smi[7],
        "default_power_limit_w": default_plim,
        "hostname": platform.node(),
    }

    sampler = NVMLSampler()
    sampler.start()
    # Size cold-L2 flush buffer to at least 2.5x L2 cache (e.g. 320 MiB on B200 128 MiB L2, 240 MiB on L40S 96 MiB L2)
    flush_bytes = max(128 * 1024 * 1024, min(512 * 1024 * 1024, int(props.L2_cache_size * 2.5)))
    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.float32, device="cuda")

    # Health & Cold-HBM/GDDR6 Streaming Curve Probe (pure SM out-of-place add, avoiding DMA CE fallback)
    probe = {}
    probe_sizes = [
        ("hbm_16mb", 16 * 1024 * 1024),
        ("hbm_66mb", 66 * 1024 * 1024),
        ("hbm_128mb", 128 * 1024 * 1024),
        ("hbm_512mb", 512 * 1024 * 1024),
        ("hbm_1gb", 1024 * 1024 * 1024),
    ]
    if vram_gb >= 24.0:
        probe_sizes.append(("hbm_2gb", 2048 * 1024 * 1024))
    for label, total_bytes in probe_sizes:
        half_elems = (total_bytes // 2) // 4
        x = torch.randn(half_elems, dtype=torch.float32, device="cuda")
        y = torch.empty_like(x)
        res = bench_graph(lambda: torch.add(x, 1.0, out=y), flush_buf, sampler, warmup=5, repeats=20)
        bw_tb_s = (total_bytes / (res["median_us"] * 1e-6)) / 1e12
        probe[label] = {"median_us": round(res["median_us"], 2), "achieved_tb_s": round(bw_tb_s, 3)}
        print(f"[gpudyno-probe] {label:12s}  median={res['median_us']:8.2f} us  bw={bw_tb_s:.3f} TB/s")
        del x, y
    torch.cuda.empty_cache()

    empty_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(empty_g):
        pass
    empty_times = []
    for _ in range(50):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); empty_g.replay(); e.record(); torch.cuda.synchronize()
        empty_times.append(s.elapsed_time(e) * 1000.0)
    probe["empty_graph_us"] = round(statistics.median(empty_times), 3)

    suite = json.loads("""[
    {
        "id": "decode_qkv_m8_bf16",
        "op": "gemm",
        "m": 8,
        "n": 4096,
        "k": 8192,
        "dtype": "bf16"
    },
    {
        "id": "decode_qkv_m32_bf16",
        "op": "gemm",
        "m": 32,
        "n": 4096,
        "k": 8192,
        "dtype": "bf16"
    },
    {
        "id": "verify_proj_m256_bf16",
        "op": "gemm",
        "m": 256,
        "n": 8192,
        "k": 4096,
        "dtype": "bf16"
    },
    {
        "id": "prefill_mlp_m2048_bf16",
        "op": "gemm",
        "m": 2048,
        "n": 8192,
        "k": 8192,
        "dtype": "bf16"
    },
    {
        "id": "gemm_4096_bf16",
        "op": "gemm",
        "m": 4096,
        "n": 4096,
        "k": 4096,
        "dtype": "bf16"
    },
    {
        "id": "gemm_8192_bf16",
        "op": "gemm",
        "m": 8192,
        "n": 8192,
        "k": 8192,
        "dtype": "bf16"
    },
    {
        "id": "gemm_4096_fp8",
        "op": "gemm",
        "m": 4096,
        "n": 4096,
        "k": 4096,
        "dtype": "fp8"
    },
    {
        "id": "attn_decode_b1_kv80k",
        "op": "attention",
        "batch": 1,
        "q_len": 1,
        "kv_len": 80000,
        "n_q_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128
    },
    {
        "id": "attn_prefill_b1_q4096",
        "op": "attention",
        "batch": 1,
        "q_len": 4096,
        "kv_len": 4096,
        "n_q_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128
    },
    {
        "id": "rmsnorm_64mb_bf16",
        "op": "elementwise",
        "bytes_read": 33554432,
        "bytes_write": 33554432,
        "is_reduction": true
    },
    {
        "id": "hbm_stream_512mb",
        "op": "elementwise",
        "bytes_read": 268435456,
        "bytes_write": 268435456,
        "is_reduction": false
    },
    {
        "id": "e2e_llama_block_fused",
        "op": "transformer_block",
        "fused_norm": true,
        "batch": 4,
        "seq": 512,
        "hidden": 4096,
        "inter": 14336,
        "n_q_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "dtype": "bf16"
    },
    {
        "id": "e2e_llama_block_unfused",
        "op": "transformer_block",
        "fused_norm": false,
        "batch": 4,
        "seq": 512,
        "hidden": 4096,
        "inter": 14336,
        "n_q_heads": 32,
        "n_kv_heads": 8,
        "head_dim": 128,
        "dtype": "bf16"
    }
]""")
    results = []
    has_fp8_tc = (props.major > 8) or (props.major == 8 and props.minor >= 9)
    for item in suite:
        op = item["op"]
        try:
            if op == "gemm":
                m, n, k = item["m"], item["n"], item["k"]
                dt_str = item["dtype"]
                if dt_str == "fp8":
                    if not has_fp8_tc or not hasattr(torch, "_scaled_mm"):
                        print(f"[gpudyno-verify] {item['id']:25s}  SKIP (FP8 Tensor Cores require sm_89+, got {cc})")
                        continue
                    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn)
                    b = torch.randn((n, k), dtype=torch.bfloat16, device="cuda").to(torch.float8_e4m3fn).t()
                    sa = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    sb = torch.tensor(1.0, device="cuda", dtype=torch.float32)
                    res = bench_graph(lambda: torch._scaled_mm(a, b, scale_a=sa, scale_b=sb, out_dtype=torch.bfloat16), flush_buf, sampler, repeats=args.repeats)
                else:
                    a = torch.randn((m, k), dtype=torch.bfloat16, device="cuda")
                    b = torch.randn((k, n), dtype=torch.bfloat16, device="cuda")
                    res = bench_graph(lambda: torch.matmul(a, b), flush_buf, sampler, repeats=args.repeats)
                del a, b
            elif op == "attention":
                b_sz, ql, kvl = item["batch"], item["q_len"], item["kv_len"]
                qh, kvh, hd = item["n_q_heads"], item["n_kv_heads"], item["head_dim"]
                q = torch.randn((b_sz, qh, ql, hd), dtype=torch.bfloat16, device="cuda")
                k_t = torch.randn((b_sz, kvh, kvl, hd), dtype=torch.bfloat16, device="cuda")
                v_t = torch.randn((b_sz, kvh, kvl, hd), dtype=torch.bfloat16, device="cuda")
                is_causal = ql > 16 and ql == kvl
                res = bench_graph(
                    lambda: _sdpa_gqa(q, k_t, v_t, is_causal=is_causal),
                    flush_buf, sampler, repeats=args.repeats,
                )
                del q, k_t, v_t
            elif op == "elementwise":
                n_el = item["bytes_read"] // 2
                x = torch.randn(n_el, dtype=torch.bfloat16, device="cuda")
                if item.get("is_reduction"):
                    x2 = x.view(-1, 4096)
                    w = torch.ones(4096, dtype=torch.bfloat16, device="cuda")
                    if hasattr(F, "rms_norm"):
                        res = bench_graph(lambda: F.rms_norm(x2, (4096,), w, 1e-6), flush_buf, sampler, repeats=args.repeats)
                    else:
                        res = bench_graph(lambda: x2 * torch.rsqrt(x2.float().pow(2).mean(-1, keepdim=True) + 1e-6).to(torch.bfloat16), flush_buf, sampler, repeats=args.repeats)
                    del w
                else:
                    y = torch.empty_like(x)
                    res = bench_graph(lambda: torch.add(x, 1.0, out=y), flush_buf, sampler, repeats=args.repeats)
                    del y
                del x
            elif op == "transformer_block":
                with torch.no_grad():
                    blk = BenchLlamaBlock(
                        hidden=item["hidden"], inter=item["inter"],
                        n_q_heads=item["n_q_heads"], n_kv_heads=item["n_kv_heads"],
                        head_dim=item["head_dim"], fused_norm=item.get("fused_norm", True),
                    ).to(device="cuda", dtype=torch.bfloat16).eval()
                    x = torch.randn((item["batch"], item["seq"], item["hidden"]), dtype=torch.bfloat16, device="cuda")
                    res = bench_graph(lambda: blk(x), flush_buf, sampler, repeats=args.repeats)
                    del blk, x
            else:
                continue
            results.append({**item, **res})
            tel = res.get("telemetry") or {}
            clk_s = f" clk={tel['sm_clk_med_mhz']:.0f}MHz" if tel.get("sm_clk_med_mhz") else ""
            print(f"[gpudyno-verify] {item['id']:25s}  median={res['median_us']:8.2f} us  (p10={res['p10_us']:.2f}, p90={res['p90_us']:.2f}){clk_s}")
        except Exception as exc:
            print(f"[gpudyno-verify] {item['id']:25s}  SKIP ({exc})")

    thresh = SKU_THRESHOLDS.get(gpu_key)
    droop_limit = thresh["droop_fail"] if thresh else 15.0
    soak = run_thermal_soak(args.soak, sampler, droop_fail_pct=droop_limit, vram_gb=vram_gb) if args.soak > 0 else None
    io_checks = None if args.no_io_check else run_host_io_checks(io_dir=args.io_dir, net_url=args.net_url)

    sampler.stop()
    gpu_state = sampler.summary()
    ecc = sampler.ecc_summary()

    hbm_peak_meas = max(
        probe.get("hbm_512mb", {}).get("achieved_tb_s", 0.0),
        probe.get("hbm_1gb", {}).get("achieved_tb_s", 0.0),
        probe.get("hbm_2gb", {}).get("achieved_tb_s", 0.0),
    )
    plim_med = (gpu_state.get("power_limit_w") or {}).get("median")
    sm_max = (gpu_state.get("sm_clock_mhz") or {}).get("max")
    active_th = gpu_state.get("active_throttles") or []
    severe_th = [t for t in active_th if "THERMAL" in t or "POWER_BRAKE" in t or "HW_SLOWDOWN" in t]
    soak_cliff = bool(soak and soak.get("thermal_cliff_detected"))
    ecc_dbe = bool(ecc.get("available") and (ecc.get("dbe_delta", 0) > 0 or ecc.get("dbe_after", 0) > 0))
    sku_bad = False
    if thresh:
        if hbm_peak_meas > 0 and hbm_peak_meas < thresh["hbm_fail"]:
            sku_bad = True
        if plim_med is not None and plim_med < thresh["plim_fail"]:
            sku_bad = True
        if sm_max is not None and sm_max < thresh["sm_fail"]:
            sku_bad = True
    node_class = "slow" if (sku_bad or severe_th or soak_cliff or ecc_dbe) else "normal"

    receipt = {
        "schema_version": "gpudyno-certifier-v3.1",
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "gpu_key": gpu_key,
        "machine": machine,
        "gpu_state": gpu_state,
        "node_class": node_class,
        "probe": probe,
        "soak": soak,
        "ecc": ecc,
        "io": io_checks,
        "benchmarks": results,
    }
    receipt["integrity"] = {
        "algorithm": "sha256-canonical-json",
        "sha256": compute_canonical_sha256(receipt),
    }
    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(receipt, f, indent=2)
    print(f"\nWrote certified receipt for {props.name} ({gpu_key}, {cc}) -> {args.out} (node_class={node_class}, peak_bw={hbm_peak_meas:.3f} TB/s, sha256={receipt['integrity']['sha256'][:12]}...)")


if __name__ == "__main__":
    main()
