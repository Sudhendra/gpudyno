# Cloud GPU Hardware Certifier

Cloud GPU instances (RunPod, XGPU, Modal, Lambda, Vast, bare-metal) regularly pass `nvidia-smi` while quietly losing 10% to 70% of real throughput due to:

- **Degraded HBM3e bandwidth** or power caps below 700W
- **First-minute thermal throttling cliffs** (chips hold 1,900+ MHz for 10 seconds, then collapse once rack cooling saturates)
- **Clustering HBM3e ECC errors** (volatile single-bit error spikes or uncorrectable double-bit errors that silently corrupt training with `NaN`s)
- **Slow PCIe Gen3/Gen4 fallback or starved local NVMe storage** that stalls checkpointing and data loaders

`gpudyno` provides a two-step **Cloud Pre-Flight Certifier**:

1. Run standalone `scripts/verify_h200.py` on the rented H200 node.
2. Verify and grade the tamper-evident JSON receipt with `gpudyno certify` and `gpudyno compare`.

---

## Step 1: Generate and Run the Probe on a Rented H200

Generate the self-contained verification script (requires only PyTorch and `pynvml` or `nvidia-smi` on the remote GPU node):

```bash
gpudyno verify-script --out scripts/verify_h200.py
```

Run a quick 15-second pre-flight check:

```bash
python3 scripts/verify_h200.py --out h200_receipt.json
```

Run a full **60-second thermal soak certification** (recommended before multi-hour training or serving reservations):

```bash
python3 scripts/verify_h200.py --soak 60 --out h200_certified_receipt.json
```

Optional flags on `verify_h200.py`:
- `--soak SECONDS`: Sustained 8192x8192 BF16 GEMM thermal ramp (default `0`, recommended `60`)
- `--repeats INT`: Repeats per benchmark shape (default `30`)
- `--io-dir PATH`: Directory for the 128 MiB NVMe sequential read/write probe (temp file auto-deleted)
- `--net-url URL`: Optional URL for outbound network throughput check (skipped by default so airgapped nodes never hang)
- `--no-io-check`: Skip PCIe and NVMe host I/O checks

---

## Step 2: Issue a Tamper-Evident Node Certificate

```bash
gpudyno certify h200_certified_receipt.json --fail-on-lemon
```

`gpudyno certify` recomputes the canonical SHA-256 digest of the receipt (detecting post-capture tampering) and evaluates every hardware SLA check:

| Check | PASS | WARN (`DEGRADED`) | FAIL (`LEMON`) |
| :--- | :--- | :--- | :--- |
| **Receipt Integrity** | Embedded SHA-256 matches canonical JSON | Legacy receipt without embedded digest | SHA-256 mismatch (tampered) |
| **HBM3e Bandwidth** | >= 4.20 TB/s (`512 MiB` / `2 GiB` pure SM stream) | 4.00 .. 4.19 TB/s | < 4.00 TB/s |
| **Power Limit** | >= 650 W enforced limit | - | < 650 W |
| **SM Boost Clock** | >= 1800 MHz max observed | - | < 1800 MHz |
| **Hardware Throttles** | No thermal, power-brake, or HW-slowdown flags | - | Active severe throttle flags |
| **Thermal Soak (`--soak`)** | Clock droop <= 6%, temp < 82C | Droop 6% .. 12% or temp >= 82C | Droop > 12%, temp >= 87C, or thermal cliff |
| **ECC Memory Delta** | `DBE == 0` and `SBE delta < 10` | `SBE delta >= 10` | `DBE > 0` or `DBE delta > 0` |
| **PCIe H2D / D2H** | >= 20 GB/s pinned transfer | 10 .. 19.9 GB/s | < 10 GB/s |
| **Local NVMe Disk** | Read >= 500 MB/s | Read 150 .. 499 MB/s | Read < 150 MB/s |

When a node grades `LEMON`, `certify` prints a concise `refund_summary` containing the GPU UUID, hostname, exact breached thresholds, and receipt SHA-256 that you can attach directly to a cloud support ticket.

---

## Step 3: Score Simulator Accuracy Against Your Node

```bash
gpudyno compare h200_certified_receipt.json
```

`gpudyno compare` evaluates all 13 benchmark shapes (including the 2 held-out Llama-3 8B Transformer blocks) against the simulator's blind predictions and reports MAPE, median APE, Kendall tau, and 95% confidence-interval coverage.
