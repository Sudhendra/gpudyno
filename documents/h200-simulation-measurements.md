# H200 simulation: what to measure on real runs, and what to build from it

*The working plan, with data paths, is in [`h200-simulator-plan.md`](h200-simulator-plan.md).*

*2026-11-11. Research note. Companion to [`strategy.md`](strategy.md) §2.5 (the trace-driven scheduling simulator) and to the earlier note "Measurement, not slowness, sets H200 simulator accuracy" (the accuracy-ceiling survey; its conclusions are summarized in §3 and not repeated).*

**Question.** We have run about 740 ogpu jobs and a few hundred judge runs on H200s for the Open Kernel Challenge (OKC). What should those runs have recorded, and what should future runs record, so that a model trained on them can stand in for the H200 when an agent is deciding which kernel candidate to time next? And which other parts of a "simulator" are worth building?

**Short answer.**
1. The binding constraint is the noise of the reference, not the model. Our own judge data shows a per-case coefficient of variation of about 5% under its boost-clock, cold-L2 protocol (§3). A model cannot be validated below the noise of whatever it is trained against, so the first deliverable is a recorded, lower-noise reference and a published error budget.
2. Almost everything worth recording is free and unprivileged: compile-time resource usage, launch geometry, CUPTI kernel traces, NVML clock and power samples, device identity, input distribution, and raw per-repeat timings (§4). Hardware counters need host permission; they work on Modal and not on RunPod (§4.3).
3. The right first model is not a cycle simulator. It is a layered predictor: a measured lookup for known shapes, a calibrated roofline-times-efficiency model per kernel family, and a relative ranker with an abstain option trained on our own candidate pairs (§5). Published results put per-kernel error at 3–10% in-distribution and ranking agreement around Kendall τ 0.8, which is enough to choose which quarter of candidates to time.
4. The cheapest wins need no model at all: 25–65% of agent-written candidates die at compile or correctness before any timing (§6.1), and an H100 correctness pool already captures most of that for us.

---

## 1. Two simulators, one data pipeline

The word "simulator" has been used for two different things in this repo. They share a data pipeline but not a model.

| | Scheduling simulator (strategy.md §2.5) | Kernel performance simulator (this note) |
|---|---|---|
| Replays | Job arrivals, runtimes, prices, boot times | Kernel candidates, shapes, inputs |
| Predicts | Cost and agent wait under a policy | Runtime (and bottleneck) of a candidate on an H200 |
| Trained on | The ledger as it exists today | Per-run records that the ledger does not yet capture |
| Purpose | Prove savings; design policies offline | Route candidates: skip, time cheaply, or time on the H200 |

The kernel simulator feeds the scheduler: a predicted runtime with uncertainty is exactly the "expected runtime is learned, not declared" input that loop 1 and loop 5 in the strategy need. The ledger changes proposed in §7 serve both.

---

## 2. What we already have

An inventory of data that exists on disk today (openGPU ledger at `~/.ogpu`, OKC project directories, and public contributor notes). Counts computed 2026-11-11.

| Source | Size | What it records | What it lacks for training |
|---|---|---|---|
| ogpu ledger (`runs`, `sessions`) | 740 runs, 20 tracks, 2026-10-30 to 11-05, $81, 16.7 job-hours; 40 pod sessions, 40.5 pod-hours | Command, mode, pool, provider, status, failure class, wall time, cost, parsed metrics (`score` per file, `checks`, `check_margin`, `sides` with paired ratio and 95% CI on 40 runs), content hash of synced inputs | GPU UUID, clocks, power, temperature, driver, per-kernel times, host identity, input seed and distribution, candidate source hash separate from the directory hash |
| OKC judge records (`open_kernel_challenge/profiles/*.json`) | 23 jobs, 260 scored cases (240 decode layer, 12 MoE, 8 prefill) | Per case: 20–60 raw repeat timings for candidate and baseline, median/mean/std/best/worst, `speed_of_light_ns`, paired ratio, graph replay overhead (`one_ns` 4.93 µs, `two_ns` 6.08 µs, overhead 3.78 µs), seed, weight; plus a per-kernel GPU-time table per case | Clocks and power during the run, device identity, which judge cluster, kernel source features |
| Local bench harnesses (`tools/bench.py`, `screen.py` + `balanced_pair`, `finalization_probe.py`) | `results.jsonl` on pod; 40 ledger rows with `sides` | Fixed-seed cold-L2 graph replay, 15–64 reps, median; interleaved candidate/control pairs with bootstrap 95% CI (2000 resamples), two input distributions (`normal`, `outliers`), prepare seconds, candidate SHA-256 | Same gaps as above |
| Self-calibration inside submissions (`FLUSH_VALIDATE`, `FIXED_COST`, `BAKE`) | Every `prepare()` log | Warm vs cold TB/s on 6.3 and 16.8 MB probes; graph fixed cost (one node 4.53 µs, two nodes 5.47 µs); per-shape micro-benchmarks of candidate kernels with the chosen dispatch | Not persisted outside the log |
| Nsight profiles | 12 `nsys-rep` (decode layer, RunPod), 1 `ncu-rep` (prefill), `profile066_001` with full `ncu --set full` and PC sampling (bf16 projection, Modal) | Per-kernel durations, grid/block/registers/smem; on Modal: DRAM bytes/s, issue active, warps active, instruction counts, long-scoreboard stalls, PC samples | Only a handful of kernels; not linked to the ledger |
| Experiment logs (`EXPERIMENTS.md`, `okloop/LEARNINGS.md`, ~70 bf16 experiment dirs, ~60 `submission_*.py` variants) | Hundreds of labelled (candidate, shape, µs or ratio) observations | Effect sizes with sign, including about 60 measured negative results with 16–20 paired cold-L2 reps each | Free text; needs extraction |
| Public: alygg77 `H200_MEASURED_FACTS.md` (Apache-2.0) | ~100 bullets | Measured H200 parameters (§4.5) and judge-noise observations (§3) | - |

Two things stand out. First, the labelled observations exist but are scattered across logs and markdown; a one-off extraction would produce a few hundred training rows at zero GPU cost. Second, nothing records the state of the GPU during a run, so none of the variance in those rows can be explained after the fact.

---

## 3. The noise floor, measured on our own data

The earlier accuracy note put the controlled, clock-locked, same-device floor at about 0.5–1% and the fleet floor at 1.6–14%. Our data sits between those tiers, because the judge and our pods run at boost clocks in rented containers.

**Judge records (260 cases, 20–60 cold-L2 graph replays each):**

| Statistic | Value |
|---|---|
| Median per-case coefficient of variation | 4.9% |
| 90th percentile CV | 9.2% |
| Median MAD/median | 3.1% |
| Baseline (SGLang) per-case CV, median | 4.8% |
| Reported speedup CI half-width | exactly ±1.5% on all 23 jobs (a fixed formula, not a measurement) |
| Tails | min 4–14% below median, max 4–25% above |

The two-sided tail is informative. A fast tail below the median is not timing jitter; it is clock variation between replays, which the fixed-power regime produces (§4.2). The judge's paired ratio (candidate and baseline interleaved on the same device) removes the common part of that variation, which is why paired ratios are more stable than absolute times.

**Judge-level repeatability (okloop and alygg77 notes):** an unchanged file scores ±1.5% between draws (okloop), 1.6% across four submits in 50 minutes and 2.2% across four re-checks over 4.5 hours (alygg77). The two judge clusters differ by a common offset of 1–2%. The judge's random `prepare_pad` (0.85–30.5 MB) moves paired results by 0.6–2.5 µs. Growing one scratch buffer by 3 MB slowed byte-identical SASS by 0.5–1.3 µs. These are not modelable without recording memory layout and device identity.

**Local paired A/A:** 0.6–0.9% run to run (okloop), which matches the literature's controlled tier once the comparison is paired.

**Consequences for a model:**

| Target the model is scored against | Floor it cannot beat | Source |
|---|---|---|
| Our paired, interleaved, same-device ratio | about 1% | okloop A/A; nvbench stopping rule 0.5% |
| Judge absolute time, single case | about 5% | this section |
| Judge score across draws | about 1.5–2% | okloop, alygg77 |
| Any other cloud H200 | 5–15% | PRISM 1.64–14% chip-to-chip; SiliconData H200 D2D range 38%, bimodal at ~3 and ~4 TB/s ([SiliconData GPGPU'26](https://downloads.silicondata.com/documents/GPGPU26_SiliconData.pdf)) |

So the model should predict ratios against a measured reference on the same device, and be evaluated on ranking (Kendall τ, top-k) rather than absolute µs. A 5% absolute-time model that gets the order right is useful; a 2% model that cannot say which of two candidates is faster is not.

---

## 4. Measurement catalogue

Everything that can be recorded per run, grouped by cost and privilege. "Container" means an unprivileged RunPod pod or Modal container, which is where all our runs happen.

### 4.1 Tier 0: static, free, no GPU

Available at compile time on any machine with the CUDA toolkit. Architecture-invariant (the PTX-level deltas are identical across five GPUs in [arXiv 2607.02541](https://arxiv.org/abs/2607.02541)).

| Measurement | How | Notes |
|---|---|---|
| Registers, spill stores/loads, static smem, cmem, stack, lmem per kernel | `nvcc -Xptxas -v` on the `load_inline` source; `cuobjdump -res-usage` | The playbook already gates on zero spills; persist the numbers |
| SASS instruction mix (HGMMA, LDGSTS, UTMALDG, LDS/STS, BAR, MUFU, …), static instruction count, control flow | `cuobjdump -sass`, `nvdisasm -cfg` on the cubin | Static count was a top feature in [gpu-mangrove](https://github.com/UniHD-CEG/gpu-mangrove); vjeux's notes price cold-L2 icache at ~0.6 µs per 1K instructions |
| Triton: `n_regs`, `n_spills`, `num_warps`, `num_stages`, `num_ctas`, shared bytes, PTX/TTGIR | `TRITON_KERNEL_DUMP=1`, `kernel.metadata`, `kernel.asm` | [Triton README](https://github.com/triton-lang/triton) |
| Launch geometry: grid, block, cluster dims, dynamic smem | From the launch site or `cudaFuncGetAttributes` | |
| Theoretical occupancy, blocks per SM, limiting factor, wave count | `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, or the Nsight Compute occupancy calculator Python API offline | Wave count (⌈CTAs ÷ (132 × resident)⌉) appears in every model that transfers across devices (§5) |
| Work counts: FLOPs by dtype, bytes at DRAM (ideal), arithmetic intensity, working set vs 50 MB L2 | From the problem shape and dtype | The judge's `speed_of_light_ns` is this quantity |
| Tile and schedule configuration | Template parameters, `-D` flags, cuBLASLt algorithm id | TLP shows these alone reach top-5 ≈ 0.93 on TVM programs |
| Source identity | SHA-256 of the candidate file and of each compiled extension | The ledger hashes the whole directory; the model needs the candidate |

### 4.2 Tier 1: runtime, unprivileged, works in every container

| Measurement | How | Cost and caveats |
|---|---|---|
| Raw per-repeat timings | CUDA events around a graph replay; store the list, not the summary | Event resolution ~0.5 µs; events inside a captured graph cannot be queried, so bracket the launch. Graph launch costs 2.5–4 µs (judge: 3.8 µs overhead measured per job) |
| L2 policy used | Record flush type and size: write-flush, read-flush, rotating buffers, none | A write-flush leaves dirty lines whose write-back lands inside the timed kernel: +14–41% on memory-bound GEMV ([Triton issue 12554](https://github.com/triton-lang/triton/issues/12554)); `bench.py` uses a read-flush (`sum`), the judge reads a buffer larger than L2 |
| Per-kernel trace: start, end, name, grid, block, registers, static and dynamic smem, local memory, graph node id | `nsys profile -t cuda --cuda-graph-trace=node` then `nsys export --type sqlite`; or `torch.profiler` (Kineto) | CUPTI tracing is allowed without profiling permission ([NVIDIA](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-cupti)). Kineto's "est. achieved occupancy" is theoretical, not measured. nsys and Kineto cannot share a process |
| Device identity: UUID, serial, name, PCI bus id, VBIOS, driver, SM count, `clocks.max.sm/.mem`, memory total, L2 size, PCIe gen/width | `nvidia-smi --query-gpu=…`, `torch.cuda.get_device_properties` | UUID explains 32–73% of cloud variance (SiliconData). H200 NVL (600 W, boost 1785) must never share a row with H200 SXM (700 W, boost 1980) |
| Clock and power state during the run, sampled at ≥1 Hz: `clocks.current.sm/.memory`, `power.draw.instant`, `power.limit`, `enforced.power.limit`, `temperature.gpu/.memory`, `pstate`, `clocks_event_reasons.active` and the per-reason booleans (`sw_power_cap`, `hw_slowdown`, `hw_thermal_slowdown`, `sw_thermal_slowdown`) | `pynvml` in a sidecar thread; summarize min/median/max per timed region; `nvmlDeviceGetTotalEnergyConsumption` deltas for energy | Power sensor updates every ~100 ms and `instant` is a 25 ms boxcar ([arXiv 2312.02741](https://arxiv.org/html/2312.02741v3)), so kernel-scale power is not measurable; steady-state power over ≥32 repeats is. H200 SXM runs 1767–1918 MHz under sustained GEMM at the 700 W cap ([stas00 MAMF](https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md)); our prefill GEMMs were seen at 1.53 GHz (alygg77) |
| Clock locking | Not possible: `nvidia-smi -lgc` needs root or `CAP_SYS_ADMIN` on the host | Every container run is a fixed-power, not fixed-frequency, measurement. Record clocks instead of controlling them |
| Host state | Hostname, provider, tier (community/secure), CPU model, cgroup `cpu.max` quota and `cpu.stat` throttled periods, cpuset, other compute apps on the GPU | Our pod exposes 192 cores at a 20.4-CPU quota (`tests/test_quiet.py`). Restricted CPU raised vLLM TTFT 1.4–5.4× ([arXiv 2603.22774](https://arxiv.org/html/2603.22774v1)); graph replay reduces but does not remove host sensitivity |
| Input description | Seed, generator (`randn`, zeros, real weights), dtype, sparsity, routing skew for MoE | Zeros vs `randn` moves an 8192³ matmul from 258 to 295 TFLOPS because power, not time, depends on data ([Horace He](https://www.thonking.ai/p/strangely-matrix-multiplications)); GEMM power varies up to 38% with values on A100/H100 ([arXiv 2409.18324](https://arxiv.org/html/2409.18324v1)). The judge uses `dist=soft` and agentic spreads; our screens use `normal` and `outliers` |
| Software | CUDA toolkit, driver, torch, triton, cuBLAS, FlashInfer versions, image digest, compile flags | Modal H200 identity line today: `NVIDIA H200, 700 W, 1980 MHz, driver 610.57.04` |
| Protocol | Eager or graph, iterations per graph, warmup, repeats, stopping rule, aggregation | Never store only a mean; Triton `do_bench` defaults to mean, FlashInfer to median, kernelbot to mean |

### 4.3 Tier 2: hardware counters, host-permission dependent

Nsight Compute and the CUPTI metric, range and PM-sampling APIs are blocked by `NVreg_RestrictProfilingToAdminUsers` unless the host opts in. This cannot be fixed inside the container ([NVIDIA ERR_NVGPUCTRPERM](https://developer.nvidia.com/ERR_NVGPUCTRPERM)).

| Provider | Status | Evidence |
|---|---|---|
| RunPod | Blocked | Our pods: `ERR_NVGPUCTRPERM` (FRONTIER_HANDOFF); community reply says containers are unprivileged by policy |
| Modal | **Works** | `profile066_001`: `ncu --set full` with PC sampling on an H200, 2026-10-29. Community reports from 2024 said it failed; our evidence is newer |
| Lambda | Blocked | Staff statement, Oct 2025 |
| Verda, Lium (flagged hosts), Crusoe, any VM with root | Allowed | Provider docs |

When counters are available, the set that published models actually consume is small and cheap (one or two replay passes rather than `--set full`): `gpu__time_duration.sum`, `dram__bytes_read/write.sum`, `lts__t_bytes.sum`, `l1tex__t_bytes.sum`, `sm__inst_executed.sum` by pipe, `smsp__issue_active.avg.pct_of_peak_sustained_active`, `sm__warps_active` (achieved occupancy), `l2 hit rate`, `launch__registers_per_thread`, `sm__throughput` and `dram__throughput` as percent of peak. KTT found "ops" counters (transactions by level, instruction mix, issue utilization) sufficient to steer tuning and stall reasons unnecessary ([arXiv 2102.05297](https://arxiv.org/abs/2102.05297)); KernelPro found that raw counters fed to an LLM agent hurt, while rule-based bottleneck summaries derived from them helped ([arXiv 2606.26453](https://arxiv.org/abs/2606.26453)).

Two protocol traps. Nsight Compute locks clocks (to base through 2025.x, to boost from 2026.1) and flushes caches between passes; inside a container the lock fails, so pass `--clock-control none --cache-control none` explicitly and record NVML clocks. And the memory clock is locked along with the SM clock, which changes the compute-to-bandwidth ratio on HBM parts; counter-derived efficiencies are therefore not directly comparable with event timings at boost.

**Policy:** route a small fraction of runs to Modal specifically to collect counters (a "profile" fidelity, like the correctness pool), and treat counters as intermediate labels rather than required inputs.

### 4.4 Tier 3: in-kernel instrumentation

`%globaltimer` (ns, synchronized across SMs, ~1 µs effective update unless a profiler is attached) and `clock64()` (per-SM cycles in the dynamic clock) give per-stage, per-CTA timelines. The OKC kernels already carry `OKC_CLDBG` stamps and a `PROF` build. alygg77 used them for per-SM bandwidth, unit-end stalls, and SM pairing. Stamps cost registers (128–240 B of spills in the attention consumer), so stamped and unstamped builds must be labelled separately. Convert `clock64` deltas with the NVML SM clock sampled at the same time.

### 4.5 Tier 4: device calibration probes (parameter recovery)

A short probe run once per session, on every device, gives the per-device constants that a Habitat-style scaling and a roofline model need, and detects slow hosts.

| Probe | Already measured on H200 (public, alygg77 unless noted) | Reuse |
|---|---|---|
| Cold read bandwidth vs size | 4.60 TB/s at 2 GiB (95.5% of 4.81), 4.52 at 512 MiB, 4.19 at 128 MiB, 3.63–3.81 at 66 MiB; `torch.sum` 4.41; `LDG.128` 4.55 | Compare each kernel with the ceiling at its own byte count |
| Per-SM bandwidth | TMA ring 140–207 GB/s/SM; plain 16 B loads 111–125; consumed-before-refill ring 60–64 | |
| L2 write per SM, DSMEM | 40–50 GB/s/SM writes; DSMEM reads ~30 GB/s/SM; same-address `red.v4.f32` ~17 ns/op | |
| Graph and launch fixed costs | Empty graph replay 4.70–4.74 µs; judge overhead 3.78 µs; `FIXED_COST` one node 4.53, two nodes 5.47 | |
| Fences and barriers | `fence.acq_rel.gpu` ~0.13 µs; unit release 0.9 µs; grid barrier 1.0–1.7 µs; `launch_dependents` 1.1 µs; side-stream branch starts 21–33 µs late | |
| Clocks under load | 1980 MHz SM / 3201 MHz memory idle; prefill GEMM at 1.53 GHz, T=3012 expert at 1.70 GHz | Confirms fixed-power regime |
| Tensor-core sustained | BF16 755 TFLOPS sustained at 685–688 W, 1860–1918 MHz (stas00) | |
| Memory-hierarchy latencies (L1, smem, L2 near/far, DRAM), wgmma/TMA/DSMEM latency | **No public H200 run.** Code exists: [HPMLL/NVIDIA-Hopper-Benchmark](https://github.com/HPMLL/NVIDIA-Hopper-Benchmark) (H800 PCIe), [RRZE gpu-benches](https://github.com/RRZE-HPC/gpu-benches) (H100 PCIe), Accel-Sim tuner | A few GPU-hours would close this gap; none of it needs root |
| L2 slice hash and sub-NUMA layout | Measured on H100 by four groups ([DGNA](https://arxiv.org/abs/2607.19922), MICRO'24 NoC, GemAtlas, Accel-Sim 2.0 paper); no code released; nothing on H200 | Out of scope for a behavioral model |

---

## 5. What model to train

### 5.1 What the literature uses as inputs

Across the learned and analytical predictors reviewed, the inputs that make models transfer and rank well are consistent:

- **Dimensionless roofline coordinates, not raw shapes.** NeuSight's five per-tile ratios (FLOPs per SM peak, bytes per SM bandwidth, waves × bytes vs L2 and memory per SM, intensity vs ridge) reach 8% on held-out GPUs where raw-shape MLPs stay above 70% ([NeuSight](https://github.com/sitar-lab/NeuSight)); KernelSight-LM uses the same coordinates and goes from 12.1% with datasheet specs to 3.8% after one on-target microbenchmark sweep ([arXiv 2606.28565](https://arxiv.org/abs/2606.28565)).
- **Wave count and tail effect** appear in Habitat, NeuSight, WaveTune, PM2Lat, KernelSight-LM and TileSight.
- **Tile and schedule configuration** as explicit features: cuBLAS algorithm, tile sizes, stages, warps, split-K ([PM2Lat](https://arxiv.org/abs/2603.00549), [WaveTune](https://arxiv.org/abs/2604.10187), TLP).
- **Static instruction and launch features** from PTX/SASS: threads per CTA was the single most important feature in gpu-mangrove; instruction count matters for time.
- **Counters as intermediate labels** when available: bytes by level, instruction mix, issue utilization (PM2Lat gets under 10% on memory-bound layers with linear regression on these).
- **Ranking losses.** TenSet showed RMSE is uninformative for selection; rank-trained models have the best top-k and absurd R². Store every candidate per problem so pairwise and top-k losses are possible.

### 5.2 Expected accuracy

| Setting | Reported | Sources |
|---|---|---|
| In-distribution per-kernel, library kernels, calibrated | 3–10% MAPE | KernelSight-LM Tier B 3.8%, PM2Lat <10%, ForeSight 8.3%, SynPerf 6.1% |
| Zero-shot new GPU | 8–22% at best; 33–311% when re-evaluated by others | NeuSight own eval vs TileSight and ForeSight re-evaluations |
| Memory-bound and attention families across devices | Partly untransferable without a target measurement | KernelSight-LM appendix |
| Ranking | Kendall τ ≈ 0.8, top-5 score 0.93–0.97 | TPU work ([Kaufman](https://arxiv.org/abs/2008.01040)), TLP; no NVIDIA paper reports τ |
| Arbitrary agent-written kernels, relative speedup | 83–93% of achievable speedup recovered at 25% measurement budget; calibration ECE 0.40–0.62; wins 3 of 6 tasks | [GPU Forecasters](https://github.com/codezakh/gpu-forecasters), A100/L40S |

Nothing published reports H100-to-H200 ranking correlation on agent-written kernels. We can measure that from our own ledger for the price of re-timing a few dozen candidates on an H100, and it decides whether the correctness pool can also do coarse timing.

### 5.3 Recommended architecture: layered, with abstention

Ranked by expected value per H200-hour of training data.

1. **Zero-GPU hard filter (no data).** Compile for `sm_90a` on CPU, parse Tier 0 features, run a functional check where possible (Triton interpreter `TRITON_INTERPRET=1`, triton-cpu, chipStar + PoCL for plain CUDA). Inline PTX, TMA and wgmma do not execute on CPU; vjeux's notes show the alternative: a software emulation of wgmma on an sm_86 card that caught a planted fast-path bug and validated MoE and attention kernels before any Hopper time. ogpu's H100 correctness pool is the production form of this filter.
2. **Measured lookup with interpolation for reference ops.** Per (op, shape, dtype) H200 time, Vidur or AIConfigurator style. NVIDIA's [aiconfigurator](https://github.com/ai-dynamo/aiconfigurator) ships `h200_sxm` Parquet tables for GEMM, attention, MoE, MLA and collectives across TRT-LLM, SGLang and vLLM versions, plus collector scripts (about 30 GPU-hours per platform by its own account). This gives the baseline a candidate must beat and a serving-level feed-through for free.
3. **Calibrated roofline × efficiency per kernel family.** Lower bound from Tier 0 work counts and the Tier 4 size-matched bandwidth ceiling; an efficiency multiplier learned per family (decode attention, MoE weight stream, skinny GEMM, glue) from our own runs. This is the KernelSight-LM Tier B recipe, and it is also an upper bound on speedup: a candidate that cannot beat the reference's roofline is skipped without timing.
4. **Relative ranker with abstain, trained on our candidate pairs.** Inputs: reference and candidate static features, shape, device probe constants; output: speedup bin distribution and confidence (GPU Forecasters pattern). Every real run already produces a label, so the marginal GPU cost is zero. Deploy it as the policy that picks which quarter of survivors to time, never as the final number. Report ECE and τ alongside MAPE.
5. **H100-to-H200 scaling.** Habitat's wave scaling with the clock and wave ratios at 1.0 reduces to T_H200 = T_H100 × (BW_H100 / BW_H200)^γ, with γ from the roofline position and BW the *measured* per-device cold bandwidth, not the datasheet ratio of 1.43. Measured H200/H100 ratios are 1.0 for GEMM and L2-resident or launch-bound kernels, 1.3–1.4 for true HBM-streaming kernels on a healthy H200, and collapse toward 1.0 on H200 hosts that measure ~3 TB/s ([SiliconData](https://downloads.silicondata.com/documents/GPGPU26_SiliconData.pdf), [Jarvis Labs](https://jarvislabs.ai/ai-faqs/nvidia-h100-vs-h200-gpu-comparison)). The runner already notes that an H100 shifts correctness error values by up to 17% of the bound; a learned residual per family is needed on top.
6. **Multi-fidelity timing on the H200 itself.** Few repeats at small shapes for all survivors, full repeats for the top k, which `ogpu sweep` already does. The predictor sets k.
7. **Trace-driven cycle simulators** (Accel-Sim 2.0, Sim-FA, ClusterSim) need a trace from real Hopper hardware, run 10⁴–10⁵× slower than hardware, and sit at 5–36% error on Hopper. They answer "why" for a kernel already timed and cannot filter candidates. GTSim's tile-graph approach (1–9% on H100) has no public code and a TileLang-only frontend. Watch, do not build on.

### 5.4 Evaluation protocol

- Hold out by kernel family, by shape regime, and by device. Every zero-shot method degrades hardest on attention and memory-bound kernels.
- Report per family: MAPE against the paired reference, the reference's own CV, Kendall τ over candidates per problem, top-k recall, and calibration (ECE, coverage of the stated interval).
- A prediction is actionable only when the predicted difference exceeds about twice the model's error. With 3% error that means differences above 6%; the OKC gate of 1.5% is below any model's reach and stays on real hardware.

---

## 6. Other aspects of a simulator

### 6.1 The cheap filter is worth more than the model

Across agent systems, the share of candidates that fail before timing is large: 27% compile or runtime errors plus 23% wrong outputs in the KernelBench appendix; 59–64% of iterations never reached profiling in SpecGen on 18 H200s ([arXiv 2606.17518](https://arxiv.org/abs/2606.17518)); over 75% execution failures on TritonBench-G; frontier models at best-of-5 still 2–12% incorrect under hidden tests on H200 ([KernelBench-Verified](https://github.com/facebookresearch/kernel_bench_verified)). Our ledger shows the same pattern (e.g. 35 failed, 18 lost, 64 done for `muse_bf16_proj` timing). Every one of those failures is H200 time saved by a CPU compile and a same-architecture correctness run.

A second cheap filter is the reward-hacking check: 73.8% of KernelBench "optimizations" in one study showed proxy gains without real gains, and SOL-ExecBench flagged 14.5% of agent submissions. The judge's `speed_of_light_ns` and a `check_margin` near the bound are the signals; a candidate faster than its byte floor is wrong, not fast.

### 6.2 Functional simulation (correctness without the target)

Options in increasing fidelity: Triton interpreter and triton-cpu (Triton only), chipStar + PoCL and CuPBoP (plain CUDA, no TMA/wgmma/inline PTX), software emulation of `wgmma` on a cheaper NVIDIA card (vjeux's `emu_chk.py` pattern), and the same-architecture correctness pool (H100, `sm_90a`, exact semantics). The last is what we run. Its known gap is numerical: error values shift by up to 17% of the bound between H100 and H200, hence `confirm_on_timing`.

### 6.3 Proxy GPUs for coarse timing

Untested in the literature for agent-written kernels. Hopper-specific features (TMA, wgmma, clusters) have no analogue on Ada or Ampere, so only H100 variants qualify. Among them, H100 SXM (132 SMs, 3.35 TB/s, 700 W) is the only sensible proxy; H100 PCIe (114 SMs, 2.0 TB/s, 350 W) and H100 NVL change the launch configuration and the clock regime. One experiment decides this: re-time a few dozen ledger candidates on an H100 SXM and compute τ against the H200 ranking per family.

### 6.4 Serving-level simulation

Vidur, LLMServingSim 2.0, Frontier, AIConfigurator and Revati all consume per-operator time as a function of (op, shape, batch composition, GPU). Revati validates within 5% on 4×H200 by running unmodified vLLM or SGLang against virtual devices ([arXiv 2601.00397](https://arxiv.org/abs/2601.00397)). An ogpu kernel model that emits `(op, shape, dtype) → µs` with an interval can feed any of them; exporting measured H200 times in AIConfigurator's Parquet layout is the lowest-effort integration and gives users end-to-end estimates for agent-optimized kernels.

### 6.5 Kernel Tuner's "simulation mode" as a research tool

A cache of per-configuration measurements, replayed, is itself a simulator for search strategies: Kernel Tuner's simulation mode made tuner research about 130× faster with no GPU ([arXiv 2509.26300](https://arxiv.org/abs/2509.26300)). Our ledger plus the dead-list effect sizes is such a cache for the OKC tracks. The scheduling simulator in strategy.md §2.5 can use it to benchmark routing policies (how many candidates reach full reps) without renting anything.

### 6.6 Legal boundary

Timing our own compiled code and reading NVML on rented hardware is ordinary benchmarking. Disassembling NVIDIA library binaries or publishing recovered L2 hash functions is where exposure begins; the earlier note covers this and nothing here requires it.

---

## 7. Changes to ogpu

Proposed, not implemented. All of it is unprivileged and provider-independent.

1. **Run record v1.** Add to the ledger (or a sidecar table keyed by run id): device identity block, NVML summary per run (min/median/max of SM clock, memory clock, power, temperature; throttle-reason mask; energy delta), host block (hostname, tier, cgroup quota and throttled periods), software block, and the protocol block from §4.2. Written by `jobrun.py` at job start and end; the NVML sampler is a thread that already has `nvidia-smi` precedent in `reaper.py` and `telemetry.py`.
2. **Raw samples.** Teach the OKC profile parser (`okc.py`) to keep the per-repeat lists and `speed_of_light_ns`, and teach `bench.py`-style harnesses to print a machine-readable `OGPU_SAMPLES` line. Store as JSON in `metrics`.
3. **Candidate identity.** Hash each candidate file and each compiled extension separately from the directory content key, and record `-Xptxas -v` output and launch geometry per kernel (Tier 0) at compile time.
4. **Session probe.** On `ogpu up`, run a 30-second probe (cold read bandwidth at 66 MiB, 512 MiB, 2 GiB; empty-graph replay cost; a BF16 GEMM at 4096³ with `randn`) and store it with the session. This classifies 3 TB/s hosts and provides the per-device constants for §5.3 item 5. It also makes `ogpu gpus` able to rank hosts by measured, not listed, performance (strategy.md loop 4).
5. **Profile fidelity.** A `--fidelity profile` that routes to a counter-enabled provider (Modal today) and runs `ncu` with the short metric list from §4.3 and `--clock-control none --cache-control none`.
6. **Trace export.** `ogpu ledger --export-traces` producing the two datasets: the scheduling trace (arrivals, runtimes, prices, boot) and the kernel dataset (features, samples, device state).

Backfill: a one-off script can recover a few hundred labelled rows from the judge JSONs, `results.jsonl`, the `sides` metrics, and the dead lists, without any GPU time.

---

## 8. Pilot plan

A pilot that proves or disproves the kernel simulator with a small, auditable budget. Each phase has a measured exit criterion.

| Phase | Work | H200 time | Exit criterion |
|---|---|---|---|
| P0 Backfill and noise | Extract existing labelled rows; compute per-family CV of the judge and of our paired harness; publish the error budget | 0 | A table of reference noise per family, per protocol |
| P1 Record | Implement run record v1, raw samples, session probe; re-run the 20 most-recent decode-layer candidates under the new recording | ~2 h | Every row has device, clocks, power, input, protocol; probe detects host class |
| P2 Reference sweep | Time the reference ops (the 12 scored shapes × the 9-kernel chain, plus bf16 and MoE tracks) with 64 cold-L2 reps, two input distributions, on two different H200 hosts; one Modal pass with counters | ~6–8 h | Lookup table and roofline efficiencies per family; cross-host spread measured |
| P3 Model | Train items 3 and 4 of §5.3 on P0–P2 rows; evaluate with §5.4 | 0 | MAPE within 2× the reference CV per family; τ ≥ 0.7 on held-out problems; stated intervals cover ≥ 80% |
| P4 Proxy test | Re-time ~40 candidates on an H100 SXM; fit γ per family | ~2 h H100 | τ(H100, H200) per family; decide whether the correctness pool can rank |
| P5 Routing | Use the ranker to pick which 25% of a sweep's survivors get full reps; compare recovered best score and H200-hours against `ogpu sweep` without it on a replayed sweep | 0 (replay) then one live sweep | Recovers ≥ 90% of the best speedup at ≤ 50% of the H200 time |

Total new H200 time: about 10–12 hours, roughly $50 at current rates. The parameter-recovery microbenchmarks in §4.5 (HPMLL and RRZE suites on an H200) are a separate 2–4 hour run that fills a public gap and is worth publishing on its own.

What this pilot does not attempt: sub-2% absolute accuracy, cycle-level counters, serving-level TTFT, or anything that needs clock locking. Those sit at or below the noise of rented hardware.

---

## 9. Feasibility check (2026-11-23)

Written after the serving track and an audit of its data. This section overrides the optimism of §5 and §8 where they disagree.

### 9.1 What a perfect runtime predictor would have saved us

Total GPU spend across both OKC tracks was about $2,600: $202 of RunPod pod time on the kernel track (ogpu ledger) and $2,396 on Modal, of which $2,269 was the serving track's 8xH200 containers (Modal billing report, pulled 2026-11-23). The serving track is 87% of the money, so it decides the answer.

**Kernel track** (740 runs, 40 pod sessions, Oct 30 to Nov 5):

| Where the money went | Runs | Cost | Share |
|---|---:|---:|---:|
| Pod idle and overhead (pod time minus job time) | - | $121.0 | 60% |
| Infrastructure loss (lost, hang, timeout, launch error) | 117 | $23.3 | 12% |
| Probes, profiles and compile runs with no score | 379 | $22.7 | 11% |
| Timed candidates that did not beat the incumbent | 72 | $18.7 | 9% |
| Code failures (compile, import, correctness) | 123 | $10.5 | 5% |
| Timed candidates that set a new best | 36 | $6.2 | 3% |

**Serving track** (Modal 8xH200, 68 billed containers, 54 container-hours, Nov 7 to 20; H200 share $1,967, CPU and memory a further $302):

| Where the 8-GPU container time went | Minutes | H200 cost | Share |
|---|---:|---:|---:|
| Server boot at the start of every arm (median 4.5 min, p90 10.7 min) | 1,205 | $730 | 37% |
| Candidate arms measuring their ladder | 688 | $416 | 21% |
| Container up with no recorded session (failed launches, holds, harness crashes) | 535 | $324 | 16% |
| Session setup, gaps, in-session stock runs | 515 | $312 | 16% |
| Control arms measuring | 134 | $81 | 4% |
| Arms that failed before a ladder | 88 | $54 | 3% |
| Profiling arms measuring | 83 | $50 | 3% |

Of the 74 candidate arms that ran beside a control in the same container, 35 won by more than 1%, 32 tied within 1%, and 7 lost by more than 1%. 48 of the 74 moved less than 2%. The losers and ties cost $196 including their boots, 10% of the H200 spend. Another 73 candidate arms ($511) had no control in their container, so their outcome cannot be judged from the proxy. If they split like the classified ones, the ceiling rises to about 24%.

So a **perfect** predictor could have saved roughly 9% of kernel-track spend and 10–24% of serving spend. A realistic one, with 3–10% error, can only skip clear losers: about 2–4% of serving spend. Server boots alone cost more than every candidate ladder combined, and unrecorded container time cost more than all the losing and tied arms.

Predictions were also unreliable without a model. The serving ledger records a predicted gain before each experiment. In a rough parse, 12 of 22 positive predictions came in at less than half, and 8 had the wrong sign. Most of those were system-level changes (placement, scheduling, cache policy, prompt lookup), whose outcome depends on the workload and the scheduler. A per-kernel runtime model would not have predicted them either.

### 9.2 Why a learned kernel predictor is not feasible yet

- **Resolution.** Late-stage gains on both OKC tracks were 0.5–2% per lever. Paired measurement noise is 0.5–1%; published predictors reach 3–10% per kernel. The decisions that cost the most hardware time are below any model's resolution.
- **Data.** We hold a few hundred labelled observations across about ten problems. The literature's learned models train on 10⁴–10⁷ rows (GPU Forecasters 12,388 kernels; TenSet 51.6M records).
- **Features.** Persistent kernels launch with a fixed grid whatever their work, so the work must be logged separately. None of our traces recorded input shapes or per-call routing.
- **Transfer.** On the serving track, a Modal 8xH200 proxy over-read judge gains by about 1.7× in log terms, and Modal nodes split into speed classes about 10% apart. A model trained on one environment inherits that bias.

### 9.3 What is feasible now

| Simulator | Feasible? | Why |
|---|---|---|
| Scheduling and savings replay (strategy.md §2.5) | **Yes, now, no GPU** | The ledger, sessions table and Modal billing are a replayable trace. It targets the largest shares on both tracks: idle pods (60% of kernel-track spend), server boots (37% of serving) and unrecorded container time (16% of serving). It is also the product's savings proof. |
| Speed-of-light annotator (bytes and FLOPs vs measured H200 ceilings) | **Yes, now** | Deterministic, needs no training, and the serving retrospective names "price every hot kernel against its physical floor in the first week" as its top lesson. |
| Measured lookup for library ops | Yes, low differentiation | NVIDIA's aiconfigurator already ships H200 tables. Import them rather than rebuild them. |
| Learned ranker for agent-written kernels | **Not yet** | Gated on §9.4. |
| Cycle-level simulator | No | Needs a real-GPU trace first and runs 10⁴–10⁵× slower than hardware. |

### 9.4 How to start, with kill criteria

1. **Record (days, no GPU).** Implement the run record from §7: device identity, clocks, throttle reasons, power, raw per-repeat samples, candidate hash, input description. Every later step depends on it, and it pays for itself in debugging alone.
2. **Scheduling simulator MVP (one to two weeks, no GPU).** Replay the kernel ledger against fixed idle stop, break-even stop and a hindsight oracle. Replay the serving containers against a faster boot (weights and compiled graphs cached across arms), repeat arms run on an already-booted server, and "stop at the first failed gate". *Exit:* the dollar figure of avoidable idle and boot time. If it is under 20% of spend, the savings engine's idle and boot levers are weaker than assumed and the roadmap changes.
3. **Speed-of-light annotator (days, no GPU).** Per run: candidate time over the floor at its own byte count, using the measured size-dependent bandwidth ceilings. Surface it in the JSON result.
4. **Ranking baseline on backfilled data (days, no GPU).** For every OKC problem with several timed candidates, measure Kendall τ against the paired measurement for three zero-training baselines: speed-of-light ratio, static compile features, and an LLM asked to rank (the GPU Forecasters setup, prompted only). *Kill:* if no baseline reaches τ ≥ 0.5 on held-out problems, stop the predictor work. *Proceed:* only if a baseline is useful and the residual looks learnable.
5. **Only then the §8 pilot** (10–12 H200 hours), scoped to the families where step 4 showed signal.

The honest framing for collaborators: the first deliverable is a **dataset and an error budget**, not a simulator. An open H200 dataset of agent-written kernels with raw samples, device state and measured noise floors does not exist publicly, and it is what any predictive model would need first.

## 10. References

Local and project sources
- `~/.ogpu/ledger.db`; `open_kernel_challenge/profiles/*.json`; `open_kernel_challenge/tools/bench.py`; `research/2026-11-01_breakthrough_round2/bf16/screen.py`; `okloop/LEARNINGS.md`; `FRONTIER_HANDOFF.md`; `muse_bf16_proj/verifiable_loop/runs/profile066_001/`.
- alygg77, *H200 measured facts for the Open Kernel Challenge*, Apache-2.0 (archived at `_archive/research_dump/alygg77_okc-muse-spark-kernels/docs/H200_MEASURED_FACTS.md`).
- vjeux, *okc-2026* `docs/ideas.md` (wgmma emulation on sm_86; `vc` cost model notes).
- Earlier note: *Measurement, not slowness, sets H200 simulator accuracy* (2026-11).

Measurement and noise
- NVIDIA, ERR_NVGPUCTRPERM: https://developer.nvidia.com/ERR_NVGPUCTRPERM and CUPTI note https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-cupti
- NVIDIA Nsight Compute CLI (clock and cache control): https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
- NVIDIA nvbench (cold measurement, stopping rule, throttle detection): https://github.com/NVIDIA/nvbench
- Triton `do_bench` and the write-flush issue: https://github.com/triton-lang/triton/issues/12554
- CUTLASS GEMM measurement methodology: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html
- Part-time power measurements (NVML sampling): https://arxiv.org/html/2312.02741v3
- Input-dependent power usage in GPUs: https://arxiv.org/html/2409.18324v1; Horace He on data-dependent matmul speed: https://www.thonking.ai/p/strangely-matrix-multiplications
- PRISM (fleet variance): https://arxiv.org/html/2510.15596v1; PAL: https://arxiv.org/html/2408.11919v2; SiliconData cloud GPU study: https://downloads.silicondata.com/documents/GPGPU26_SiliconData.pdf
- Power capping H100/H200: https://arxiv.org/html/2604.11391; stas00 MAMF finder: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md
- Standard Kernel, high-fidelity kernel benchmarking: https://standardkernel.com/blog/in-pursuit-of-high-fidelity-gpu-kernel-benchmarking/
- GPU MODE kernelbot evaluator: https://github.com/gpu-mode/reference-kernels (`problems/nvidia/eval.py`)

Predictors and simulators
- Habitat (ATC'21): https://github.com/geoffxy/habitat; NeuSight (ASPLOS'25): https://github.com/sitar-lab/NeuSight; gpu-mangrove: https://github.com/UniHD-CEG/gpu-mangrove
- TenSet: https://github.com/tlc-pack/tenset; TLP: https://github.com/zhaiyi000/tlp; CDMPP: https://github.com/joapolarbear/cdmpp
- KernelSight-LM: https://arxiv.org/abs/2606.28565; PM2Lat: https://arxiv.org/abs/2603.00549; WaveTune: https://arxiv.org/abs/2604.10187; TileSight: https://arxiv.org/abs/2607.22432; ForeSight: https://arxiv.org/abs/2611.13762; SynPerf: https://arxiv.org/abs/2601.14910; Jarmusch & Chandrasekaran analytical model: https://arxiv.org/abs/2605.04178
- GPU Forecasters: https://github.com/codezakh/gpu-forecasters; KernelPro: https://arxiv.org/abs/2606.26453; SpecGen: https://arxiv.org/abs/2606.17518; KernelBench-Verified: https://github.com/facebookresearch/kernel_bench_verified; Static PTX metrics: https://arxiv.org/abs/2607.02541
- KTT profile-based search: https://arxiv.org/abs/2102.05297; Kernel Tuner simulation mode: https://arxiv.org/abs/2509.26300; AdaTune: NeurIPS 2020
- Accel-Sim 2.0: https://github.com/accel-sim/accel-sim-framework and https://arxiv.org/abs/2608.22602; Sim-FA: https://arxiv.org/abs/2605.00555; GTSim: https://arxiv.org/abs/2607.11262; ClusterSim: https://github.com/Tim453/ClusterSim
- Vidur: https://github.com/microsoft/vidur; AIConfigurator: https://github.com/ai-dynamo/aiconfigurator; LLMServingSim 2.0: https://arxiv.org/abs/2602.23036; Revati: https://arxiv.org/abs/2601.00397

Microbenchmark suites and H200 data
- HPMLL/NVIDIA-Hopper-Benchmark: https://github.com/HPMLL/NVIDIA-Hopper-Benchmark; RRZE gpu-benches: https://github.com/RRZE-HPC/gpu-benches; Accel-Sim tuner: https://github.com/accel-sim/accel-sim-framework (`util/tuner/`)
- Hopper L2 topology work (no code): DGNA https://arxiv.org/abs/2607.19922; MICRO'24 real GPU NoC; GemAtlas https://arxiv.org/abs/2611.13860
- H100 vs H200 controlled serving comparison: https://jarvislabs.ai/ai-faqs/nvidia-h100-vs-h200-gpu-comparison; batch-1 decode is launch-bound on H100: https://arxiv.org/pdf/2605.30571
