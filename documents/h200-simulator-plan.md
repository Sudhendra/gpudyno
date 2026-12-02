# H200 simulator: the plan, the data and the sources

*2026-11-28. This is the working plan. The reasoning behind it is in [`h200-simulation-measurements.md`](h200-simulation-measurements.md) (research note, sections 1–9). The serving-data audit is at `open_kernel_challenge/serving/research/simulation_data_audit_2026-11-20.md`.*

Paths below are relative to `~/Desktop/projects/` unless they start with `~`. Several of them point at unpublished OKC serving data (§5.3). Review this file before committing it to the public repository.

---

## 1. What we are building

The simulator answers two questions without renting an H200:

1. **How fast would this run on an H200?** For an agent's kernel candidate or a standard operation at a given size.
2. **What would this session cost, and where is the waste?** For a sequence of agent jobs on rented machines.

It will:

- Catch broken or hopeless candidates before they reach an H200.
- Rank candidates whose speeds differ by roughly 6–10% or more.
- Say how far a kernel is from the physical speed limit.
- Predict a session's cost and flag slow machines.

It will not settle 1–2% differences. Those stay on real hardware.

## 2. Decisions already made

| Decision | Why | Where it came from |
|---|---|---|
| Start with recording, not a model | Nothing we ran recorded GPU state, so a slow machine could not be told apart from slow code | Serving audit §6 |
| Build the cost simulator before any speed predictor | Idle pods (60% of kernel-track spend), server boots (37% of serving H200 spend) and unrecorded container time (16%) outweigh everything a speed predictor could save | Research note §9.1 |
| A learned speed predictor is gated | A perfect one could have saved 9% of kernel-track spend and 10–24% of serving spend; a realistic one 2–4% | Research note §9.1–9.2 |
| Gate: free ranking methods must reach Kendall τ ≥ 0.5 on unseen problems | Below that, ranking is barely better than chance | Research note §9.4 |
| Predict ratios against a same-machine reference, never absolute times across machines | Machines differ by up to 10–15%; same-container comparisons agree to about 0.5% | Serving audit §3.3 |
| Divide proxy gains by about 1.7 when estimating judge gains | Across 21 tree pairs the judge's gain was 0.55–0.6× the proxy's | Serving audit §3.1 |
| First external deliverable is a dataset and an error budget | No public H200 dataset of agent-written kernels with timings and device state exists | Research note §9.4 |

---

## 3. The plan

Seven phases. Phases 0–4 need no GPU and take about four weeks together. Phase 5 is the go or no-go point for any learned model.

### Phase 0. Recording (3–5 days, no GPU)

**What.** Every run leaves a full receipt, written by the job runner at start and end.

| Group | Fields |
|---|---|
| Machine | GPU UUID, serial, name, PCI bus id, VBIOS, driver, CUDA, SM count, `clocks.max.sm`, `clocks.max.memory`, memory total, L2 size, PCIe gen and width, provider, tier, hostname |
| GPU state during the run (sampled at 1 Hz, stored as min / median / max per timed region) | `clocks.current.sm`, `clocks.current.memory`, `power.draw.instant`, `power.limit`, `enforced.power.limit`, `temperature.gpu`, `temperature.memory`, `pstate`, `clocks_event_reasons.active` and its per-reason flags; energy delta from `nvmlDeviceGetTotalEnergyConsumption` |
| Host | cgroup CPU quota and throttled periods, CPU model, other processes on the GPU |
| What ran | SHA-256 of the candidate file and each compiled extension; `-Xptxas -v` output (registers, spills, shared memory); launch grid and block; input shapes, dtype, seed and how the input was generated |
| How it was measured | Eager or CUDA graph, iterations per graph, cache policy (flush type and size), warmup, repeats, stopping rule |
| Result | Every per-repeat timing as a list, not just the summary |

**Code to change.**

- `openGPU/src/ogpu/remote/jobrun.py`: write the machine block at job start; run the NVML sampler thread; write the state summary at job end.
- `openGPU/src/ogpu/ledger.py`: a sidecar table keyed by run id (or new columns through `EXTRA_COLUMNS`).
- `openGPU/src/ogpu/runner.py`: carry the new fields into the JSON result.
- `openGPU/src/ogpu/okc.py`: keep per-repeat lists, `speed_of_light_ns` and the per-kernel table from OKC judge output.
- `openGPU/src/ogpu/providers/modal_app.py`: the same machine and state blocks for Modal jobs.
- Precedent for the sampler: `openGPU/src/ogpu/telemetry.py` and `openGPU/src/ogpu/remote/reaper.py` already call `nvidia-smi`.
- A session probe on `ogpu up`, about 30 seconds: cold read bandwidth at 66 MiB, 512 MiB and 2 GiB; empty CUDA-graph replay cost; a 4096³ BF16 matmul on random data.

**Done when.** A run on RunPod and a run on Modal both produce a complete receipt, and the probe tells a slow host from a normal one.

### Phase 1. Backfill one dataset from what we already have (2–3 days, no GPU)

**What.** Pull every existing labelled result into two tables with the Phase 0 schema. Missing fields are marked missing, never guessed.

| Table | Rows come from |
|---|---|
| `jobs` (for the cost simulator) | ogpu ledger runs and sessions; serving containers from Modal billing joined to session timelines |
| `kernels` (for the speed work) | OKC judge records, local paired screens, experiment logs and dead lists, serving traces (dense matmuls only), single-GPU microbenchmarks |

Inputs are listed in §5. Existing extraction scripts to reuse are in `open_kernel_challenge/serving/out/sim_audit_2026-11-20/` (`proxy_table.py`, `judge_table.py`, `kstats.py`, `serving_spend.py`, `arm_outcomes.py`).

**Done when.** Both tables exist with a per-row source path, and the noise table (§6) can be recomputed from them.

### Phase 2. Cost simulator (1–2 weeks, no GPU)

**What.** Replay past sessions under different rules and report the dollars each rule would have saved. This is the trace-driven simulator in `strategy.md` §2.5.

Rules to replay:

- Kernel track: fixed 20-minute idle stop (today), break-even stop, a learned stop, and a hindsight oracle.
- Serving track: faster boot (weights and compiled graphs cached across arms), repeat arms on an already-booted server, stop at the first failed gate.

Inputs: `jobs` table from Phase 1, plus prices from the provider modules.

**Done when.** It reports avoidable dollars per lever for both tracks. **Exit test:** if avoidable idle plus boot is under 20% of spend, the savings engine's idle and boot levers are weaker than assumed and the roadmap changes.

### Phase 3. Speed-limit check (2–3 days, no GPU)

**What.** For each run, the fastest physically possible time from bytes moved and math done, using measured H200 limits at the run's own size. Report "this kernel is at 70% of its limit" in the JSON result.

Measured limits to use (from `H200_MEASURED_FACTS.md` in §5.2, except the matmul row, which is from stas00's MAMF table in §7):

| Limit | Value |
|---|---|
| Cold HBM read, 2 GiB | 4.60 TB/s |
| Cold HBM read, 512 MiB / 128 MiB / 66 MiB | 4.52 / 4.19 / 3.63–3.81 TB/s |
| Sustained BF16 matmul at 700 W | about 755 TFLOP/s at 1.86–1.92 GHz |
| Empty CUDA-graph replay | 4.70–4.74 µs |
| Per-SM write to L2 | 40–50 GB/s |

**Done when.** Every OKC judge record and every serving dense-matmul row has a "fraction of limit" value, and the values match the team's hand-made floor tables (`serving/research/ceiling_physics_v2_2026-11-13.md`) within a few percent.

### Phase 4. Lookup table for standard operations (about 1 week, no GPU)

**What.** Measured H200 times for matrix multiply, attention and MoE at common sizes, answered by lookup plus interpolation.

- Import NVIDIA's aiconfigurator `h200_sxm` Parquet tables (§5.4).
- Add our in-serving dense-matmul timings from the Kineto traces. They are clean labels: 4–6% spread within a trace and 0.4–3% across the 8 GPUs.
- Do not add MoE or attention timings from the traces until routing and context lengths are recorded (Phase 0). Their duration varies over 20× under a fixed launch shape.

**Done when.** Held-out measured points are predicted within the measurement's own noise for dense matmuls.

### Phase 5. Ranking test: the go or no-go gate (about 1 week, no GPU)

**What.** For every OKC problem where several candidates were timed, check how well three free methods order them:

1. The speed-limit ratio from Phase 3.
2. Compile-time features (registers, spills, instruction mix, launch shape).
3. An LLM asked to rank the candidates from their source, with no training.

Measure Kendall τ (ranking agreement) against the paired measurements, on problems held out from any tuning.

**Exit test.** If no method reaches τ ≥ 0.5, stop the speed-predictor work and keep Phases 0–4 as the product. If one does, train a small model on its residual errors, and require it to say "not sure, time it" when its confidence is low.

### Phase 6. Paid pilot (about 1 week, 10–12 H200 hours, roughly $50)

**What.** Fill the gaps Phase 5 exposed, only for the kernel families where it showed signal.

- Reference sweep: the scored shapes of each OKC track with 64 cold-cache repeats, two input distributions, on two different H200 hosts, plus one Modal pass with hardware counters (Modal allows `ncu`; RunPod does not).
- H100 proxy test: re-time about 40 candidates on an H100 SXM and measure how well its ranking matches the H200's, per family.
- Optional, 2–4 extra hours: run the open Hopper microbenchmark suites on an H200 (no public run exists).

**Done when.** Per family: median error within twice the reference noise, ranking agreement τ ≥ 0.7 on held-out problems, and stated confidence intervals that contain the true value at least 80% of the time.

### Phase 7. Later, only if Phases 5–6 pass

- Use the ranker inside `ogpu sweep` to pick which quarter of candidates get full timing. Success means recovering at least 90% of the best result at half the H200 time.
- Export measured H200 times in aiconfigurator's format so serving simulators can use agent-optimized kernels.
- Re-run the reference sweep after every driver, CUDA or library upgrade, and alarm on drift.

---

## 4. Timeline

| Week | Work | GPU |
|---|---|---|
| 1 | Phase 0 recording; Phase 1 backfill | none |
| 2 | Phase 2 cost simulator; Phase 3 speed-limit check | none |
| 3 | Phase 2 finish; Phase 4 lookup table | none |
| 4 | Phase 5 ranking test and the go or no-go decision | none |
| 5 | Phase 6 pilot, if the gate passed | 10–12 H200 hours |

---

## 5. Data and where it lives

### 5.1 openGPU

| What | Path | Notes |
|---|---|---|
| ogpu ledger (runs and sessions) | `~/.ogpu/ledger.db` | 740 runs and 40 pod sessions, Oct 30 to Nov 5, kernel track only. No serving runs |
| Research note | `openGPU/documents/h200-simulation-measurements.md` | Measurement catalogue, model options, feasibility (§9) |
| Strategy (cost simulator spec) | `openGPU/documents/strategy.md` §2.5 | |
| Code to change in Phase 0 | `openGPU/src/ogpu/{remote/jobrun.py, ledger.py, runner.py, okc.py, providers/modal_app.py}` | |

### 5.2 OKC kernel track

| What | Path | Notes |
|---|---|---|
| Judge records | `open_kernel_challenge/profiles/*.json` | 23 jobs, 260 scored cases: 20–60 raw repeats, `speed_of_light_ns`, paired ratio, graph overhead, per-kernel table per case |
| Local paired screen harness | `open_kernel_challenge/research/2026-11-01_breakthrough_round2/bf16/screen.py` | Interleaved pairs, bootstrap 95% CI, two input distributions |
| Bench harness | `open_kernel_challenge/tools/bench.py` | Fixed seed, cold cache, graph replay; its `results.jsonl` lived on the pod, not locally |
| Experiment logs | `open_kernel_challenge/muse_decode_layer/EXPERIMENTS.md`, `open_kernel_challenge/muse_bf16_proj/EXPERIMENTS.md`, `open_kernel_challenge/muse_bf16_proj/experiments/` | Free text; about 70 experiment folders |
| Dead list with effect sizes | `open_kernel_challenge/okloop/LEARNINGS.md` | 96 keep and dead entries, 16–20 paired repeats each |
| Hardware counters (Modal H200) | `open_kernel_challenge/muse_bf16_proj/verifiable_loop/runs/profile066_001/` | Full `ncu` with PC sampling |
| Nsight traces | `open_kernel_challenge/muse_decode_layer/pod/nsys001/*.nsys-rep`, `open_kernel_challenge/prefill_loop/profiles/s16_ft32full_mix.ncu-rep` | |
| Measured H200 limits (public, Apache-2.0) | `open_kernel_challenge/_archive/research_dump/alygg77_okc-muse-spark-kernels/docs/H200_MEASURED_FACTS.md`, `.../NEGATIVE_RESULTS.md` | Upstream: https://github.com/alygg77/okc-muse-spark-kernels |
| vjeux's notes (public) | `open_kernel_challenge/baselines/2026-10-26_cross_track/upstream/docs/ideas.md` | Per-shape judge timings, H100 timings, wgmma emulation on sm_86. Upstream: https://github.com/vjeux/okc-2026 |
| Context | `open_kernel_challenge/FRONTIER_HANDOFF.md`, `open_kernel_challenge/H200_SM90A_PLAYBOOK.md` | |
| GPU identity lines | `open_kernel_challenge/output/modal_decode_*.log` | Name, power limit, max clock, driver |

### 5.3 OKC serving track (unpublished raw data)

| What | Path | Notes |
|---|---|---|
| Modal 8xH200 sessions | `open_kernel_challenge/serving/out/2026*T*Z/` and nested `serving/out/{s1..s5,q05,q06,q09,rlg,modal_prof,modal_a3c,modal_s3,vol}/**/2026*T*Z/` | 100 sessions. Per arm: `proxy.rungs`, `startup.txt`, `src.txt`, `args.txt`, `env.txt`, `server.log`. Per session: `timeline.txt`, `gpu_util.csv` (1 Hz power, no clocks), `nccl.jsonl`, `session_args.txt` |
| Kineto traces | `open_kernel_challenge/serving/out/**/prof/*.trace.json.gz` | About 330 rank-traces in about 40 items. No input shapes |
| Judge results | `open_kernel_challenge/serving/out/judge/status_*_fetched.json`, `jobmap_*.tsv`, `open_kernel_challenge/serving/out/judge_log.tsv` | 36 jobs, 16 nodes, node id per job |
| MoE straggler extraction | `open_kernel_challenge/serving/out/straggler_2026-11-18/` | Per step, layer and rank expert time; temporal holdout |
| Single-GPU microbenchmarks | `open_kernel_challenge/serving/out/ubench/` | Grouped NVFP4 MoE vs Marlin, 20 raw repeats per case, synthetic routing |
| Audit scripts, extracted tables, billing | `open_kernel_challenge/serving/out/sim_audit_2026-11-20/` | `proxy_rungs.csv`, `judge_rungs.csv`, `kstats.json`, `serving_sessions.json`, `modal_billing_daily.json`, `modal_billing_hourly_2026-11-{06,13,20}.json` |
| Team analyses | `open_kernel_challenge/serving/research/{trace_k23_placed_2026-11-18, moe_straggler_2026-11-18, decode_host_gap_2026-11-18, expert_gap_2026-11-19, trace_koproj_c32_2026-11-17, ceiling_physics_v2_2026-11-13, dead_ends_considered}.md` | |
| Data audit | `open_kernel_challenge/serving/research/simulation_data_audit_2026-11-20.md` | |
| Score model and ladder tools | `open_kernel_challenge/serving/harness/{score_model.py, lad_read.py, ladder.py, profile_session.sh, straggler_sim.py}` | `score_model.py` reproduces the judge score to 0.4% |
| Method, handover, day log, predictions | `open_kernel_challenge/serving/{METHOD.md, HANDOVER_2026-11-18.md, NEXT_STEPS_2026-11-08.md, VALUE_TABLE.md}` | |
| Experiment ledger with pre-registered predictions | `~/Desktop/Obsidian/my-dump/GPU Kernel/OKC Serving Experiment Ledger.md` | 83 rows |

### 5.4 External data

| What | Where | Used in |
|---|---|---|
| aiconfigurator H200 operator tables | https://github.com/ai-dynamo/aiconfigurator (`systems/data/h200_sxm/`) | Phase 4 |
| KernelBench-Verified, LLM kernels timed on H200 | https://github.com/facebookresearch/kernel_bench_verified | Phase 5 held-out test |
| GPU Forecasters kernel archive (A100, L40S) | https://github.com/codezakh/gpu-forecasters | Phase 5 LLM-ranking setup |
| Hopper microbenchmark suites | https://github.com/HPMLL/NVIDIA-Hopper-Benchmark, https://github.com/RRZE-HPC/gpu-benches | Phase 6 optional |
| Earlier accuracy-ceiling survey | `~/Downloads/H200 simulator accuracy limits.md` | Background |

---

## 6. Numbers the simulator must respect

| Comparison | Noise floor | Source |
|---|---|---|
| Same container, same tree | 0.4–0.7% | serving audit §4 |
| Paired local A/A (kernel track) | 0.6–0.9% | `okloop/LEARNINGS.md` |
| Different Modal containers, same tree | 1.2–4.6% median; slow group about 10% behind | serving audit §3.3 |
| Judge stock across nodes | 0.4–0.7% | serving audit §3.3 |
| Kernel judge, single case | about 5% per-case spread | research note §3 |
| Judge rep spread in one scored run | 8.6% at 1 user, 5.5% at 4, 0.9% at 16; 32 users is one rep | serving audit §4 |
| Dense matmul in a trace, same config | 4–6% within a trace, 0.4–3% across ranks | serving audit §4 |

Known biases:

- The Modal proxy over-reads judge gains by about 1.7× (log scale).
- Single-GPU benchmarks at random routing overstate serving gains at low concurrency, because real decode hits 3–4 experts per rank, not about 57.
- Profiled runs are up to about 8% slower than unprofiled ones, and host-side times are far worse.
- Barrier and all-reduce kernel durations measure waiting, not work.
- All 78 proxy sessions reuse one stock run from Nov 15; the judge reuses one stock run per node.

---

## 7. Sources

Measurement method

- NVIDIA ERR_NVGPUCTRPERM (why counters fail in containers): https://developer.nvidia.com/ERR_NVGPUCTRPERM
- Nsight Compute clock and cache control: https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html
- nvbench stopping rule and throttle detection: https://github.com/NVIDIA/nvbench
- CUTLASS GEMM measurement guidelines: https://docs.nvidia.com/cutlass/latest/media/docs/cpp/gemm_performance_measurement_methodology_guidelines.html
- Triton write-flush bias: https://github.com/triton-lang/triton/issues/12554
- NVML power sampling limits: https://arxiv.org/html/2312.02741v3
- Input data changes power and speed: https://arxiv.org/html/2409.18324v1 and https://www.thonking.ai/p/strangely-matrix-multiplications

Hardware variance

- PRISM, fleet GPU variance: https://arxiv.org/html/2510.15596v1
- SiliconData cloud GPU study (bimodal H200 bandwidth): https://downloads.silicondata.com/documents/GPGPU26_SiliconData.pdf
- H100 and H200 under power caps: https://arxiv.org/html/2604.11391
- Sustained H200 matmul FLOPS and clocks: https://github.com/stas00/ml-engineering/blob/master/compute/accelerator/README.md

Speed models

- Roofline × learned efficiency, H200 included: KernelSight-LM https://arxiv.org/abs/2606.28565
- Dimensionless per-tile features: NeuSight https://github.com/sitar-lab/NeuSight
- Cross-GPU wave scaling: Habitat https://github.com/geoffxy/habitat
- Static PTX features: gpu-mangrove https://github.com/UniHD-CEG/gpu-mangrove
- Ranking losses and top-k evaluation: TenSet https://github.com/tlc-pack/tenset
- LLM relative-speedup forecaster with abstention: https://github.com/codezakh/gpu-forecasters
- Raw counters vs bottleneck summaries for agents: KernelPro https://arxiv.org/abs/2606.26453
- Analytical H200 GEMM model: TileSight https://arxiv.org/abs/2607.22432
- Counter-based per-unit model: ForeSight https://arxiv.org/abs/2611.13762

Cost simulator and autotuning

- Kernel Tuner simulation mode (replaying cached measurements): https://arxiv.org/abs/2509.26300
- Serving simulators that consume per-operator times: Vidur https://github.com/microsoft/vidur, Revati https://arxiv.org/abs/2601.00397

---

## 8. Open questions for us

1. Commit this file publicly as is, or move §5.3 to the private OKC repository first?
2. Is the Phase 2 exit threshold of 20% of spend the right bar?
3. For Phase 5, which LLM do we use for the ranking baseline, and do we count its cost against the method?
4. Does Nishant's offer cover GPU time or LLM credits? The answer decides whether Phase 6 or the Phase 5 LLM baseline is the better use of it.
