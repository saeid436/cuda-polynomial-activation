# Performance analysis

## Method and evidence

Three experiments ran on the same RTX 5060 Laptop GPU using PyTorch
2.11.0+cu128 and CUDA 12.8. The frozen data contains 76 configurations
and 532 batch averages, each of 1,000 invocations. We verified all
76 event/wall medians and event minima/maxima against the samples.
Each case was validated against eager output; maximum FP32 difference
across measured configurations was 1.9073486328125e-6.

The earlier 6.25× speedup came from a different benchmark (time.time,
no explicit warm-up or initial synchronization, different eager
expression). It should not be compared directly against revised results.
The old Nsight Compute report at 64 threads is retained as historical context;
the comparisons below use only the new six reports and three measured runs.

## 1. Block-size experiment

| Variant | Best tested config | Event median (µs) | Speedup |
|---|---|---:|---:|
| Eager | — | 33.545 | 1.00× |
| Baseline | 256 threads | 12.371 | 2.71× |
| Scalar | 128 threads, cap 32 | 11.129 | 3.01× |
| Vector4 | 128 threads, cap 32 | 11.109 | 3.02× |

At 1024 threads, scalar took 24.665 µs and vector4 took 11.354 µs,
a 2.17× ratio of medians. Vector4 won all seven corresponding
repeat-index comparisons (the randomized cases do not execute
simultaneously, so these are descriptive comparisons). At 128 threads
vector4 won five of seven and the median gap was only 0.020 µs.
No significant difference is claimed at 128 threads.

## 2. Grid cap experiment

| Threads/block | Best scalar cap | Uncapped median (µs) | Capped median (µs) |
|---:|---:|---:|---:|
| 64 | 32 | 24.982 | 11.261 |
| 128 | 12 | 19.283 | 11.678 |
| 256 | 6 | 21.732 | 11.660 |
| 512 | 12 | 22.344 | 11.687 |

For 64 threads, limiting the grid cut the number of blocks from 15,625
to 832 and won all seven repeat-index comparisons; the same-run median
ratio was 2.22×. The best scalar and vectorized medians were 11.261
and 11.415 µs respectively. Different best configurations across
experiments indicate that we should not choose a universal launch policy
from one run.

The float4 kernel processes 250,000 vectors for one million floats.
At 512 threads, ceil(250000/512) = 489 blocks. Caps 0, 24, 32 and 48
all generate that same grid on a 26-SM device, yet observed medians
range from 11.415 to 12.141 µs. This is direct evidence of practical
timing variation. Similarly, a cap that does not bind should not
be called an improvement in launch geometry.

## 3. Framework comparison

| Case | Median event time (µs) | Range (µs) |
|---|---:|---:|
| Eager | 33.204 | 30.176–38.871 |
| torch.compile (fullgraph) | 44.502 | 39.041–67.385 |
| Triton (block 256) | 22.839 | 21.416–58.407 |
| Scalar (64 threads, cap 32) | 11.352 | 10.710–16.390 |
| Vector4 (64 threads, cap 32) | 10.993 | 10.753–17.213 |

In this run, the selected vector4 case won all seven repeat-index
comparisons against both compiled and Triton. Its median was 3.02×,
2.08× and 4.05× faster than eager, Triton and compiled respectively
as ratios of median batch timings. Compiled was slower than eager despite
validation and warm-up occurring before measurement. The benchmark
measures application/API submission plus GPU work, not isolated
compiled kernel time. It cannot attribute the result to Inductor,
Triton code generation, launch gaps or any particular backend behavior
without profiling those paths. Triton uses one fixed block size of 256;
compiled uses default settings with fullgraph=True. Neither was tuned
with the same search as CUDA, so this is a configuration comparison,
not a general ranking of frameworks. First-call compilation time is
excluded by validation/warm-up; later compilation was not independently traced.

## 4. Nsight Compute comparisons

Six reports each collected 39 passes on one selected launch. The
reported duration is kernel duration under profile conditions, not
the unprofiled application timing. The profile metrics CSV includes
the raw counter names in a separate long-form table. The exported
details contain profiler rules and suggestions; their estimated
speedups are not measured improvements.

| Config | Blocks | Duration (µs) | Registers/thread | Achieved occupancy | DRAM throughput | Waves/SM |
|---|---:|---:|---:|---:|---:|---:|
| Scalar 64, uncapped | 15,625 | 55.008 | 26 | 57.18% | 25.33% | 25.04 |
| Scalar 64, cap 32 | 832 | 19.872 | 26 | 77.85% | 70.35% | 1.33 |
| Scalar 128, cap 32 | 832 | 19.232 | 26 | 83.30% | 72.75% | 2.67 |
| Vector4 128, cap 32 | 832 | 18.272 | 40 | 86.84% | 76.45% | 2.67 |
| Scalar 1024, cap 32 | 832 | 67.648 | 26 | 59.85% | 20.59% | 32.00 |
| Vector4 1024, cap 32 | 245 | 27.424 | 40 | 55.13% | 50.86% | 9.42 |

The theoretical occupancy is 100% at 64/128 threads and 66.67%
at 1024 threads for these configurations. Registers increase from
26 to 40 with vector4; no spill requests were recorded.

### Capping the scalar grid

The capped 64-thread scalar kernel executes 382,022 warp instructions,
compared with 2,406,250 uncapped (84.1% reduction). Global load/store
instruction counts and sectors are unchanged. Grid reuse and reduced
per-thread/block overhead are consistent with fewer non-memory
instructions and better utilization; this is not a direct measurement
of the hardware block scheduler's cost. The profile duration improves
2.77×; the independent unprofiled sweep showed 2.22×. At 64 threads,
624 blocks can be resident across 26 SMs in a full wave, so cap 32
still launches a partial wave. Eliminating the partial wave alone
does not explain or guarantee the best timing.

### Vectorization at matched block sizes

| Metric | Scalar | Vector4 |
|---|---:|---:|
| Executed global load warp instructions | 31,250 | 7,813 |
| Executed global store warp instructions | 31,250 | 7,813 |
| L1TEX global load sectors | 125,000 | 125,000 |
| L1TEX global store sectors | 125,000 | 125,000 |
| Useful bytes per load/store sector | 32 | 32 |

These counts hold in both the 128- and 1024-thread comparisons.
Vectorization reduces load and store warp instructions by approximately 75%
while transferring the same number of sectors. Sector utilization was
already full in the scalar kernel; this is a memory instruction reduction,
not a 75% reduction in transferred data or evidence of better coalescing.
The last warp has fewer useful vector lanes, accounting for 7,813
rather than 7,812.5 executed vector load/store warp instructions.

At 128 threads, both variants launch 832 blocks. Executed warp
instructions decrease from 500,166 to 419,030 (16.2%). Profiled
duration improves only 1.05×; registers increase and the per-warp
long-scoreboard stall cycles do not fall (22.86 → 26.59). Higher
achieved occupancy does not produce a proportionate speedup.

At 1024 threads, the vectorized workload requires just 245 blocks
rather than the scalar cap of 832. Total executed warp instructions
decrease from 2,100,934 to 805,658 (61.7%), and waves decrease
from 32.00 to 9.42. Profiled duration improves 2.47×; DRAM utilization
rises despite slightly reduced achieved occupancy. The advantage
combines wider memory access and a different grid geometry, so one
cannot attribute the entire gain to vector instructions alone.

### Scheduler and stall interpretation

| Config | Eligible warps/scheduler | Long scoreboard cycles per issued instruction | Share of inter-issue cycles |
|---|---:|---:|---:|
| Scalar 64 uncapped | 1.28 | 6.00 | 42.82% |
| Scalar 64 cap 32 | 0.53 | 31.90 | 82.86% |
| Scalar 128 | 0.80 | 22.86 | 75.57% |
| Vector4 128 | 0.82 | 26.59 | 76.96% |
| Scalar 1024 | 1.34 | 6.93 | 37.26% |
| Vector4 1024 | 1.41 | 7.30 | 43.35% |

The faster capped kernel actually has a greater long-scoreboard share
and fewer eligible warps per scheduler. A change in instruction mix
and count can change this ratio substantially. Do not treat the stall
share as a percentage of total runtime or assume reducing it will
automatically reduce latency. These profiles support the reduction
in work and memory instruction overhead more directly than a claim
of reduced long-scoreboard stalls.

### Memory traffic and cache effects

The algorithm does three FLOPs per 8 useful bytes (0.375 FLOP/byte).
The physical device reports a 32 MiB L2 cache, while the one-million-FP32
input and output together occupy 8 MB. Repeated identical tensors and
allocator reuse can benefit from caching; event-time effective bandwidth
(727.75 GB/s for the best framework-run vector4 case) is not DRAM bandwidth.
The six profiles record about 4.005–4.008 MB of DRAM reads, zero DRAM write
bytes during the selected launch interval, and 250,000 total global
load/store sectors. Zero externally counted writes does not imply
no stores: output data may still be cached or written back outside
the measured window. L1 hit rates are 0%; L2 hit rates about 0.25–0.32%
in the selected profiles. Default replay/cache behavior and single-use
streaming loads can contribute; these are not the cache hit rates of
the repeated unprofiled benchmark. No cache optimization speedup is
claimed.

## Nsight Systems trace audit

The supplied SQLite exports were opened read-only and summarized using
profiling/summarize_nsys.py. Raw databases and profiler reports are not
included because they contain local system metadata and paths.

| Trace | Runtime records | cudaLaunchKernel calls | GPU kernel records |
|---|---:|---:|---:|
| 2024.6.2 | 0 | 0 | 0 |
| 2025.3.2 | 41,221 | 40,906 | 0 |
| 2025.3.2 (LD_LIBRARY_PATH unset) | 41,221 | 40,906 | 0 |

In the newer trace, cudaLaunchKernel aggregated API duration was 485.552 ms
(mean 11.870 µs, median 5.595 µs as printed by nsys). This is CPU-side API
duration, not GPU execution latency. Approximately 91.3% of recorded API
time was spent in cudaLaunchKernel; it is not 91.3% of overall runtime.

The expected number of launches from the six benchmark cases is
3 × 5,100 + 5 × 5,100 = 40,800. The observed 40,906 API calls are consistent
with additional validation and initialization calls. This does not by
itself verify the exact kernel count of each individual case.

No GPU kernel or memcpy records appear in the supplied exports. The
newer profiler loaded its bundled CUPTI 13.1 library, and removing
LD_LIBRARY_PATH did not restore GPU activity. The root cause was not
established. WSL/profiler compatibility remains a candidate; do not
infer a CUDA/PyTorch runtime mismatch from this evidence.

The revised profiling workload emits NVTX ranges and isolates one kernel
configuration per report. If GPU activity is still missing, compare with
a standalone CUDA workload and check the current NVIDIA documentation
and Windows driver before changing the working CUDA environment.

## Limitations and follow-up

- One GPU and one FP32 size; tensor scaling beyond L2 and FP64 timing are future experiments.
- Seven batch observations per configuration, not 7,000 independent samples.
- Best-of-search comparisons have selection bias; confirm on independent runs.
- Reused tensor and output allocator can benefit from cache reuse.
- Profiled launch times/counters are replay-dependent; each configuration has one report.
- Backend settings and power/clock state were not fully controlled or recorded;
  compiled and Triton kernels were not profiled or tuned exhaustively.
- No fused backward or end-to-end training performance claim.
- The native source compiled locally and all seven tests passed according
  to the supplied terminal output. Only documentation/data/analysis scripts
  were changed for this release; the final archive was not rebuilt on a GPU here.

### Standalone diagnostic

From the repository root, to remove PyTorch and Python from the test:

```bash
mkdir -p profiling/output
nvcc -O3 -lineinfo -arch=sm_120 profiling/standalone.cu \
  -o profiling/output/standalone
/usr/local/cuda-13.0/bin/nsys profile --trace=cuda --sample=none \
  --cpuctxsw=none --stats=true --force-overwrite=true \
  -o profiling/output/standalone_systems ./profiling/output/standalone
```

GPU kernel activity in the standalone application but not the Python
application would motivate investigating integration and library loading.
Missing GPU activity in both would motivate investigating the profiling
stack. The new diagnostic has not been run here.
