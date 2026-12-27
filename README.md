# CUDA Polynomial Activation for PyTorch

**Saeid Moradi** · CUDA C++ / PyTorch / Triton / GPU performance engineering

A reproducible study of the elementwise activation **f(x) = x² + x + 1**,
from a one-element-per-thread CUDA baseline to grid-stride and vectorized
kernels. The project investigates not just speedup, but why launch
configuration and memory instruction count affect GPU performance.

## Results

On an NVIDIA GeForce RTX 5060 Laptop GPU, the best measured fused CUDA
configuration achieved **10.993 µs** per invocation on one million
FP32 elements, **3.02× faster than PyTorch eager** in the same experiment.
All seven correctness tests passed on the target GPU.

![Framework comparison with individual repeated-batch observations](figures/framework_comparison.png)

| Implementation (best tested configuration in this run) | Median event time (µs) | Observed range (µs) | Median wall time (µs) | Speedup vs eager |
|---|---:|---:|---:|---:|
| PyTorch eager | 33.204 | 30.176–38.871 | 34.616 | 1.00× |
| PyTorch compiled (fullgraph) | 44.502 | 39.041–67.385 | 46.286 | 0.75× |
| Triton, block 256 | 22.839 | 21.416–58.407 | 23.821 | 1.45× |
| CUDA scalar, 64 threads, cap 32 | 11.352 | 10.710–16.390 | 11.862 | 2.92× |
| **CUDA float4, 64 threads, cap 32** | **10.993** | 10.753–17.213 | **11.522** | **3.02×** |

Source: [framework comparison](results/measured/03_framework_comparison/summary.csv)
and [raw samples](results/measured/03_framework_comparison/samples.csv).
The points in the figure are seven batch-average observations, not individual
kernel timings. The compiler and Triton comparisons use the supplied
default implementations, not an exhaustive tuning search. These results
do not imply CUDA is generally faster than Triton or torch.compile.

### Launch configuration matters

The controlled block-size sweep compared one-element-per-thread,
grid-stride and vectorized kernels under the same harness. Vectorization
was especially beneficial at 1024 threads/block (24.665 → 11.354 µs,
2.17×), while at 128 threads the best times were nearly identical.

![Measured block sizes with min–max ranges](figures/block_size_sweep.png)

The grid-cap sweep tested four block sizes and six caps, including an
uncapped grid. At 64 threads, limiting the scalar grid from 15,625 to
832 blocks improved event time from 24.982 to 11.261 µs (2.22×).
The best scalar and vectorized configurations were close; neither is
a universal winner.

![Scalar and vectorized grid cap sweeps](figures/grid_cap_sweep.png)

See [block-size data](results/measured/01_block_size/summary.csv),
[grid-cap data](results/measured/02_grid_cap/summary.csv), and
[repeat statistics](results/measured/repeat_statistics.csv).
The complete measured dataset contains 76 configurations and 532
timed batches across three experiments.

## Hardware-level findings

Six selected kernel launches were collected using Nsight Compute
(39 passes per launch). These timings are separate from unprofiled
benchmark medians.

![Kernel duration and executed warp instructions](figures/ncu_comparison.png)

| Controlled comparison | Profiled duration (µs) | Executed warp instructions | Key observation |
|---|---:|---:|---|
| Scalar 64, uncapped → cap 32 | 55.008 → 19.872 | 2,406,250 → 382,022 | 84.1% fewer warp instructions |
| Scalar → float4, 128 threads, cap 32 | 19.232 → 18.272 | 500,166 → 419,030 | Similar latency; fewer global memory instructions |
| Scalar → float4, 1024 threads, cap 32 | 67.648 → 27.424 | 2,100,934 → 805,658 | 61.7% fewer warp instructions; fewer grid blocks |

**Vectorization reduces memory instruction count, not the data volume.**
Both scalar and float4 variants accessed 125,000 load sectors and 125,000
store sectors, with 32 useful bytes per sector. Each executed global load
and store instruction count fell from 31,250 to 7,813 (approximately 75%).
The raw counters corroborate fully utilized sectors for this aligned workload.

Capping the scalar grid also increased achieved occupancy from
57.18% to 77.85% and DRAM utilization from 25.33% to 70.35%.
Although long-scoreboard stall share increased, duration dropped:
stall percentages are not standalone performance objectives.

For detailed interpretation—including register pressure, scheduler metrics,
cache behavior and measurement limits—see the
[performance analysis](docs/performance_analysis.md),
[profile summary](results/measured/profiles/metrics.csv) and
[exact selected counters](results/measured/profiles/counters.csv).

## Implementation

| Variant | Strategy |
|---|---|
| Eager | PyTorch multiply and add operations |
| Baseline CUDA | One element per thread; full grid |
| Scalar CUDA | Grid-stride loop with configurable cap |
| Vectorized CUDA | Aligned FP32 float4 loads/stores, scalar tail/fallback |
| PyTorch compiled | torch.compile of the eager expression (fullgraph) |
| Triton | Masked FP32 elementwise kernel, fixed block size 256 |

The native variants use identical compiler optimization flags and launch
on the current PyTorch stream. They validate tensor dtype, device and
contiguity, handle empty tensors, and check kernel-launch errors.
Scalar CUDA supports FP32/FP64; vectorized CUDA supports FP32, with an
alignment-aware scalar fallback. The Python autograd wrapper computes
the analytic derivative f′(x) = 2x + 1 using PyTorch operations.
The benchmark measures forward inference, not optimized backward.

### Why fuse the expression?

Eager execution typically materializes intermediate tensors across three
operations. The fused CUDA kernel computes the polynomial in registers
and performs one useful input read and output write. The minimum useful
FP32 traffic is 8 MB for one million elements, compared with 28 MB of
logical eager operation traffic (8 + 12 + 8 MB). These are algorithmic
estimates, not measured DRAM bytes.

## Experimental environment

| Component | Measured environment |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU; 8 GB class |
| Compute capability / SM count | 12.0 (Blackwell) / 26 |
| Max resident threads / blocks per SM | 1,536 / 24 |
| L2 cache (reported by profiler) | 32 MiB |
| CUDA Toolkit / PyTorch CUDA build | 12.8.93 / 12.8 |
| PyTorch / Python | 2.11.0+cu128 / 3.12.3 |
| OS | Ubuntu under WSL2, Linux 6.18.58.1 |
| NVIDIA driver | 581.34 |
| Nsight Compute | 2025.3.1.0 |
| Nsight Systems (historical) | 2024.6.2 and 2025.3.2 |

## Build and test

Use Linux or WSL2 with a CUDA-enabled PyTorch environment, a matching
CUDA Toolkit and compatible C++ compiler. Install the PyTorch build
for your machine before building this extension.

```bash
python -m pip install -r requirements.txt
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
# Adjust this value for a different GPU architecture.
export TORCH_CUDA_ARCH_LIST="12.0"

python -c "import torch; print(torch.__version__, torch.version.cuda)"
nvcc --version
python setup.py build_ext --inplace
python -m unittest discover -s tests -v
```

Alternative installation: python -m pip install --no-build-isolation -v .
Rebuild after changing CUDA source. Do not commit compiled extensions.

### Python API

```python
import torch
from polyact import activation, eager

x = torch.randn(1_000_000, device="cuda", requires_grad=True)
y = activation(x, variant="vector4", threads=64, blocks_per_sm=32)
torch.testing.assert_close(y, eager(x), rtol=1e-5, atol=1e-6)
y.sum().backward()
```

The seven GPU tests passed in the supplied local run, including
gradient checks, CUDA streams, invalid inputs, alignment fallback,
launch settings, varied tensor shapes and dtypes.
[Validation record](results/measured/validation.txt).

## Reproduce the measurements

All three measured experiments used seed 0, 100 warm-up calls,
1,000 invocations per batch and seven shuffled-order repetitions per
configuration. Run without a profiler, with a consistent power mode
and minimal competing GPU work.

```bash
# Experiment 1: block-size sweep (16 cases)
python -m benchmarks.benchmark --sizes 1000000 \
  --threads 64 128 256 512 1024 --blocks-per-sm 32 \
  --iterations 1000 --repeats 7

# Experiment 2: grid-cap sweep (49 cases)
python -m benchmarks.benchmark --variants eager scalar vector4 \
  --sizes 1000000 --threads 64 128 256 512 \
  --blocks-per-sm 0 6 12 24 32 48 --iterations 1000 --repeats 7

# Experiment 3: compiler comparison (11 cases)
# Triton must be installed and compatible with your PyTorch environment.
python -m benchmarks.benchmark --variants eager scalar vector4 compiled triton \
  --sizes 1000000 --threads 64 128 256 512 --blocks-per-sm 32 \
  --iterations 1000 --repeats 7
```

Each new run saves environment metadata, individual samples and a
summary CSV under results/runs/. Frozen measured runs are stored separately
in results/measured/ so they remain tracked by Git.

```bash
# Recompute figures and repeat statistics from the recorded dataset.
# No GPU is required for this command.
python -m benchmarks.analyze_results

# Visualization for new run:
RUN_DIR=$(ls -dt results/runs/*/ | head -n 1)
python -m benchmarks.plot_results --input "${RUN_DIR}summary.csv" \
  --output "${RUN_DIR}figures"
```

### Measurement definitions

- **Event time:** duration between CUDA events across a batch, divided
  by invocation count; can include CPU submission gaps.
- **Wall time:** synchronized elapsed host time per invocation.
- **Speedup:** ratio of medians within the same run.
- **Effective bandwidth:** useful input + output bytes divided by event
  time in decimal GB/s; not measured physical DRAM throughput.
- **Numerical error:** maximum absolute difference against eager;
  validation tolerance rtol 1e-5, atol 1e-6 (FP32).
- Error bars in the block-size plot show observed min–max, not confidence
  intervals. No form of statistical significance is claimed.

### Reproduce hardware profiles

```bash
bash profiling/profile_ncu.sh scalar 64 0
bash profiling/profile_ncu.sh scalar 64 32
bash profiling/profile_ncu.sh scalar 128 32
bash profiling/profile_ncu.sh vector4 128 32
bash profiling/profile_ncu.sh scalar 1024 32
bash profiling/profile_ncu.sh vector4 1024 32
```

The script saves a report, a details text export and raw counters.
To extract curated metrics from the raw CSVs:

```bash
python profiling/export_ncu_metrics.py profiling/output/*.csv \
  --output profiling/output/selected/metrics.csv
```

The grid cap is a limit on total grid blocks (SM count × cap),
not the number of simultaneously resident blocks. Zero is uncapped.
Do not use profiler-instrumented end-to-end times as normal benchmark
results. The historical Nsight Systems experiment captured CPU CUDA API
activity but no GPU events; [see the trace audit](docs/performance_analysis.md).

## Scope and next steps

The configured kernels were evaluated on one GPU and one FP32 tensor size.
The results motivate FP64 timing, large-tensor scaling beyond L2,
tuned Triton/Inductor baselines, isolated launch overhead and fused
backward. See [experiment plan](docs/experiment_plan.md). The early
6.25× result used a different, weaker benchmark; it is retained
as historical context, not the main comparison.

## Repository layout

```text
src/                       CUDA kernels + C++ binding
polyact/                   Python API, autograd, Triton
benchmarks/                Timing, CLI, plotting, frozen-data analysis
tests/                     GPU correctness tests
profiling/                 Nsight scripts and metric extraction
results/measured/           Three measured runs + six profile summaries
results/historical/         Earlier benchmark and trace audit
figures/                   Generated result plots
docs/                      Analysis, experiment plan, provenance
```

## References and attribution

This project began as a CUDA course exercise and was developed into
an experimental performance study. Upstream licensing and attribution
must be confirmed before public redistribution; see
[provenance](docs/provenance.md).

- [PyTorch C++ and CUDA extensions](https://pytorch.org/docs/stable/cpp_extension.html)
- [PyTorch custom operators](https://pytorch.org/tutorials/advanced/cpp_custom_ops.html)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)
- [Nsight Systems documentation](https://docs.nvidia.com/nsight-systems/)
