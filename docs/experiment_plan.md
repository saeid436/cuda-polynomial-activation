# Experiment plan and status

| Experiment | Status | Evidence |
|---|---|---|
| Correctness + gradients | Completed | Seven tests passed on author GPU |
| Eager vs baseline vs scalar vs float4, five block sizes | Completed | 16 configs, seven batches each |
| Scalar/vector4 × four block sizes × six grid caps | Completed | 49 configs, seven batches each |
| Default compiled + Triton vs CUDA | Completed | 11 configs, seven batches each |
| NCU: grid cap and vectorization at matched block sizes | Completed | Six 39-pass reports |
| FP32 size sweep beyond L2 | Future | Script available; no data yet |
| FP64 scalar benchmark | Future | Tested correctness; performance not measured |
| Tuned Triton/Inductor + kernel-only profile | Future | Compare tuning budget and launch overhead |
| Fused backward and training integration | Future | Reference backward already tested |

## Follow-up commands (not yet measured)

```bash
python -m benchmarks.benchmark --sizes 1000 10000 100000 1000000 10000000 \
    --threads 64 256 --blocks-per-sm 32 --iterations 200 --repeats 7

python -m benchmarks.benchmark --dtype float64 --variants eager baseline scalar \
    --sizes 1000000 --threads 64 256 --iterations 200
```

10M FP32 input plus output totals 80 MB, greater than the 32 MiB L2.
Consider larger sizes only within available VRAM and adjust iteration count.
For compiler comparisons, tune each implementation under a comparable
search budget and use separate profiling to distinguish kernel performance
from submission overhead. Record independent runs and GPU clocks/power
where available.

## Controls

Use the same input, dtype, power mode, and timing harness; validate each
case before timing. Retain repeats, environment metadata and rejected
hypotheses. Run unprofiled for benchmark latency, and profile selected
kernels separately. Never compare profiler replay timings to normal
benchmark medians. Reproduce best configurations on a fresh run.
