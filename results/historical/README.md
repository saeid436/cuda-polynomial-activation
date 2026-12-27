# Historical measurements

- benchmark.csv: supplied terminal medians plus the early unsynchronized
  wall-clock run (empty event time), and the profiler-instrumented runs.
  Values are microseconds. The unprofiled rows are the headline comparison.
- ncu_metrics.csv: full Nsight Compute details export, one selected scalar
  kernel (64 threads, 832 blocks). Values are profiler metrics, not a timing
  comparison across variants.
- nsys_summary.csv: extracted read-only from three supplied Nsight Systems
  SQLite exports. Zero GPU records means missing trace data, not no execution.

The original benchmark used historical source, not the revised unified
extension and new harness. Raw repeat-level observations were not supplied.
