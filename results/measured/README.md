# Frozen measured dataset

Three uploaded benchmark runs, recorded on the author's RTX 5060 Laptop GPU.
The UTC timestamps in the source directory names correspond to December 26,
2026 in Vancouver.

| Directory | Original timestamp | Configurations | Repeat batches |
|---|---|---:|---:|
| 01_block_size | 20261227T002725078241Z | 16 | 112 |
| 02_grid_cap | 20261227T003051729697Z | 49 | 343 |
| 03_framework_comparison | 20261227T003527295617Z | 11 | 77 |

Each folder contains original metadata.json, samples.csv and summary.csv.
The metadata's git_revision was recorded in the author's existing workspace
and is not necessarily a standalone repository commit. The tested kernel,
harness and test source are unchanged from the supplied project.

repeat_statistics.csv is generated from samples.csv and checks that the
reported medians and ranges match the raw repeated batches. Each sample is
the average of 1,000 invocations; the sample size for between-batch variation
is seven, not 7,000.

profiles/metrics.csv is a curated wide table of selected counters.
profiles/counters.csv preserves the original metric names, values and units.
profiles/details/ retains the human-readable Nsight Compute details, with
process/host headers removed. Six reports were captured over 39 passes
each. Raw wide CSV exports and binary reports are intentionally excluded
from the public package. The metric extraction script can recreate these
tables from the private raw CSVs.

validation.txt contains the supplied correctness-test terminal output.
The earlier experimental history is kept separately in results/historical/.
