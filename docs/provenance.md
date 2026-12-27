# Data provenance and publication

Historical benchmark and metric CSVs were transcribed from the author's
terminal outputs in the project conversation on December 26, 2026.
The Nsight Systems aggregate CSV was generated from uploaded SQLite
databases, not simulated traces. Raw repeat-level measurements were
not available for those historical runs.

The original CUDA course exercise used a one-element-per-thread kernel
and a small pybind11 extension. The revised code retains that algorithm
as a baseline and incorporates the later grid-stride implementation,
with configurable launch parameters, a new vectorized experiment, an
improved benchmark harness, and test/profiling scripts.

The course handout did not identify an upstream license or definitive source
repository. Before public distribution, confirm the course's attribution and
license requirements and add the appropriate upstream attribution/link if
required. No blanket open-source license is applied here without that
confirmation. A repository without a license does not grant general reuse
rights; choose a license only for material you have the right to license.

The original compiled extension, SQLite databases, and binary profiler
reports are intentionally excluded: compiled artifacts are environment-specific
and traces may include personal paths/system metadata. Aggregates and
reproduction commands are included instead. Store raw reports privately
or review and sanitize them before sharing.

## Final measured dataset

The author subsequently compiled the unified extension on the target GPU,
passed the seven tests, and supplied experimental_results.zip with three
full runs and six Nsight Compute text/CSV exports. The measured dataset is
published here under results/measured/ with original benchmark CSV and
metadata JSON files, recomputed statistics, selected profile metrics and
sanitized text details. The raw wide profile exports are not republished.
The final documentation and figures were regenerated using that data.
No new GPU performance numbers were simulated, and no kernel code or timing
harness was changed for the documentation update.
