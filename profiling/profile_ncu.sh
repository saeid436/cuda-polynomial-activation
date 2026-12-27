#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NCU:=ncu}"
: "${PYTHON:=python3}"
variant="${1:-scalar}"
threads="${2:-64}"
cap="${3:-32}"
size="${4:-1000000}"
case "$variant" in
  baseline) kernel=baseline_kernel ;;
  scalar) kernel=scalar_kernel ;;
  vector4) kernel=vector4_kernel ;;
  *) echo "Choose baseline, scalar or vector4" >&2; exit 2 ;;
esac
mkdir -p profiling/output
report="profiling/output/${variant}_t${threads}_b${cap}_n${size}"
# One validation + three warm-up calls precede the measured kernel.
"$NCU" --set full --kernel-name "regex:${kernel}" --launch-skip 4 \
    --launch-count 1 --force-overwrite -o "$report" \
    "$PYTHON" -m benchmarks.profile_one --variant "$variant" --threads "$threads" \
    --blocks-per-sm "$cap" --size "$size" --warmup 3 --iterations 1
"$NCU" --import "$report.ncu-rep" --page details > "$report.txt"
"$NCU" --import "$report.ncu-rep" --page raw --csv > "$report.csv"
