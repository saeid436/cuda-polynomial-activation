#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${NSYS:=nsys}"
: "${PYTHON:=python3}"
variant="${1:-scalar}"
threads="${2:-64}"
cap="${3:-32}"
mkdir -p profiling/output
"$NSYS" profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --stats=true --force-overwrite=true \
    -o "profiling/output/systems_${variant}_t${threads}_b${cap}" \
    "$PYTHON" -m benchmarks.profile_one --variant "$variant" \
    --threads "$threads" --blocks-per-sm "$cap" --iterations 20
