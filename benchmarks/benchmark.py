"""Reproducible forward-only comparison with randomized repeat order."""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import subprocess
import torch
from benchmarks.common import Case, make_function, validate, warm_up, measure, median

THREADS = [64, 128, 256, 512, 1024]
VARIANTS = ["eager", "baseline", "scalar", "vector4", "compiled", "triton"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sizes", nargs="+", type=int, default=[1_000_000])
    p.add_argument("--threads", nargs="+", type=int, default=THREADS)
    p.add_argument("--blocks-per-sm", nargs="+", type=int, default=[32],
                   help="Grid cap, not resident blocks; 0 disables cap")
    p.add_argument("--variants", nargs="+", choices=VARIANTS,
                   default=["eager", "baseline", "scalar", "vector4"])
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--output", type=Path, default=Path("results/runs"))
    a = p.parse_args()
    if min(a.sizes) < 1 or min(a.iterations, a.repeats, a.warmup) < 1:
        p.error("sizes, iterations, repeats and warmup must be positive")
    if any(t < 32 or t > 1024 or t % 32 for t in a.threads):
        p.error("threads must be multiples of 32 between 32 and 1024")
    if any(b < 0 or b > 1024 for b in a.blocks_per_sm):
        p.error("blocks-per-sm must be between 0 and 1024")
    if "eager" not in a.variants:
        p.error("include eager to calculate speedup")
    if a.dtype == "float64" and {"vector4", "triton"} & set(a.variants):
        p.error("vector4 and Triton are float32-only")
    return a


def build_cases(a):
    cases = []
    for v in a.variants:
        if v == "baseline":
            # 1024 recreates original scheduling; matched block sizes isolate grid effects.
            cases += [Case(v, t) for t in sorted(set(a.threads + [1024]))]
        elif v in ("scalar", "vector4"):
            cases += [Case(v, t, b) for t in a.threads for b in a.blocks_per_sm]
        else:
            cases.append(Case(v))
    return list(dict.fromkeys(cases))


def command_output(args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@torch.inference_mode()
def main():
    a = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA-enabled PyTorch and a GPU are required")
    torch.cuda.set_device(a.device)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    dev = torch.device("cuda", a.device)
    dtype = getattr(torch, a.dtype)
    props = torch.cuda.get_device_properties(dev)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = a.output / stamp
    out.mkdir(parents=True, exist_ok=False)
    config = vars(a).copy()
    config["output"] = str(config["output"])
    meta = {
        "config": config, "gpu": props.name,
        "compute_capability": torch.cuda.get_device_capability(dev),
        "sm_count": props.multi_processor_count, "total_memory_bytes": props.total_memory,
        "torch": torch.__version__, "torch_cuda": torch.version.cuda,
        "platform": platform.platform(), "python": platform.python_version(),
        "nvcc": command_output(["nvcc", "--version"]),
        "driver": command_output(["nvidia-smi", "--query-gpu=driver_version",
                                  "--format=csv,noheader"]),
        "git_revision": command_output(["git", "rev-parse", "HEAD"]),
        "timing": "unprofiled expected; batched stream events and synchronized wall time",
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    cases = build_cases(a)
    funcs = {c: make_function(c) for c in cases}
    raw, summary = [], []
    for n in a.sizes:
        x = torch.randn(n, device=dev, dtype=dtype)
        reference = funcs[Case("eager")](x)
        errors = {c: validate(fn, x, reference) for c, fn in funcs.items()}
        del reference
        for fn in funcs.values():
            warm_up(fn, x, a.warmup)
        samples = {c: [] for c in cases}
        for rep in range(a.repeats):
            order = cases.copy()
            rng.shuffle(order)
            for pos, c in enumerate(order):
                gpu, wall = measure(funcs[c], x, a.iterations)
                samples[c].append((gpu, wall))
                raw.append({"elements": n, "dtype": a.dtype, "name": c.name,
                            **asdict(c), "repeat": rep, "order": pos,
                            "event_us": gpu, "wall_us": wall})
        base = median([v[0] for v in samples[Case("eager")]])
        for c, times in samples.items():
            gpu = median([v[0] for v in times])
            wall = median([v[1] for v in times])
            # Same minimum useful bytes for all implementations, not actual DRAM traffic.
            bw = 2 * n * x.element_size() / (gpu * 1000)
            row = {"elements": n, "dtype": a.dtype, "name": c.name, **asdict(c),
                   "event_us": gpu, "wall_us": wall,
                   "min_event_us": min(v[0] for v in times),
                   "max_event_us": max(v[0] for v in times),
                   "speedup_vs_eager": base / gpu,
                   "effective_gbps": bw, "max_abs_error": errors[c]}
            summary.append(row)
            print(f"{n:>10,} {c.name:<28} {gpu:>9.3f} us  "
                  f"{base/gpu:>6.2f}x  {bw:>8.2f} GB/s")
        del x
        write_csv(out / "samples.csv", raw)
        write_csv(out / "summary.csv", summary)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
