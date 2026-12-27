"""A small NVTX-labelled workload; deliberately not a timing benchmark."""
import argparse
import torch
from benchmarks.common import Case, make_function, validate


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variant", choices=["baseline", "scalar", "vector4", "eager",
                                         "compiled", "triton"], default="scalar")
    p.add_argument("--threads", type=int, default=64)
    p.add_argument("--blocks-per-sm", type=int, default=32)
    p.add_argument("--size", type=int, default=1_000_000)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iterations", type=int, default=5)
    a = p.parse_args()
    if a.size < 1 or a.warmup < 0 or a.iterations < 1:
        p.error("invalid size or iteration count")
    torch.manual_seed(0)
    x = torch.randn(a.size, device="cuda", dtype=torch.float32)
    fn = make_function(Case(a.variant, a.threads, a.blocks_per_sm))
    # One validation call before warm-up; NCU script skips both.
    validate(fn, x, x * x + x + 1)
    for _ in range(a.warmup):
        fn(x)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push(f"{a.variant}/t{a.threads}/b{a.blocks_per_sm}")
    try:
        for _ in range(a.iterations):
            fn(x)
        torch.cuda.synchronize()
    finally:
        torch.cuda.nvtx.range_pop()


if __name__ == "__main__":
    main()
