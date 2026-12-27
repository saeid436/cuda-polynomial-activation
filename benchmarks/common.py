"""Shared configuration and timing helpers."""
from dataclasses import dataclass
from functools import partial
import statistics
import time
import torch
from polyact import eager, cuda_forward


@dataclass(frozen=True)
class Case:
    variant: str
    threads: int = 0
    blocks_per_sm: int = 0

    @property
    def name(self):
        if self.variant == "baseline":
            return f"baseline-t{self.threads}"
        if self.variant in ("scalar", "vector4"):
            return f"{self.variant}-t{self.threads}-b{self.blocks_per_sm}"
        return self.variant


def make_function(case):
    if case.variant == "eager":
        return eager
    if case.variant == "compiled":
        return torch.compile(eager, fullgraph=True)
    if case.variant == "triton":
        from polyact.triton_impl import triton_forward
        return triton_forward
    return partial(cuda_forward, variant=case.variant,
                   threads=case.threads, blocks_per_sm=case.blocks_per_sm)


def validate(fn, x, reference):
    actual = fn(x)
    rtol, atol = (1e-5, 1e-6) if x.dtype == torch.float32 else (1e-12, 1e-12)
    torch.testing.assert_close(actual, reference, rtol=rtol, atol=atol)
    return (actual - reference).abs().max().item() if x.numel() else 0.0


def warm_up(fn, x, count):
    for _ in range(count):
        fn(x)
    torch.cuda.synchronize(x.device)


def measure(fn, x, iterations):
    """Amortized batch timing; stream events can include host submission gaps."""
    torch.cuda.synchronize(x.device)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    wall_start = time.perf_counter()
    start.record()
    for _ in range(iterations):
        fn(x)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / iterations, (
        time.perf_counter() - wall_start) * 1e6 / iterations


def median(values):
    return statistics.median(values)
