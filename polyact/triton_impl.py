"""Optional FP32 Triton comparison. No import unless explicitly selected."""
import torch
import triton
import triton.language as tl


@triton.jit
def polynomial_triton_kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    v = tl.load(x + i, mask=i < n, other=0.)
    tl.store(y + i, v * v + v + 1., mask=i < n)


def triton_forward(x, block=256):
    if not x.is_cuda or not x.is_contiguous() or x.dtype != torch.float32:
        raise ValueError("Triton requires a contiguous CUDA float32 tensor")
    y = torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(x.device):
            polynomial_triton_kernel[(triton.cdiv(x.numel(), block),)](
                x, y, x.numel(), BLOCK=block)
    return y
