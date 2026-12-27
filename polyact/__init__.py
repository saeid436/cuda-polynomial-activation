"""PyTorch polynomial activation implementations."""
import torch

_VARIANTS = {"baseline": 0, "scalar": 1, "vector4": 2}


def eager(x):
    return x * x + x + 1


def cuda_forward(x, variant="scalar", threads=256, blocks_per_sm=32):
    """Forward-only native extension; use activation() for autograd."""
    from . import _cuda
    if variant not in _VARIANTS:
        raise ValueError(f"Unknown CUDA variant: {variant}")
    return _cuda.forward(x, _VARIANTS[variant], threads, blocks_per_sm)


class _Polynomial(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, variant, threads, blocks_per_sm):
        ctx.save_for_backward(x)
        return cuda_forward(x, variant, threads, blocks_per_sm)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        # Reference backward in PyTorch, not an optimized CUDA backward.
        return grad_output * (2 * x + 1), None, None, None


def activation(x, variant="scalar", threads=256, blocks_per_sm=32):
    """Differentiable CUDA activation; backward uses eager PyTorch."""
    return _Polynomial.apply(x, variant, threads, blocks_per_sm)
