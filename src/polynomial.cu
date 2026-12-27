#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>

namespace {

template <class T>
__device__ __forceinline__ T polynomial(T x) {
    return x * x + x + T(1);
}

// One element per thread: baseline scheduling, with safe indexing.
template <class T>
__global__ void baseline_kernel(const T* __restrict__ input,
                                T* __restrict__ output, int64_t n) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) output[i] = polynomial(input[i]);
}

// Grid-stride scalar implementation; cap configured by the host.
template <class T>
__global__ void scalar_kernel(const T* __restrict__ input,
                              T* __restrict__ output, int64_t n) {
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        output[i] = polynomial(input[i]);
    }
}

// Four floats per vector instruction when both pointers are aligned.
// Handle any remaining 0–3 elements in the same launch.
__global__ void vector4_kernel(const float* __restrict__ input,
                               float* __restrict__ output, int64_t n) {
    const int64_t tid = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    const int64_t vectors = n / 4;
    const auto* in4 = reinterpret_cast<const float4*>(input);
    auto* out4 = reinterpret_cast<float4*>(output);
    for (int64_t i = tid; i < vectors; i += stride) {
        const float4 v = in4[i];
        out4[i] = make_float4(polynomial(v.x), polynomial(v.y),
                             polynomial(v.z), polynomial(v.w));
    }
    for (int64_t i = vectors * 4 + tid; i < n; i += stride)
        output[i] = polynomial(input[i]);
}

torch::Tensor forward(torch::Tensor x, int variant, int threads,
                      int blocks_per_sm) {
    TORCH_CHECK(x.is_cuda(), "Expected a CUDA tensor");
    TORCH_CHECK(x.is_contiguous(), "Expected a contiguous tensor");
    TORCH_CHECK(x.scalar_type() == at::kFloat || x.scalar_type() == at::kDouble,
                "Expected float32 or float64");
    TORCH_CHECK(variant >= 0 && variant <= 2, "Unknown variant");
    TORCH_CHECK(threads >= 32 && threads <= 1024 && threads % 32 == 0,
                "threads must be a multiple of 32 in [32, 1024]");
    TORCH_CHECK(blocks_per_sm >= 0 && blocks_per_sm <= 1024,
                "blocks_per_sm must be in [0, 1024]");
    TORCH_CHECK(variant != 2 || x.scalar_type() == at::kFloat,
                "vector4 supports float32 only");

    const c10::cuda::CUDAGuard guard(x.device());
    auto y = torch::empty_like(x);
    const int64_t n = x.numel();
    if (n == 0) return y;

    const auto* props = at::cuda::getCurrentDeviceProperties();
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    TORCH_CHECK(threads <= props->maxThreadsPerBlock,
                "Block size exceeds device limit");

    // A sliced tensor can be contiguous yet have an unaligned data pointer.
    const bool vectorized = variant == 2 &&
        reinterpret_cast<std::uintptr_t>(x.data_ptr<float>()) % alignof(float4) == 0 &&
        reinterpret_cast<std::uintptr_t>(y.data_ptr<float>()) % alignof(float4) == 0;
    const int64_t work = vectorized ? n / 4 + (n % 4 != 0) : n;
    int64_t blocks = (work - 1) / threads + 1;
    if (variant != 0 && blocks_per_sm > 0) {
        blocks = std::min<int64_t>(blocks,
                    int64_t(props->multiProcessorCount) * blocks_per_sm);
    }
    if (variant == 0) {
        TORCH_CHECK(blocks <= props->maxGridSize[0], "Baseline grid too large");
    } else {
        blocks = std::min<int64_t>(blocks, props->maxGridSize[0]);
    }

    const auto grid = static_cast<unsigned int>(blocks);
    if (vectorized) {
        vector4_kernel<<<grid, threads, 0, stream>>>(
            x.data_ptr<float>(), y.data_ptr<float>(), n);
    } else {
        AT_DISPATCH_FLOATING_TYPES(x.scalar_type(), "polynomial_forward", [&] {
            if (variant == 0) {
                baseline_kernel<scalar_t><<<grid, threads, 0, stream>>>(
                    x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
            } else {
                scalar_kernel<scalar_t><<<grid, threads, 0, stream>>>(
                    x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), n);
            }
        });
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &forward, pybind11::arg("x"), pybind11::arg("variant"),
          pybind11::arg("threads") = 256, pybind11::arg("blocks_per_sm") = 32,
          "Polynomial activation forward (CUDA)");
}
