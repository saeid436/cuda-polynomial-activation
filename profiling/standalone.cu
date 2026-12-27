// Minimal diagnostic for GPU activity tracing without PyTorch or Python.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

__global__ void standalone_polynomial(const float* x, float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = x[i] * x[i] + x[i] + 1.0f;
}

int main() {
    constexpr int n = 1000000;
    constexpr int threads = 256;
    float *x = nullptr, *y = nullptr;
    CUDA_CHECK(cudaMalloc(&x, n * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&y, n * sizeof(float)));
    CUDA_CHECK(cudaMemset(x, 0, n * sizeof(float)));
    for (int i = 0; i < 100; ++i) {
        standalone_polynomial<<<(n + threads - 1) / threads, threads>>>(x, y, n);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    float result = 0;
    CUDA_CHECK(cudaMemcpy(&result, y, sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(x));
    CUDA_CHECK(cudaFree(y));
    std::printf("Expected 1, got %.2f\n", result);
    return result == 1.0f ? EXIT_SUCCESS : EXIT_FAILURE;
}
