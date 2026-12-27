from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="cuda-polynomial-activation",
    version="0.1.0",
    description="Experimental CUDA polynomial activation kernels for PyTorch",
    python_requires=">=3.10",
    packages=["polyact"],
    ext_modules=[
        CUDAExtension(
            "polyact._cuda",
            ["src/polynomial.cu"],
            extra_compile_args={"cxx": ["-O3"], "nvcc": ["-O3", "-lineinfo"]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
