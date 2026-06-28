from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import sys
import os

# Security: Validate build environment
if 'CUDA_HOME' not in os.environ:
    print("WARNING: CUDA_HOME environment variable not set. Build may fail on non-standard installations.")

# Security: Define pinned dependency versions to prevent supply-chain attacks
REQUIRED_PACKAGES = [
    'torch>=2.0.0,<3.0.0',  # Pin torch major version
]

def validate_build_environment():
    """Validate build environment before compilation."""
    try:
        import torch
        torch_version = torch.__version__
        print(f"Validated torch version: {torch_version}")
        
        # Verify CUDA availability
        if not torch.cuda.is_available():
            print("WARNING: CUDA not available. GPU kernels may not compile correctly.")
            return False
        return True
    except ImportError as e:
        print(f"ERROR: Failed to import torch: {e}")
        return False

# Validate environment before setup
if not validate_build_environment():
    print("Build environment validation failed.")
    sys.exit(1)

setup(
    name='bitlinear_cpp',
    version='0.1.0',
    ext_modules=[
        CUDAExtension(
            'bitlinear_cuda',
            ['bitnet_kernels.cu'],
            include_dirs=[],
            library_dirs=[],
            extra_compile_args={
                'cxx': ['-std=c++17', '-fPIC'],
                'nvcc': ['-std=c++17', '--diag_suppress=177', '-gencode=arch=compute_80,code=compute_80']
            }
        )
    ],
    install_requires=REQUIRED_PACKAGES,
    cmdclass={
        'build_ext': BuildExtension
    },
    python_requires='>=3.8',
)
