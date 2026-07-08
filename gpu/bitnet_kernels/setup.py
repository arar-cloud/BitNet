from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import os
from pathlib import Path

def validate_path_safety(path_str):
    """Verify path doesn't contain traversal sequences."""
    path = Path(path_str).resolve()
    script_dir = Path(__file__).parent.resolve()
    
    # Security: Ensure path is within allowed directory
    try:
        path.relative_to(script_dir)
    except ValueError:
        raise ValueError(f"Path traversal detected: {path_str} resolves outside kernel directory")
    
    return path

def validate_build_config():
    """Validate CUDA extension build parameters for security."""
    # Security: Verify source file exists and is safe
    source_file = validate_path_safety('bitnet_kernels.cu')
    if not source_file.exists():
        raise FileNotFoundError(f"Source file not found: {source_file.absolute()}")
    
    # Security: Validate CUDA_HOME environment variable
    cuda_home = os.environ.get('CUDA_HOME', '')
    if cuda_home and not Path(cuda_home).is_dir():
        raise ValueError(f"CUDA_HOME points to invalid directory: {cuda_home}")
    
    # Security: Validate compiler flags don't contain injection patterns
    restricted_patterns = ['$(', '`', ';', '|', '&', '>', '<']
    flags = os.environ.get('CFLAGS', '') + os.environ.get('CXXFLAGS', '')
    for pattern in restricted_patterns:
        if pattern in flags:
            raise ValueError(f"Potentially dangerous pattern '{pattern}' in compiler flags")
    
    return True

# Validate configuration before build
validate_build_config()

setup(
    name='bitlinear_cpp',
    ext_modules=[
        CUDAExtension('bitlinear_cuda', [
            'bitnet_kernels.cu',
        ])
    ],
    cmdclass={
        'build_ext': BuildExtension
    })
