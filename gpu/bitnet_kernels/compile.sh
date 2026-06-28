#!/bin/bash
# Security-hardened CUDA compilation script
set -euo pipefail

# Validate required environment
if [ ! -f "bitnet_kernels.cu" ]; then
    echo "ERROR: bitnet_kernels.cu not found" >&2
    exit 1
fi

# Security: Validate CUDA toolchain
if [ -z "${CUDA_HOME:-}" ]; then
    echo "WARNING: CUDA_HOME not set, using system CUDA" >&2
else
    if [ ! -d "${CUDA_HOME}" ]; then
        echo "ERROR: CUDA_HOME directory does not exist: ${CUDA_HOME}" >&2
        exit 1
    fi
fi

# Security: Quote all variables and use explicit paths
nvcc -std=c++17 \
    -Xcudafe --diag_suppress=177 \
    --compiler-options -fPIC \
    -lineinfo \
    --shared \
    "bitnet_kernels.cu" \
    -lcuda \
    -gencode=arch=compute_80,code=compute_80 \
    -o "libbitnet.so"

echo "Build completed successfully"
