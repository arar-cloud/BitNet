#!/bin/bash
# CUDA kernel compilation script with security hardening
# Prevent command injection by using explicit flags instead of dynamic substitution

set -euo pipefail  # Exit on error, undefined vars, pipe failures

# Define explicit compiler flags (no variable expansion)
CUDA_ARCH="compute_80"
CUDA_CODE="compute_80"
CPP_STANDARD="c++17"
OUTPUT_FILE="libbitnet.so"
INPUT_FILE="bitnet_kernels.cu"

# Validate input file exists
if [ ! -f "$INPUT_FILE" ]; then
    echo "ERROR: Input file not found: $INPUT_FILE" >&2
    exit 1
fi

# Validate CUDA_HOME is set
if [ -z "${CUDA_HOME:-}" ]; then
    echo "WARNING: CUDA_HOME not set, using system CUDA" >&2
    NVCC_PATH="nvcc"
else
    NVCC_PATH="${CUDA_HOME}/bin/nvcc"
fi

# Verify nvcc exists
if ! command -v "$NVCC_PATH" &> /dev/null; then
    echo "ERROR: nvcc compiler not found at $NVCC_PATH" >&2
    exit 1
fi

# Compile with explicit, hardened flags
"$NVCC_PATH" \
    -std="$CPP_STANDARD" \
    -Xcudafe --diag_suppress=177 \
    --compiler-options -fPIC \
    -lineinfo \
    --shared \
    "$INPUT_FILE" \
    -lcuda \
    -gencode="arch=$CUDA_ARCH,code=$CUDA_CODE" \
    -o "$OUTPUT_FILE"

echo "Build completed: $OUTPUT_FILE"
