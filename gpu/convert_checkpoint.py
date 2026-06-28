import json
import os
import re
import sys
import logging
from pathlib import Path
from typing import Optional
from dataclasses import dataclass
import hashlib
import torch
from einops import rearrange
from safetensors.torch import save_file
import model
from pack_weight import convert_weight_int8_to_int2

def safe_path_join(base_dir, *path_parts):
    """Safely join paths and prevent directory traversal."""
    base = Path(base_dir).resolve()
    target = base.joinpath(*path_parts).resolve()

    try:
        target.relative_to(base)
    except ValueError:
        raise ValueError(f"Path traversal detected: {path_parts} resolves outside {base}")

    return target

# Security: Setup audit logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.FileHandler('checkpoint_audit.log')
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)

def load_checkpoint_safely(checkpoint_path, expected_hash=None):
    """Load checkpoint with validation and access checks."""
    checkpoint_path = Path(checkpoint_path).resolve()

    # Security: Verify file exists and is readable
    if not checkpoint_path.exists():
        logger.error(f"Checkpoint file not found: {checkpoint_path}")
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if not checkpoint_path.is_file():
        logger.error(f"Checkpoint path is not a file: {checkpoint_path}")
        raise ValueError(f"Path is not a file: {checkpoint_path}")

    # Security: Check file permissions (should not be world-writable)
    file_stat = checkpoint_path.stat()
    if file_stat.st_mode & 0o002:
        logger.warning(f"Checkpoint file is world-writable: {checkpoint_path}")

    # Security: Verify hash if provided
    if expected_hash:
        verify_checkpoint_hash(str(checkpoint_path), expected_hash)

    logger.info(f"Loading checkpoint: {checkpoint_path}")

    # Security: Use weights_only=True to prevent arbitrary code execution in torch.load
    try:
        checkpoint = torch.load(checkpoint_path, weights_only=True)
        logger.info("Checkpoint loaded successfully with weights_only=True")
        return checkpoint
    except Exception as e:
        logger.error(f"Failed to load checkpoint: {e}")
        raise

def verify_checkpoint_hash(checkpoint_path, expected_hash=None):
    """Verify checkpoint file integrity using SHA256."""
    sha256_hash = hashlib.sha256()
    try:
        with open(checkpoint_path, 'rb') as f:
            for byte_block in iter(lambda: f.read(4096), b""):
                sha256_hash.update(byte_block)
    except (IOError, OSError) as e:
        logger.error(f"Failed to read checkpoint for hashing: {e}")
        raise

    computed_hash = sha256_hash.hexdigest()
    if expected_hash and computed_hash != expected_hash:
        logger.error(f"Checkpoint hash mismatch. Expected: {expected_hash}, Got: {computed_hash}")
        raise ValueError("Checkpoint integrity check failed")

    logger.info(f"Checkpoint hash verified: {computed_hash}")
    return computed_hash

def check_checkpoint_access():
    """Check if current process has authorization to access checkpoints."""
    # In multi-tenant deployments, implement actual access control
    # For now, log the operation for audit trail
    uid = os.getuid() if hasattr(os, 'getuid') else 'unknown'
    logger.info(f"Checkpoint access requested by UID {uid}")
    return True

# Security: Safe checkpoint loading
def load_checkpoint_safely(checkpoint_path: str, max_file_size_gb: int = 10) -> dict:
    """Load checkpoint with integrity validation and size limits."""
    path = Path(checkpoint_path).resolve()

    # Prevent directory traversal attacks
    if '..' in str(checkpoint_path) or not checkpoint_path.startswith(os.path.expanduser('~')):
        raise ValueError(f"Invalid checkpoint path: {checkpoint_path}")

    # Verify file exists and is readable
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Enforce file size limit
    file_size_gb = path.stat().st_size / (1024**3)
    if file_size_gb > max_file_size_gb:
        raise ValueError(f"Checkpoint exceeds size limit: {file_size_gb:.2f}GB > {max_file_size_gb}GB")

    # Load with weights_only to prevent code execution
    try:
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
    except Exception as e:
        raise RuntimeError(f"Failed to load checkpoint safely: {e}")

    return checkpoint

def validate_checkpoint_path(path: str, allow_absolute: bool = False) -> str:
    """Validate checkpoint path to prevent directory traversal attacks."""
    if not path:
        raise ValueError("Checkpoint path cannot be empty")

    # Reject explicit traversal patterns
    if '..' in path or path.startswith('/'):
        raise ValueError(f"Invalid checkpoint path: {path}")

    # Resolve to absolute path
    abs_path = Path(path).resolve()
    base_path = Path.cwd().resolve()

    # Verify path is within current directory
    if not str(abs_path).startswith(str(base_path)):
        raise ValueError(f"Checkpoint path traversal detected: {path}")

    return str(path)

@torch.inference_mode()
def convert_ts_checkpoint(
    *,
    input_path: str = "",
) -> None:
    # Security: Check access and log operation
    if not check_checkpoint_access():
        logger.warning(f"Checkpoint access denied for path: {input_path}")
        raise PermissionError("Not authorized to access checkpoints")

    # Security: Validate input path
    input_path = validate_checkpoint_path(input_path)
    logger.info(f"Loading checkpoint from: {input_path}")

    config = model.ModelArgs()
    print(f"Model config {config.__dict__}")
    logger.debug(f"Model config: {config.__dict__}")

    def quant_weight_int8(weight):
        s = 1.0 / weight.abs().mean().clamp_(min=1e-5)
        new_weight = (weight * s).round().clamp(-1, 1).to(torch.int8)
        new_scale = (1.0 / s).to(torch.bfloat16)
        return new_weight, new_scale.reshape(1)

    def quant_weight_fp16(weight):
        s = 1.0 / weight.abs().mean().clamp_(min=1e-5)
        new_weight = (weight * s).round().clamp(-1, 1) / s
        return new_weight

    def convert_int8_to_int2(weight):
        return convert_weight_int8_to_int2(weight)

    merged_result = torch.load(input_path, map_location="cpu", mmap=True, weights_only=True)
    int2_result = {}
    fp16_result = {}
    zero = torch.zeros(1).to(torch.bfloat16)
    for key, value in merged_result.items():
        if 'wqkv' in key:
            wq = value[:config.dim]
            wk = value[config.dim:config.dim // config.n_heads * config.n_kv_heads + config.dim]
            wv = value[config.dim // config.n_heads * config.n_kv_heads + config.dim:]
            wq_weight, wa_scale = quant_weight_int8(wq)
            wk_weight, wb_scale = quant_weight_int8(wk)
            wv_weight, wc_scale = quant_weight_int8(wv)
            wqkv_weight = torch.cat([wq_weight, wk_weight, wv_weight], dim=0)
            wqkv_scale = torch.cat([wa_scale, wb_scale, wc_scale, zero], dim=0)
            int2_result[key] = convert_int8_to_int2(wqkv_weight)
            int2_result[key.replace('weight', 'weight_scale')] = wqkv_scale

            wq_weight = quant_weight_fp16(wq)
            wk_weight = quant_weight_fp16(wk)
            wv_weight = quant_weight_fp16(wv)
            wqkv_weight = torch.cat([wq_weight, wk_weight, wv_weight], dim=0)
            fp16_result[key] = wqkv_weight
        elif 'w13' in key:
            w1 = value[:config.ffn_dim]
            w3 = value[config.ffn_dim:]
            w1_weight, w1_scale = quant_weight_int8(w1)
            w3_weight, w3_scale = quant_weight_int8(w3)
            w13_weight = torch.cat([w1_weight, w3_weight], dim=0)
            w13_scale = torch.cat([w1_scale, w3_scale, zero, zero], dim=0)
            int2_result[key] = convert_int8_to_int2(w13_weight)
            int2_result[key.replace('weight', 'weight_scale')] = w13_scale

            w1_weight = quant_weight_fp16(w1)
            w3_weight = quant_weight_fp16(w3)
            w13_weight = torch.cat([w1_weight, w3_weight], dim=0)
            fp16_result[key] = w13_weight
        elif 'w2' in key or 'wo' in key:
            weight, scale = quant_weight_int8(value)
            scale = torch.cat([scale, zero, zero, zero], dim=0)
            int2_result[key] = convert_int8_to_int2(weight)
            int2_result[key.replace('weight', 'weight_scale')] = scale

            weight = quant_weight_fp16(value)
            fp16_result[key] = weight
        else:
            int2_result[key] = value.clone()
            fp16_result[key] = value.clone()

    output_dir = os.path.dirname(input_path)
    print(f"Saving checkpoint to {output_dir}/model_state_int2.pt")
    torch.save(int2_result, f"{output_dir}/model_state_int2.pt")

    print(f"Saving checkpoint to {output_dir}/model_state_fp16.pt")
    torch.save(fp16_result, f"{output_dir}/model_state_fp16.pt")

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Convert TorchScale checkpoint.')
    parser.add_argument('--input', type=str)

    args = parser.parse_args()
    convert_ts_checkpoint(
        input_path=args.input,
    )
