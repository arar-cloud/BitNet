#!/usr/bin/env python3
"""Preset kernels module with secure configuration loading."""

from pathlib import Path
from .config_validator import load_kernel_config_safe, ConfigValidationError

def get_kernel_config(kernel_name, config_type='tl1'):
    """
    Load kernel configuration with validation.
    
    Args:
        kernel_name: Name of kernel (e.g., 'bitnet_b1_58-3B')
        config_type: Config type ('tl1' or 'tl2')
        
    Returns:
        Dict of validated kernel parameters
    """
    if config_type not in ('tl1', 'tl2'):
        raise ValueError(f"Invalid config type: {config_type}")
    
    config_path = Path(__file__).parent / kernel_name / f"kernel_config_{config_type}.ini"
    
    try:
        return load_kernel_config_safe(config_path)
    except ConfigValidationError as e:
        raise RuntimeError(f"Failed to load kernel config {kernel_name}: {e}")

__all__ = ['get_kernel_config', 'ConfigValidationError']
