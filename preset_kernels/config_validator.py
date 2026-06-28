#!/usr/bin/env python3
"""Kernel configuration validator with schema enforcement and bounds checking."""

import configparser
import os
from pathlib import Path

# Schema constraints for kernel configurations
KERNEL_CONFIG_SCHEMA = {
    'm': {'type': 'int', 'min': 1, 'max': 65536, 'description': 'Matrix dimension m'},
    'k': {'type': 'int', 'min': 1, 'max': 65536, 'description': 'Matrix dimension k'},
    'bm': {'type': 'int', 'min': 1, 'max': 512, 'description': 'Block size m'},
    'bk': {'type': 'int', 'min': 1, 'max': 512, 'description': 'Block size k'},
    'bmm': {'type': 'int', 'min': 1, 'max': 256, 'description': 'Block size mm'},
}

class ConfigValidationError(Exception):
    """Raised when kernel config validation fails."""
    pass

def validate_kernel_config(config_path):
    """
    Validate kernel configuration file against schema.
    
    Args:
        config_path: Path to kernel_config_*.ini file
        
    Returns:
        ConfigParser object if valid
        
    Raises:
        ConfigValidationError: If validation fails
    """
    if not isinstance(config_path, (str, Path)):
        raise ConfigValidationError(f"Invalid config path type: {type(config_path)}")
    
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise ConfigValidationError(f"Config file not found: {config_path}")
    
    if not config_path.is_file():
        raise ConfigValidationError(f"Config path is not a file: {config_path}")
    
    # Validate file size to prevent extremely large configs
    file_size = config_path.stat().st_size
    if file_size > 1024 * 1024:  # 1MB max
        raise ConfigValidationError(f"Config file too large: {file_size} bytes")
    
    config = configparser.ConfigParser()
    try:
        config.read(str(config_path))
    except configparser.Error as e:
        raise ConfigValidationError(f"Failed to parse config file: {e}")
    
    # Validate sections and parameters
    for section in config.sections():
        if not section.startswith('Kernels_'):
            raise ConfigValidationError(f"Invalid section name: {section}")
        
        for param_name in config.options(section):
            if param_name not in KERNEL_CONFIG_SCHEMA:
                raise ConfigValidationError(f"Unknown parameter: {param_name} in section {section}")
            
            schema = KERNEL_CONFIG_SCHEMA[param_name]
            try:
                value = config.getint(section, param_name)
            except ValueError:
                raise ConfigValidationError(
                    f"Parameter {param_name} in section {section} must be integer, "
                    f"got: {config.get(section, param_name)}"
                )
            
            # Check bounds
            if value < schema['min'] or value > schema['max']:
                raise ConfigValidationError(
                    f"Parameter {param_name}={value} out of bounds [{schema['min']}, {schema['max']}] "
                    f"in section {section}"
                )
    
    return config

def load_kernel_config_safe(config_path):
    """
    Load and validate kernel configuration with error handling.
    
    Args:
        config_path: Path to kernel configuration file
        
    Returns:
        Dict mapping section names to parameter dicts
    """
    config = validate_kernel_config(config_path)
    
    result = {}
    for section in config.sections():
        result[section] = {}
        for param_name in config.options(section):
            result[section][param_name] = config.getint(section, param_name)
    
    return result
