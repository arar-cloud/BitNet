#!/usr/bin/env python3
"""Safe conversion helper utilities for BitNet model conversion."""

import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional
import shlex

logger = logging.getLogger(__name__)

# Constants for safe string operations
MAX_PATH_LENGTH = 4096
MAX_STRING_LENGTH = 65536
ALLOWED_EXTENSIONS = {'.bin', '.pt', '.pth', '.gguf', '.safetensors', '.json', '.txt'}

def safe_path_join(*path_parts) -> Path:
    """
    Safely join path components with traversal prevention.
    
    Args:
        *path_parts: Path components to join
        
    Returns:
        Resolved Path object
        
    Raises:
        ValueError: If resulting path attempts traversal or is invalid
    """
    if len(path_parts) == 0:
        raise ValueError("No path components provided")
    
    # Validate each component
    for i, part in enumerate(path_parts):
        if not isinstance(part, (str, Path)):
            raise ValueError(f"Path component {i} must be string or Path, got {type(part).__name__}")
        
        part_str = str(part)
        if len(part_str) > MAX_PATH_LENGTH:
            raise ValueError(f"Path component {i} too long: {len(part_str)} bytes")
        
        if '..' in part_str:
            raise ValueError(f"Path component contains traversal: {part_str}")
    
    # Join and resolve
    result = Path(*path_parts).resolve()
    
    # Ensure result is within reasonable bounds
    if len(str(result)) > MAX_PATH_LENGTH:
        raise ValueError(f"Resolved path too long: {len(str(result))} bytes")
    
    return result

def safe_format_string(template: str, **kwargs) -> str:
    """
    Safely format string with named parameters.
    Prevents injection attacks via format string vulnerabilities.
    
    Args:
        template: Format template string (uses {name} syntax)
        **kwargs: Named parameters for template
        
    Returns:
        Formatted string
        
    Raises:
        ValueError: If template or parameters are invalid
    """
    if not isinstance(template, str):
        raise ValueError(f"Template must be string, got {type(template).__name__}")
    
    if len(template) > MAX_STRING_LENGTH:
        raise ValueError(f"Template too long: {len(template)} bytes")
    
    # Validate parameters
    sanitized_kwargs = {}
    for key, value in kwargs.items():
        if not isinstance(key, str):
            raise ValueError(f"Parameter name must be string, got {type(key).__name__}")
        
        # Convert value to string and validate length
        str_value = str(value)
        if len(str_value) > MAX_STRING_LENGTH:
            raise ValueError(f"Parameter {key} value too long: {len(str_value)} bytes")
        
        sanitized_kwargs[key] = str_value
    
    try:
        return template.format(**sanitized_kwargs)
    except (KeyError, ValueError) as e:
        raise ValueError(f"Format string error: {e}")

def validate_file_extension(file_path: str, allowed_extensions: Optional[set] = None) -> bool:
    """
    Validate file extension is in allowed list.
    
    Args:
        file_path: Path to file
        allowed_extensions: Set of allowed extensions (default: ALLOWED_EXTENSIONS)
        
    Returns:
        True if extension is allowed, False otherwise
    """
    if allowed_extensions is None:
        allowed_extensions = ALLOWED_EXTENSIONS
    
    try:
        path = Path(file_path)
        suffix = path.suffix.lower()
        
        if suffix not in allowed_extensions:
            logger.warning(f"File extension not allowed: {suffix}")
            return False
        
        return True
    except Exception as e:
        logger.error(f"Failed to validate file extension: {e}")
        return False

def safe_subprocess_call(command_parts: list) -> int:
    """
    Safely execute subprocess command with proper escaping.
    
    Args:
        command_parts: List of command parts (avoid shell=True)
        
    Returns:
        Return code from subprocess
        
    Raises:
        ValueError: If command is invalid
    """
    if not isinstance(command_parts, list):
        raise ValueError(f"Command must be list, got {type(command_parts).__name__}")
    
    if len(command_parts) == 0:
        raise ValueError("Command list is empty")
    
    # Validate each command part
    for i, part in enumerate(command_parts):
        if not isinstance(part, str):
            raise ValueError(f"Command part {i} must be string, got {type(part).__name__}")
        
        if len(part) > MAX_STRING_LENGTH:
            raise ValueError(f"Command part {i} too long: {len(part)} bytes")
    
    # Import subprocess only when needed
    import subprocess
    
    try:
        # Use list form to avoid shell injection
        result = subprocess.run(command_parts, check=False, shell=False)
        return result.returncode
    except Exception as e:
        logger.error(f"Subprocess execution failed: {e}")
        raise

def build_conversion_params(base_params: Dict[str, Any], **overrides) -> Dict[str, Any]:
    """
    Safely build conversion parameters dict with validation.
    
    Args:
        base_params: Base parameters dictionary
        **overrides: Parameter overrides
        
    Returns:
        Validated parameters dictionary
    """
    if not isinstance(base_params, dict):
        raise ValueError(f"Base params must be dict, got {type(base_params).__name__}")
    
    # Start with copy of base params
    params = dict(base_params)
    
    # Apply overrides with validation
    for key, value in overrides.items():
        if not isinstance(key, str):
            raise ValueError(f"Parameter key must be string, got {type(key).__name__}")
        
        str_value = str(value)
        if len(str_value) > MAX_STRING_LENGTH:
            raise ValueError(f"Parameter {key} value too long: {len(str_value)} bytes")
        
        params[key] = value
    
    return params
