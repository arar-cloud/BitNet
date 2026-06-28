#!/usr/bin/env python3
"""Audit logging for model conversion operations."""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import hashlib

logger = logging.getLogger(__name__)

class ConversionAuditLog:
    """
    Structured audit logger for model conversion operations.
    Records source/destination models, parameters, timestamps, and results.
    """
    
    def __init__(self, log_file: Optional[str] = None):
        """
        Initialize audit logger.
        
        Args:
            log_file: Path to audit log file (defaults to 'conversion_audit.log')
        """
        if log_file is None:
            log_file = 'conversion_audit.log'
        
        self.log_file = Path(log_file)
        self.logger = logging.getLogger('conversion_audit')
        
        # Set up file handler
        try:
            handler = logging.FileHandler(self.log_file, mode='a')
            handler.setFormatter(logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s'
            ))
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
        except Exception as e:
            logger.error(f"Failed to initialize audit logger: {e}")
    
    def compute_file_hash(self, file_path: str, algorithm='sha256') -> Optional[str]:
        """
        Compute hash of file for integrity verification.
        
        Args:
            file_path: Path to file
            algorithm: Hash algorithm (default 'sha256')
            
        Returns:
            Hex digest of file hash, or None if file not found
        """
        try:
            path = Path(file_path)
            if not path.exists():
                return None
            
            hasher = hashlib.new(algorithm)
            with open(path, 'rb') as f:
                while True:
                    chunk = f.read(65536)  # 64KB chunks
                    if not chunk:
                        break
                    hasher.update(chunk)
            
            return hasher.hexdigest()
        except Exception as e:
            logger.error(f"Failed to compute hash for {file_path}: {e}")
            return None
    
    def log_conversion_start(self, source_model: str, dest_model: str, 
                            conversion_type: str, parameters: Dict[str, Any]):
        """
        Log start of conversion operation.
        
        Args:
            source_model: Source model path or identifier
            dest_model: Destination model path
            conversion_type: Type of conversion (e.g., 'hf-to-gguf', 'ms-to-gguf')
            parameters: Conversion parameters dict
        """
        try:
            source_model = str(source_model)
            dest_model = str(dest_model)
            
            # Validate inputs
            if len(source_model) > 4096 or len(dest_model) > 4096:
                logger.warning(f"Model paths truncated for logging (too long)")
                source_model = source_model[:4096]
                dest_model = dest_model[:4096]
            
            # Compute source file hash if it exists
            source_hash = self.compute_file_hash(source_model)
            
            event = {
                'timestamp': datetime.utcnow().isoformat(),
                'event': 'conversion_start',
                'source_model': source_model,
                'source_hash': source_hash,
                'dest_model': dest_model,
                'conversion_type': conversion_type,
                'parameters': self._sanitize_params(parameters),
                'user': os.getenv('USER', 'unknown'),
                'pid': os.getpid()
            }
            
            self.logger.info(json.dumps(event))
        except Exception as e:
            logger.error(f"Failed to log conversion start: {e}")
    
    def log_conversion_complete(self, dest_model: str, success: bool, 
                               error_msg: Optional[str] = None, 
                               result_size: Optional[int] = None):
        """
        Log completion of conversion operation.
        
        Args:
            dest_model: Destination model path
            success: Whether conversion succeeded
            error_msg: Error message if conversion failed
            result_size: Size of resulting model file
        """
        try:
            dest_model = str(dest_model)
            if len(dest_model) > 4096:
                dest_model = dest_model[:4096]
            
            dest_hash = None
            if success:
                dest_hash = self.compute_file_hash(dest_model)
                if result_size is None and Path(dest_model).exists():
                    result_size = Path(dest_model).stat().st_size
            
            event = {
                'timestamp': datetime.utcnow().isoformat(),
                'event': 'conversion_complete',
                'dest_model': dest_model,
                'success': success,
                'dest_hash': dest_hash,
                'result_size': result_size,
                'error': error_msg,
                'pid': os.getpid()
            }
            
            log_level = logging.INFO if success else logging.ERROR
            self.logger.log(log_level, json.dumps(event))
        except Exception as e:
            logger.error(f"Failed to log conversion complete: {e}")
    
    def _sanitize_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Sanitize parameters for logging (remove sensitive data).
        
        Args:
            params: Original parameters dict
            
        Returns:
            Sanitized parameters dict
        """
        sanitized = {}
        sensitive_keys = {'password', 'token', 'api_key', 'secret', 'auth'}
        
        for key, value in params.items():
            if any(sensitive in key.lower() for sensitive in sensitive_keys):
                sanitized[key] = '<redacted>'
            elif isinstance(value, str) and len(value) > 256:
                sanitized[key] = value[:256] + '...'
            else:
                sanitized[key] = value
        
        return sanitized
