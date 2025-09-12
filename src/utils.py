#!/usr/bin/env python3
"""
Utility functions for MTS2
Includes logging setup, configuration loading, and helper functions
"""

import os
import json
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, Optional, List
import torch


def setup_logging(log_level: str = 'INFO', log_file: Optional[str] = None) -> logging.Logger:
    """Setup logging configuration"""
    # Create logger
    logger = logging.getLogger()
    logger.setLevel(getattr(logging, log_level.upper()))
    
    # Remove existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from JSON file"""
    config_path = Path(config_path)
    
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    return config


def save_config(config: Dict[str, Any], config_path: str):
    """Save configuration to file"""
    config_path = Path(config_path)
    os.makedirs(config_path.parent, exist_ok=True)
    
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)


def get_device(device: str = 'auto') -> torch.device:
    """Get appropriate device for PyTorch"""
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def ensure_dir(path: str):
    """Ensure directory exists"""
    Path(path).mkdir(parents=True, exist_ok=True)


def get_model_size(model: torch.nn.Module) -> int:
    """Get model size in parameters"""
    return sum(p.numel() for p in model.parameters())


def format_time(seconds: float) -> str:
    """Format time in seconds to human readable format"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    seconds = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {seconds}s"
    elif minutes > 0:
        return f"{minutes}m {seconds}s"
    else:
        return f"{seconds}s"


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Multi-domain Temperature Scaling v2 (MTS2)")
    
    # Configuration
    parser.add_argument('--config', type=str, default='config/default.json',
                       help='Path to configuration file')
    parser.add_argument('--log_level', default='INFO', 
                       choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                       help='Logging level')
    parser.add_argument('--log_file', type=str, default=None,
                       help='Path to log file')
    
    # Data paths
    parser.add_argument('--features_dir', type=str, 
                       help='Directory containing feature files')
    parser.add_argument('--output_dir', type=str, default='outputs',
                       help='Output directory for results')
    
    # Training parameters
    parser.add_argument('--learning_rate', type=float, default=1e-3,
                       help='Learning rate for training')
    parser.add_argument('--num_epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for optimizer')
    
    # Experiment parameters
    parser.add_argument('--config_type', choices=['57', '56+1', '55+2', '54+3', 'all'], default='all',
                       help='Which configuration to run')
    parser.add_argument('--num_trials', type=int, default=10,
                       help='Number of trials for statistical significance')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    return parser.parse_args()


class ConfigManager:
    """Configuration manager for MTS2"""
    
    def __init__(self, config_path: str):
        self.config = load_config(config_path)
        self.config_path = config_path
        
        # Set default values
        self._set_defaults()
    
    def _set_defaults(self):
        """Set default configuration values"""
        defaults = {
            'model': {
                'device': 'auto',
                'input_size': 4096,
                'hidden_size': 256
            },
            'training': {
                'learning_rate': 1e-3,
                'weight_decay': 1e-4,
                'num_epochs': 20,
                'batch_size': 128,
                'lambda_reg': 1e-2
            },
            'evaluation': {
                'num_bins': 10,
                'confidence_threshold': 0.05
            },
            'data': {
                'num_classes': 4,
                'temperature_min': 0.1,
                'temperature_max': 30.0
            },
            'logging': {
                'level': 'INFO',
                'file': None
            }
        }
        
        # Merge defaults with existing config
        for section, values in defaults.items():
            if section not in self.config:
                self.config[section] = values
            else:
                for key, value in values.items():
                    if key not in self.config[section]:
                        self.config[section][key] = value
    
    def get(self, key: str, default=None):
        """Get configuration value with dot notation support"""
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any):
        """Set configuration value with dot notation support"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def save(self, path: str = None):
        """Save configuration to file"""
        if path is None:
            path = self.config_path
        save_config(self.config, path)
    
    def create_directories(self):
        """Create all necessary directories"""
        dirs = [
            self.get('output_dir', 'outputs'),
            self.get('features_dir', 'outputs/features'),
            self.get('models_dir', 'outputs/models'),
            self.get('results_dir', 'outputs/results')
        ]
        
        for dir_path in dirs:
            if dir_path:
                ensure_dir(dir_path)


def create_sample_config(output_path: str):
    """Create a sample configuration file"""
    sample_config = {
        'model': {
            'device': 'auto',
            'input_size': 4096,
            'hidden_size': 256
        },
        'training': {
            'learning_rate': 1e-3,
            'weight_decay': 1e-4,
            'num_epochs': 20,
            'batch_size': 128,
            'lambda_reg': 1e-2
        },
        'evaluation': {
            'num_bins': 10,
            'confidence_threshold': 0.05
        },
        'data': {
            'num_classes': 4,
            'temperature_min': 0.1,
            'temperature_max': 30.0
        },
        'logging': {
            'level': 'INFO',
            'file': None
        }
    }
    
    save_config(sample_config, output_path)


if __name__ == "__main__":
    # Create sample configuration
    create_sample_config('config/sample_config.json')
    print("Sample configuration created: config/sample_config.json")