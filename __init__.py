"""
MTS2 - Multi-domain Temperature Scaling v2

A comprehensive framework for model calibration using multi-domain temperature scaling.
Supports various experimental configurations including OOD evaluation and multiple
calibration methods.

Author: Multi-domain Temperature Scaling Team
Version: 0.1.0
"""

__version__ = "0.1.0"
__author__ = "Multi-domain Temperature Scaling Team"
__email__ = ""

from .src.models import ThermometerModel, TemperatureRegressionModel, LinearTemperatureRegressionModel
from .src.training import Trainer, OriginalTrainer, ModelEvaluator
from .src.evaluation import MetricsCalculator
from .src.md_training import MDTrainer
from .src.utils import setup_logging, get_device, ConfigManager
from .src.loss import _ECELoss, Top_ECELoss, brier_score, compute_accuracy, calculate_ece_numpy

__all__ = [
    # Models
    "ThermometerModel",
    "TemperatureRegressionModel", 
    "LinearTemperatureRegressionModel",
    
    # Training
    "Trainer",
    "OriginalTrainer",
    "ModelEvaluator",
    "MDTrainer",
    
    # Evaluation
    "MetricsCalculator",
    "_ECELoss",
    "Top_ECELoss",
    "brier_score",
    "compute_accuracy",
    "calculate_ece_numpy",
    
    # Utils
    "setup_logging",
    "get_device",
    "ConfigManager",
]