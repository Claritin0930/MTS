#!/usr/bin/env python3
"""
Model definitions for MTS2
Contains the Thermometer model and related neural network components
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, List
import logging
import numpy as np

logger = logging.getLogger(__name__)


class ThermometerModel(nn.Module):
    """
    Original Thermometer architecture from the base implementation
    Uses three-branch parallel structure for temperature prediction
    """
    
    def __init__(self, input_size: int, hidden_size: int = 256):
        super(ThermometerModel, self).__init__()
        self.relu = nn.ReLU()
        
        # Branch 1
        self.fc1_1 = nn.Linear(input_size, hidden_size)
        self.fc1_2 = nn.Linear(hidden_size, 1)
        
        # Branch 2
        self.fc2_1 = nn.Linear(input_size, hidden_size)
        self.fc2_2 = nn.Linear(hidden_size, 1)
        
        # Branch 3
        self.fc3_1 = nn.Linear(input_size, hidden_size)
        self.fc3_2 = nn.Linear(hidden_size, 1)
        
        # Final combination layer
        self.fc_final = nn.Linear(3, 1)
        
        logger.info(f"Original ThermometerModel initialized: input_size={input_size}, hidden_size={hidden_size}")
    
    def forward(self, x: torch.Tensor, logits: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass - processes features through three parallel branches
        
        Args:
            x: Input features from the language model
            logits: Optional logits to apply temperature scaling
            
        Returns:
            Tuple of (calibrated_logits, temperature) or (temperature_only, dummy_logits)
        """
        # Process through three parallel branches
        x_1 = self.fc1_1(x)
        x_1 = self.relu(x_1)
        x_1 = self.fc1_2(x_1)
        
        x_2 = self.fc2_1(x)
        x_2 = self.relu(x_2)
        x_2 = self.fc2_2(x_2)
        
        x_3 = self.fc3_1(x)
        x_3 = self.relu(x_3)
        x_3 = self.fc3_2(x_3)
        
        # Combine branches and predict temperature inverse (1/T_i) as in original implementation
        temperature_inverse = nn.Softplus()(self.fc_final(torch.cat((x_1, x_2, x_3), 1)))
        
        # Use global temperature averaging (original thermometer strategy): 1/N * sum(1/T_i)
        global_temperature_inverse = torch.mean(temperature_inverse)
        
        # Expand global temperature inverse to all samples
        temperature_inverse_expanded = global_temperature_inverse.expand(x.size(0), 1)
        
        if logits is not None:
            # Apply temperature scaling using multiplication (original strategy): logits * (1/T)
            calibrated_logits = logits * temperature_inverse_expanded.expand_as(logits)
            # Create dummy class logits for compatibility
            dummy_logits = torch.zeros_like(logits)
            return calibrated_logits, temperature_inverse_expanded, dummy_logits
        else:
            # Return dummy logits for compatibility with existing code
            dummy_logits = torch.zeros((x.size(0), 4), device=x.device)
            return dummy_logits, temperature_inverse_expanded
    
    def get_hidden_features(self, features: torch.Tensor) -> torch.Tensor:
        """Get intermediate features for analysis"""
        x1 = self.fc1_1(features)
        x1 = self.relu(x1)
        x2 = self.fc2_1(features)
        x2 = self.relu(x2)
        x3 = self.fc3_1(features)
        x3 = self.relu(x3)
        return torch.cat([x1, x2, x3], dim=1)


class TemperatureRegressionModel(nn.Module):
    """
    Neural network regression model for predicting sample-level temperatures
    based on hidden layer features from the Thermometer model
    """
    
    def __init__(self, hidden_dim: int, num_layers: int = 2):
        super().__init__()
        
        layers = []
        input_dim = hidden_dim
        
        for i in range(num_layers):
            layers.append(nn.Linear(input_dim, hidden_dim // (2 ** i)))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.1))
            input_dim = hidden_dim // (2 ** i)
        
        layers.append(nn.Linear(input_dim, 1))
        layers.append(nn.Softplus())
        
        self.regressor = nn.Sequential(*layers)
        
        logger.info(f"TemperatureRegressionModel initialized: hidden_dim={hidden_dim}, num_layers={num_layers}")
    
    def forward(self, hidden_features: torch.Tensor) -> torch.Tensor:
        """Forward pass to predict temperature"""
        temperature = self.regressor(hidden_features) + 0.1
        return torch.clamp(temperature, 0.1, 30.0)


class LinearTemperatureRegressionModel(nn.Module):
    """
    Linear regression model for predicting sample-level temperatures
    based on hidden layer features from the Thermometer model
    """
    
    def __init__(self, hidden_dim: int):
        super().__init__()
        
        # Simple linear regression: y = Wx + b
        self.linear = nn.Linear(hidden_dim, 1)
        # Ensure positive temperature with softplus
        self.activation = nn.Softplus()
        
        logger.info(f"LinearTemperatureRegressionModel initialized: hidden_dim={hidden_dim}")
    
    def forward(self, hidden_features: torch.Tensor) -> torch.Tensor:
        """Forward pass to predict temperature"""
        temperature = self.linear(hidden_features)
        temperature = self.activation(temperature) + 0.1  # Ensure minimum temperature
        return torch.clamp(temperature, 0.1, 30.0)


class FeatureDataset(torch.utils.data.Dataset):
    """Dataset for features extracted from language models"""
    
    def __init__(self, features, labels, logits, domain_ids, subjects):
        self.features = features
        self.labels = labels
        self.logits = logits
        self.domain_ids = domain_ids
        self.subjects = subjects
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return {
            'features': self.features[idx],
            'labels': self.labels[idx],
            'logits': self.logits[idx],
            'domain_id': self.domain_ids[idx],
            'subject': self.subjects[idx]
        }


class BaselineModels:
    """Collection of baseline models for comparison"""
    
    @staticmethod
    def vanilla_baseline(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, float]:
        """Vanilla baseline without temperature scaling"""
        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        max_probs = torch.max(probs, dim=1)[0]
        
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(labels.numpy(), preds.numpy())
        correct_mask = labels.numpy() == preds.numpy()
        
        ece = BaselineModels.expected_calibration_error(correct_mask.astype(float), max_probs.numpy())
        
        return accuracy, ece
    
    @staticmethod
    def oracle_baseline(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, float, float]:
        """Oracle baseline with optimal temperature scaling"""
        def ece_loss(temperature):
            scaled_logits = logits / temperature
            probs = torch.softmax(scaled_logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            max_probs = torch.max(probs, dim=1)[0]
            
            correct_mask = labels.numpy() == preds.numpy()
            ece = BaselineModels.expected_calibration_error(correct_mask.astype(float), max_probs.numpy())
            return ece
        
        from scipy.optimize import minimize_scalar
        result = minimize_scalar(ece_loss, bounds=(0.1, 30.0), method='bounded')
        optimal_temp = result.x
        
        scaled_logits = logits / optimal_temp
        probs = torch.softmax(scaled_logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        max_probs = torch.max(probs, dim=1)[0]
        
        from sklearn.metrics import accuracy_score
        accuracy = accuracy_score(labels.numpy(), preds.numpy())
        correct_mask = labels.numpy() == preds.numpy()
        ece = BaselineModels.expected_calibration_error(correct_mask.astype(float), max_probs.numpy())
        
        return accuracy, ece, optimal_temp
    
    @staticmethod
    def find_optimal_temperature_per_subject(logits: torch.Tensor, labels: torch.Tensor, 
                                           subjects: list) -> Dict[str, float]:
        """Find optimal temperature for each subject"""
        from scipy.optimize import minimize_scalar
        
        unique_subjects = list(set(subjects))
        subject_temperatures = {}
        
        for subject in unique_subjects:
            # Get data for this subject
            subject_mask = np.array([s == subject for s in subjects])
            subject_logits = logits[subject_mask]
            subject_labels = labels[subject_mask]
            
            if len(subject_logits) == 0:
                continue
            
            def ece_loss(temperature):
                scaled_logits = subject_logits / temperature
                probs = torch.softmax(scaled_logits, dim=1)
                preds = torch.argmax(probs, dim=1)
                max_probs = torch.max(probs, dim=1)[0]
                
                correct_mask = subject_labels.numpy() == preds.numpy()
                ece = BaselineModels.expected_calibration_error(correct_mask.astype(float), max_probs.numpy())
                return ece
            
            result = minimize_scalar(ece_loss, bounds=(0.1, 30.0), method='bounded')
            subject_temperatures[subject] = result.x
        
        return subject_temperatures
    
    @staticmethod
    def expected_calibration_error(y_true, y_prob, n_bins=10):
        """Calculate Expected Calibration Error (ECE)"""
        import numpy as np
        
        bin_boundaries = np.linspace(0, 1, n_bins + 1)
        bin_lowers = bin_boundaries[:-1]
        bin_uppers = bin_boundaries[1:]
        
        ece = 0
        for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
            in_bin = (y_prob > bin_lower) & (y_prob <= bin_upper)
            prop_in_bin = in_bin.mean()
            
            if prop_in_bin > 0:
                accuracy_in_bin = y_true[in_bin].mean()
                avg_confidence_in_bin = y_prob[in_bin].mean()
                ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece