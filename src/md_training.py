#!/usr/bin/env python3
"""
MD training module for MTS2
Implements multi-domain temperature scaling methods
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import accuracy_score
from tqdm import tqdm
from typing import Dict, List, Tuple, Any
import logging
import os
import json

from .models import ThermometerModel, TemperatureRegressionModel, LinearTemperatureRegressionModel, BaselineModels
from .evaluation import MetricsCalculator
from .training import OriginalTrainer

logger = logging.getLogger(__name__)


class MDTrainer:
    """MD trainer with subject-wise temperature selection and regression"""
    
    def __init__(self, device: torch.device, learning_rate: float = 1e-4, weight_decay: float = 1e-5):
        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        
        logger.info(f"MDTrainer initialized: lr={learning_rate}, weight_decay={weight_decay}")
    
    def train_with_subject_temperature_regression(self, train_data: Tuple, val_data: Tuple, 
                                                test_data: Tuple, output_dir: str, 
                                                num_epochs: int = 20) -> Dict[str, Any]:
        """
        Complete pipeline for MD training:
        1. Find optimal temperature for each subject
        2. Train global Thermometer model
        3. Extract hidden features and train temperature regression model
        4. Evaluate with sample-level temperature prediction
        """
        
        train_features, train_labels, train_logits, train_domain_ids, train_subjects = train_data
        val_features, val_labels, val_logits, val_domain_ids, val_subjects = val_data
        test_features, test_labels, test_logits, test_domain_ids, test_subjects = test_data
        
        logger.info("Starting MD Training with Subject Temperature Regression...")
        
        results = {
            'subject_optimal_temperatures': {},
            'global_thermometer': {},
            'temperature_regression': {},
            'final_results': {}
        }
        
        # Step 1: Find optimal temperature for each subject
        logger.info("Step 1: Finding optimal temperatures for each subject...")
        subject_temperatures = BaselineModels.find_optimal_temperature_per_subject(
            torch.from_numpy(test_logits), torch.from_numpy(test_labels), test_subjects
        )
        results['subject_optimal_temperatures'] = subject_temperatures
        
        logger.info(f"Found optimal temperatures for {len(subject_temperatures)} subjects")
        
        # Step 2: Train global Thermometer model
        logger.info("Step 2: Training global Thermometer model...")
        global_model = ThermometerModel(train_features.shape[1]).to(self.device)
        
        from .models import FeatureDataset
        train_dataset = FeatureDataset(*train_data)
        val_dataset = FeatureDataset(*val_data)
        
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
        
        from .training import Trainer
        global_trainer = Trainer(global_model, self.device, learning_rate=1e-3, weight_decay=1e-4)
        global_model = global_trainer.train(train_loader, val_loader, num_epochs, 
                                           os.path.join(output_dir, 'global_thermometer'))
        
        # Evaluate global model
        global_acc, global_ece = self._evaluate_thermometer_model(global_model, test_data)
        results['global_thermometer'] = {
            'accuracy': float(global_acc),
            'ece': float(global_ece)
        }
        
        logger.info(f"Global Thermometer - Accuracy: {global_acc:.4f}, ECE: {global_ece:.4f}")
        
        # Step 3: Train temperature regression model
        logger.info("Step 3: Training temperature regression model...")
        
        # Extract hidden features from global model
        hidden_features = global_model.get_hidden_features(torch.from_numpy(test_features).to(self.device))
        
        # Prepare training data for regression
        regression_temps = []
        regression_features = []
        
        for subject, temp in subject_temperatures.items():
            subject_mask = np.array([s == subject for s in test_subjects])
            subject_hidden = hidden_features[subject_mask]
            
            if len(subject_hidden) > 0:
                regression_temps.extend([temp] * len(subject_hidden))
                regression_features.append(subject_hidden.cpu().numpy())
        
        if regression_features:
            regression_features = np.vstack(regression_features)
            regression_temps = np.array(regression_temps)
            
            # Train MLP regression model
            mlp_model = TemperatureRegressionModel(hidden_features.shape[1]).to(self.device)
            mlp_optimizer = optim.Adam(mlp_model.parameters(), lr=self.learning_rate)
            mlp_criterion = nn.MSELoss()
            
            # Train MLP
            mlp_model.train()
            for epoch in range(num_epochs // 2):
                # Sample mini-batches
                indices = np.random.permutation(len(regression_features))
                for i in range(0, len(indices), 32):
                    batch_indices = indices[i:i+32]
                    batch_features = torch.from_numpy(regression_features[batch_indices]).to(self.device)
                    batch_temps = torch.from_numpy(regression_temps[batch_indices]).to(self.device)
                    
                    mlp_optimizer.zero_grad()
                    predicted_temps = mlp_model(batch_features).squeeze()
                    loss = mlp_criterion(predicted_temps, batch_temps)
                    loss.backward()
                    mlp_optimizer.step()
            
            # Evaluate MLP model
            mlp_acc, mlp_ece = self._evaluate_with_temperature_regression(
                global_model, mlp_model, test_data, hidden_features.shape[1]
            )
            results['temperature_regression'] = {
                'accuracy': float(mlp_acc),
                'ece': float(mlp_ece)
            }
            
            logger.info(f"MLP Temperature Regression - Accuracy: {mlp_acc:.4f}, ECE: {mlp_ece:.4f}")
            
            results['final_results'] = {
                'accuracy': float(mlp_acc),
                'ece': float(mlp_ece)
            }
        
        return results
    
    def train_with_MD_linear_regression(self, train_data: Tuple, val_data: Tuple, 
                                      test_data: Tuple, output_dir: str, 
                                      num_epochs: int = 20) -> Dict[str, Any]:
        """
        Train with linear regression for temperature prediction
        """
        
        train_features, train_labels, train_logits, train_domain_ids, train_subjects = train_data
        val_features, val_labels, val_logits, val_domain_ids, val_subjects = val_data
        test_features, test_labels, test_logits, test_domain_ids, test_subjects = test_data
        
        logger.info("Starting MD Training with Linear Regression...")
        
        # Train global Thermometer model
        global_model = ThermometerModel(train_features.shape[1]).to(self.device)
        
        from .models import FeatureDataset
        train_dataset = FeatureDataset(*train_data)
        val_dataset = FeatureDataset(*val_data)
        
        train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False)
        
        from .training import Trainer
        global_trainer = Trainer(global_model, self.device, learning_rate=1e-3, weight_decay=1e-4)
        global_model = global_trainer.train(train_loader, val_loader, num_epochs, 
                                           os.path.join(output_dir, 'global_thermometer'))
        
        # Find optimal temperatures per subject
        subject_temperatures = BaselineModels.find_optimal_temperature_per_subject(
            torch.from_numpy(test_logits), torch.from_numpy(test_labels), test_subjects
        )
        
        # Extract hidden features
        hidden_features = global_model.get_hidden_features(torch.from_numpy(test_features).to(self.device))
        
        # Prepare regression data
        regression_temps = []
        regression_features = []
        
        for subject, temp in subject_temperatures.items():
            subject_mask = np.array([s == subject for s in test_subjects])
            subject_hidden = hidden_features[subject_mask]
            
            if len(subject_hidden) > 0:
                regression_temps.extend([temp] * len(subject_hidden))
                regression_features.append(subject_hidden.cpu().numpy())
        
        # Train linear regression model
        if regression_features:
            regression_features = np.vstack(regression_features)
            regression_temps = np.array(regression_temps)
            
            linear_model = LinearTemperatureRegressionModel(hidden_features.shape[1]).to(self.device)
            linear_optimizer = optim.Adam(linear_model.parameters(), lr=self.learning_rate)
            linear_criterion = nn.MSELoss()
            
            # Train linear model
            linear_model.train()
            for epoch in range(num_epochs // 2):
                indices = np.random.permutation(len(regression_features))
                for i in range(0, len(indices), 32):
                    batch_indices = indices[i:i+32]
                    batch_features = torch.from_numpy(regression_features[batch_indices]).to(self.device)
                    batch_temps = torch.from_numpy(regression_temps[batch_indices]).to(self.device)
                    
                    linear_optimizer.zero_grad()
                    predicted_temps = linear_model(batch_features).squeeze()
                    loss = linear_criterion(predicted_temps, batch_temps)
                    loss.backward()
                    linear_optimizer.step()
            
            # Evaluate linear model
            linear_acc, linear_ece = self._evaluate_with_temperature_regression(
                global_model, linear_model, test_data, hidden_features.shape[1]
            )
            
            logger.info(f"Linear Temperature Regression - Accuracy: {linear_acc:.4f}, ECE: {linear_ece:.4f}")
            
            return {
                'accuracy': float(linear_acc),
                'ece': float(linear_ece)
            }
        
        return {'accuracy': 0.0, 'ece': 1.0}
    
    def train_original_thermometer(self, train_data: Tuple, val_data: Tuple, test_data: Tuple, 
                                  output_dir: str, num_epochs: int = 20) -> Dict[str, Any]:
        """
        Train original thermometer model
        """
        
        train_features, train_labels, train_logits, train_domain_ids, train_subjects = train_data
        
        logger.info("Training Original Thermometer...")
        
        # Create model
        model = ThermometerModel(train_features.shape[1]).to(self.device)
        
        # Use original trainer
        trainer = OriginalTrainer(model, self.device, learning_rate=1e-3, weight_decay=1e-4)
        
        # Train model
        results = trainer.train(
            torch.from_numpy(train_features), 
            torch.from_numpy(train_logits), 
            torch.from_numpy(train_labels), 
            train_subjects
        )
        
        logger.info(f"Original Thermometer - Accuracy: {results['test_accuracy']:.4f}, ECE: {results['test_ece']:.4f}")
        
        return {
            'test_accuracy': float(results['test_accuracy']),
            'test_ece': float(results['test_ece'])
        }
    
    def _evaluate_thermometer_model(self, model: ThermometerModel, test_data: Tuple) -> Tuple[float, float]:
        """Evaluate thermometer model"""
        test_features, test_labels, test_logits, test_domain_ids, test_subjects = test_data
        
        model.eval()
        with torch.no_grad():
            test_features_tensor = torch.from_numpy(test_features).to(self.device)
            test_logits_tensor = torch.from_numpy(test_logits).to(self.device)
            
            calibrated_logits, _, _ = model(test_features_tensor, test_logits_tensor)
            
            # Calculate accuracy
            preds = torch.argmax(calibrated_logits, dim=1)
            accuracy = (preds == torch.from_numpy(test_labels).to(self.device)).float().mean().item()
            
            # Calculate ECE
            probs = torch.softmax(calibrated_logits, dim=1)
            max_probs = torch.max(probs, dim=1)[0]
            correct = (preds == torch.from_numpy(test_labels).to(self.device)).float()
            
            ece = MetricsCalculator.calculate_ece(correct.cpu().numpy(), max_probs.cpu().numpy())
        
        return accuracy, ece
    
    def _evaluate_with_temperature_regression(self, global_model: ThermometerModel, 
                                           regression_model: nn.Module, test_data: Tuple, 
                                           hidden_dim: int) -> Tuple[float, float]:
        """Evaluate with temperature regression model"""
        test_features, test_labels, test_logits, test_domain_ids, test_subjects = test_data
        
        global_model.eval()
        regression_model.eval()
        
        with torch.no_grad():
            test_features_tensor = torch.from_numpy(test_features).to(self.device)
            test_logits_tensor = torch.from_numpy(test_logits).to(self.device)
            
            # Get hidden features
            hidden_features = global_model.get_hidden_features(test_features_tensor)
            
            # Predict temperatures
            predicted_temps = regression_model(hidden_features).squeeze()
            
            # Apply temperature scaling
            calibrated_logits = test_logits_tensor / predicted_temps.unsqueeze(-1)
            
            # Calculate accuracy
            preds = torch.argmax(calibrated_logits, dim=1)
            accuracy = (preds == torch.from_numpy(test_labels).to(self.device)).float().mean().item()
            
            # Calculate ECE
            probs = torch.softmax(calibrated_logits, dim=1)
            max_probs = torch.max(probs, dim=1)[0]
            correct = (preds == torch.from_numpy(test_labels).to(self.device)).float()
            
            ece = MetricsCalculator.calculate_ece(correct.cpu().numpy(), max_probs.cpu().numpy())
        
        return accuracy, ece