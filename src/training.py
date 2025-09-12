#!/usr/bin/env python3
"""
Training module for MTS2
Handles training of the Thermometer model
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

from .models import ThermometerModel, BaselineModels

logger = logging.getLogger(__name__)


class Trainer:
    """Standard trainer for the Thermometer model"""
    
    def __init__(self, model: ThermometerModel, device: torch.device, 
                 learning_rate: float = 1e-3, weight_decay: float = 1e-4):
        self.model = model
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss()
        
        logger.info(f"Trainer initialized: lr={learning_rate}, weight_decay={weight_decay}")
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              num_epochs: int = 20, save_dir: str = None) -> ThermometerModel:
        """Train the model"""
        
        best_val_loss = float('inf')
        patience = 5
        patience_counter = 0
        
        for epoch in range(num_epochs):
            # Training
            self.model.train()
            train_loss = 0
            train_acc = 0
            
            for batch_idx, batch in enumerate(train_loader):
                features = batch['features'].to(self.device)
                labels = batch['labels'].to(self.device)
                logits = batch['logits'].to(self.device)
                
                self.optimizer.zero_grad()
                
                # Forward pass
                calibrated_logits, temperature_inverses, _ = self.model(features, logits)
                
                # Calculate loss
                loss = self.criterion(calibrated_logits, labels)
                
                # Backward pass
                loss.backward()
                self.optimizer.step()
                
                train_loss += loss.item()
                
                # Calculate accuracy
                preds = torch.argmax(calibrated_logits, dim=1)
                acc = (preds == labels).float().mean().item()
                train_acc += acc
                
            train_loss /= len(train_loader)
            train_acc /= len(train_loader)
            
            # Validation
            val_loss, val_acc = self.evaluate(val_loader)
            
            logger.info(f"Epoch {epoch+1}/{num_epochs}: Train Loss={train_loss:.4f}, "
                       f"Train Acc={train_acc:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                if save_dir:
                    os.makedirs(save_dir, exist_ok=True)
                    torch.save(self.model.state_dict(), os.path.join(save_dir, 'best_model.pth'))
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch+1}")
                    break
        
        return self.model
    
    def evaluate(self, data_loader: DataLoader) -> Tuple[float, float]:
        """Evaluate the model"""
        self.model.eval()
        total_loss = 0
        total_acc = 0
        
        with torch.no_grad():
            for batch in data_loader:
                features = batch['features'].to(self.device)
                labels = batch['labels'].to(self.device)
                logits = batch['logits'].to(self.device)
                
                calibrated_logits, _, _ = self.model(features, logits)
                
                loss = self.criterion(calibrated_logits, labels)
                total_loss += loss.item()
                
                preds = torch.argmax(calibrated_logits, dim=1)
                acc = (preds == labels).float().mean().item()
                total_acc += acc
        
        return total_loss / len(data_loader), total_acc / len(data_loader)


class OriginalTrainer:
    """Trainer for the Thermometer model using original training strategy"""
    
    def __init__(self, model: ThermometerModel, device: torch.device, 
                 learning_rate: float = 1e-3, weight_decay: float = 1e-4):
        self.model = model
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.lambda_reg = 1e-2  # Regularization strength
        self.num_steps = 5000  # Number of training steps
        
        logger.info(f"OriginalTrainer initialized: lr={learning_rate}, weight_decay={weight_decay}, steps={self.num_steps}")
    
    def gamma_regularizer(self, temperatures: torch.Tensor) -> torch.Tensor:
        """Gamma regularization for temperature distribution"""
        # Simple gamma regularization: encourage temperatures to be around 1.0
        mean_temp = torch.mean(temperatures)
        return torch.abs(mean_temp - 1.0)
    
    def train(self, features: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor, 
              subjects: List[str]) -> Dict[str, Any]:
        """Train thermometer using original training strategy"""
        
        import random
        from .evaluation import MetricsCalculator
        
        self.model = self.model.to(self.device)
        
        # Move data to device
        features = features.to(self.device)
        logits = logits.to(self.device)
        labels = labels.to(self.device)
        
        # Get unique subjects for multi-task training
        unique_subjects = list(set(subjects))
        subject_to_indices = {subject: [i for i, s in enumerate(subjects) if s == subject] 
                            for subject in unique_subjects}
        
        # Training loop
        best_nll_score = float('inf')
        self.model.train()
        
        for step in tqdm(range(self.num_steps), desc="Training Thermometer"):
            self.optimizer.zero_grad()
            
            # Randomly sample a subject (multi-task training)
            subject = random.sample(unique_subjects, 1)[0]
            subject_indices = subject_to_indices[subject]
            
            # Sample batch from this subject
            batch_size = min(32, len(subject_indices))
            batch_indices = random.sample(subject_indices, batch_size)
            
            batch_features = features[batch_indices]
            batch_logits = logits[batch_indices]
            batch_labels = labels[batch_indices]
            
            # Forward pass
            calibrated_logits, temperature_inverses, _ = self.model(batch_features, batch_logits)
            
            # Compute losses
            nll_loss = self.criterion(calibrated_logits, batch_labels)
            reg_loss = self.gamma_regularizer(1.0 / temperature_inverses)  # Convert back to temperature for regularization
            total_loss = nll_loss + self.lambda_reg * reg_loss
            
            # Backward pass
            total_loss.backward()
            self.optimizer.step()
            
            # Log progress
            if step % 500 == 0:
                preds = torch.argmax(calibrated_logits, dim=1)
                accuracy = (preds == batch_labels).float().mean().item()
                avg_temp = (1.0 / temperature_inverses).mean().item()
                logger.info(f"Step {step}: Loss={total_loss.item():.4f}, "
                           f"Accuracy={accuracy:.4f}, AvgTemp={avg_temp:.4f}")
        
        # Final evaluation
        self.model.eval()
        with torch.no_grad():
            calibrated_logits, temperature_inverses, _ = self.model(features, logits)
            
            preds = torch.argmax(calibrated_logits, dim=1)
            final_accuracy = (preds == labels).float().mean().item()
            final_nll = self.criterion(calibrated_logits, labels).item()
            
            # Calculate ECE
            probs = torch.softmax(calibrated_logits, dim=1)
            max_probs = torch.max(probs, dim=1)[0]
            correct = (preds == labels).float()
            
            ece = MetricsCalculator.calculate_ece(correct.cpu().numpy(), max_probs.cpu().numpy())
        
        logger.info(f"Training completed: Accuracy={final_accuracy:.4f}, "
                   f"NLL={final_nll:.4f}, ECE={ece:.4f}")
        
        return {
            'test_accuracy': final_accuracy,
            'test_nll': final_nll,
            'test_ece': ece,
            'model': self.model
        }


class ModelEvaluator:
    """Evaluator for comparing different models"""
    
    def __init__(self, device: torch.device):
        self.device = device
    
    def compare_models(self, train_data: Tuple, val_data: Tuple, test_data: Tuple,
                      output_dir: str, num_epochs: int = 20) -> Dict[str, Any]:
        """Compare vanilla, oracle, and thermometer models"""
        
        train_features, train_labels, train_logits, train_domain_ids, train_subjects = train_data
        test_features, test_labels, test_logits, test_domain_ids, test_subjects = test_data
        
        results = {}
        
        # Vanilla baseline
        logger.info("Running vanilla baseline...")
        vanilla_acc, vanilla_ece = BaselineModels.vanilla_baseline(
            torch.from_numpy(test_logits), torch.from_numpy(test_labels)
        )
        results['vanilla'] = {
            'accuracy': vanilla_acc,
            'ece': vanilla_ece
        }
        
        # Oracle baseline
        logger.info("Running oracle baseline...")
        oracle_acc, oracle_ece, oracle_temp = BaselineModels.oracle_baseline(
            torch.from_numpy(test_logits), torch.from_numpy(test_labels)
        )
        results['oracle'] = {
            'accuracy': oracle_acc,
            'ece': oracle_ece,
            'temperature': oracle_temp
        }
        
        return results