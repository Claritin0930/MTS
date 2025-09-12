#!/usr/bin/env python3
"""
Loss functions for MTS2
Includes ECE calculation and calibration metrics
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class _ECELoss(nn.Module):
    """
    Calculates the Expected Calibration Error of a model.
    The input to this loss is the logits of a model, NOT the softmax scores.
    This divides the confidence outputs into equally-sized interval bins.
    In each bin, we compute the confidence gap:
    bin_gap = | avg_confidence_in_bin - accuracy_in_bin |
    We then return a weighted average of the gaps, based on the number
    of samples in each bin
    """
    def __init__(self, n_bins: int = 10):
        """
        n_bins (int): number of confidence interval bins
        """
        super(_ECELoss, self).__init__()
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        self.bin_lowers = bin_boundaries[:-1]
        self.bin_uppers = bin_boundaries[1:]

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, float]:
        softmaxes = F.softmax(logits, dim=1)
        confidences, predictions = torch.max(softmaxes, 1)
        accuracies = predictions.eq(labels)

        ece = torch.zeros(1, device=logits.device)
        mce = []
        
        for bin_lower, bin_upper in zip(self.bin_lowers, self.bin_uppers):
            # Calculated |confidence - accuracy| in each bin
            in_bin = confidences.gt(bin_lower.item()) * confidences.le(bin_upper.item())
            prop_in_bin = in_bin.float().mean()
            
            if prop_in_bin.item() > 0:
                accuracy_in_bin = accuracies[in_bin].float().mean()
                avg_confidence_in_bin = confidences[in_bin].mean()
                ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
                mce.append(torch.abs(avg_confidence_in_bin - accuracy_in_bin))
        
        mce.sort()
        mce_value = mce[-1].item() if len(mce) > 0 else 0.0
        return ece.item(), mce_value


class Top_ECELoss(nn.Module):
    """
    Top-class ECE calculation
    """
    def __init__(self, n_bins: int = 10):
        """
        n_bins (int): number of confidence interval bins
        """
        super(Top_ECELoss, self).__init__()
        bin_boundaries = torch.linspace(0, 1, n_bins + 1)
        self.bin_lowers = bin_boundaries[:-1]
        self.bin_uppers = bin_boundaries[1:]

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> float:
        softmaxes = F.softmax(logits, dim=1)
        confidences, predictions = torch.max(softmaxes, 1)
        accuracies = predictions.eq(labels)
        predicted_labels = torch.unique(predictions).tolist()
        num_data = len(predictions)
        index_per_class = {label: (predictions == label).nonzero(as_tuple=True)[0] for label in predicted_labels}

        ece = torch.zeros(1, device=logits.device)
        for bin_lower, bin_upper in zip(self.bin_lowers, self.bin_uppers):
            for label in predicted_labels:
                index = index_per_class[label]
                in_bin = confidences[index].gt(bin_lower.item()) * confidences[index].le(bin_upper.item())
                prop_in_bin = in_bin.float().sum()/num_data
                
                if prop_in_bin.item() > 0:
                    accuracy_in_bin = accuracies[index][in_bin].float().mean()
                    avg_confidence_in_bin = confidences[index][in_bin].mean()
                    ece += torch.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
        
        return ece.item()


def brier_score(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """
    Calculate the Brier score for multi-class classification.
    """
    n_classes = logits.size(1)
    true_one_hot = F.one_hot(labels, num_classes=n_classes).to(torch.float32)
    probs = F.softmax(logits, dim=1)
    squared_diff = (probs - true_one_hot) ** 2
    score = squared_diff.mean()
    return score.item()


def compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Computes the average accuracy."""
    acc = (torch.argmax(logits, dim=1) == targets).float().sum().item() / len(targets)
    return acc


def calculate_ece_numpy(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Calculate Expected Calibration Error using numpy arrays.
    
    Args:
        y_true: True labels (0 or 1 for binary, class indices for multi-class)
        y_prob: Predicted probabilities for the positive class (binary) or max probabilities (multi-class)
        n_bins: Number of bins for calibration assessment
    
    Returns:
        ECE score
    """
    # Ensure inputs are numpy arrays
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    
    # Create bins
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]
    
    ece = 0.0
    
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        # Find samples in this bin
        in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper)
        
        if np.sum(in_bin) > 0:
            # Calculate accuracy and confidence in this bin
            accuracy_in_bin = np.mean(y_true[in_bin])
            confidence_in_bin = np.mean(y_prob[in_bin])
            
            # Weight by proportion of samples in bin
            prop_in_bin = np.mean(in_bin)
            ece += np.abs(confidence_in_bin - accuracy_in_bin) * prop_in_bin
    
    return ece