#!/usr/bin/env python3
"""
MD OOD evaluation script for MTS2
Supports:
- Multiple experimental configurations (57, 56+1, 55+2, 54+3)
- Random subject selection
- Multiple trials for statistical significance
- All methods: vanilla, oracle, thermometer, MD, MD_linear_MD
"""

import sys
import os
import json
import pickle
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
import argparse
import logging
import random
from datetime import datetime

# Add current directory to Python path to access src
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from src.training import ModelEvaluator
from src.md_training import MDTrainer
from src.utils import setup_logging, get_device
from src.evaluation import MetricsCalculator


class MDOODEvaluator:
    """MD OOD evaluator with random selection and multiple trials"""
    
    def __init__(self, features_dir: str, output_dir: str, device: str, seed: int = 42):
        self.features_dir = Path(features_dir)
        self.output_dir = Path(output_dir)
        self.device = device
        self.seed = seed
        random.seed(seed)
        np.random.seed(seed)
        
        self.evaluator = ModelEvaluator(device)
        self.md_trainer = MDTrainer(device)
        self.metrics_calc = MetricsCalculator()
        
        # Create output directories
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Load configuration
        self._load_configuration()
        
        # Load all features
        self.features = self._load_all_features()
        
    def _load_configuration(self):
        """Load configuration from features directory"""
        config_path = self.features_dir / "config.json"
        
        if not config_path.exists():
            # Try alternative locations
            config_path = self.features_dir.parent / "config.json"
            if not config_path.exists():
                raise FileNotFoundError(f"Config file not found in {self.features_dir} or its parent")
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.subjects = self.config.get('subjects', [])
        self.total_subjects = self.config.get('total_subjects', len(self.subjects))
        
        logging.info(f"Loaded configuration: {len(self.subjects)} subjects")
        
    def _load_all_features(self) -> Dict[str, Any]:
        """Load train, val, and test features"""
        features = {}
        for split in ['train', 'val', 'test']:
            feature_path = self.features_dir / f"{split}_features.pkl"
            if feature_path.exists():
                with open(feature_path, 'rb') as f:
                    data = pickle.load(f)
                features[split] = {
                    'features': data['features'].float(),
                    'labels': data['labels'],
                    'logits': data['logits'].float(),
                    'domain_ids': data['domain_ids'],
                    'subjects': data['subjects']
                }
                logging.info(f"Loaded {split} features: {len(features[split]['labels'])} samples")
            else:
                logging.warning(f"Feature file not found: {feature_path}")
        return features
    
    def _get_vanilla_performance(self, test_logits, test_labels):
        """Get vanilla performance without any calibration"""
        import torch
        import torch.nn.functional as F
        
        # Convert logits to probabilities
        probs = F.softmax(torch.from_numpy(test_logits), dim=-1)
        preds = torch.argmax(probs, dim=-1)
        
        # Calculate accuracy
        accuracy = (preds == torch.from_numpy(test_labels)).float().mean().item()
        
        # Calculate ECE - use max probability for each sample
        max_probs = torch.max(probs, dim=-1)[0]
        correct_preds = (preds == torch.from_numpy(test_labels)).float()
        
        ece = self.metrics_calc.calculate_ece(correct_preds.numpy(), max_probs.numpy())
        
        return accuracy, ece
    
    def _split_features_by_subject(self, data_dict: Dict, target_subjects: List[str]) -> Tuple:
        """Split features by subject"""
        import torch
        
        features = data_dict['features']
        labels = data_dict['labels']
        logits = data_dict['logits']
        domain_ids = data_dict['domain_ids']
        subjects = data_dict['subjects']
        
        # Create mask for target subjects
        mask = np.array([s in target_subjects for s in subjects])
        
        # Filter data
        filtered_features = features[mask]
        filtered_labels = labels[mask]
        filtered_logits = logits[mask]
        filtered_domain_ids = domain_ids[mask]
        filtered_subjects = [subjects[i] for i in range(len(subjects)) if mask[i]]
        
        return filtered_features, filtered_labels, filtered_logits, filtered_domain_ids, filtered_subjects
    
    def run_57_baseline(self, trial_num: int = 0) -> Dict[str, Any]:
        """Run baseline: 57 train, 57 test (all InD)"""
        logging.info(f"Running 57 baseline (all InD) - Trial {trial_num}...")
        
        results = {}
        
        # Only evaluate on test set (not val)
        data_type = 'test'
        
        # Get data
        train_data = (
            self.features['train']['features'],
            self.features['train']['labels'],
            self.features['train']['logits'],
            self.features['train']['domain_ids'],
            self.features['train']['subjects']
        )
        
        eval_data = (
            self.features[data_type]['features'],
            self.features[data_type]['labels'],
            self.features[data_type]['logits'],
            self.features[data_type]['domain_ids'],
            self.features[data_type]['subjects']
        )
        
        output_subdir = self.output_dir / "57_baseline" / f"trial_{trial_num}" / data_type
        output_subdir.mkdir(parents=True, exist_ok=True)
            
        # Get vanilla performance (no calibration)
        vanilla_acc, vanilla_ece = self._get_vanilla_performance(
            eval_data[2].numpy(), eval_data[1].numpy()
        )
        
        # Run vanilla and oracle methods
        model_results = self.evaluator.compare_models(
            train_data, eval_data, eval_data,
            str(output_subdir / "standard"),
            num_epochs=20
        )
        
        # Run original thermometer method
        original_thermometer_results = self.md_trainer.train_original_thermometer(
            train_data, eval_data, eval_data,
            str(output_subdir / "original_thermometer"),
            num_epochs=20
        )
        
        # Run MD method
        MD_MLP_results = self.md_trainer.train_with_subject_temperature_regression(
            train_data, eval_data, eval_data,
            str(output_subdir / "MD"),
            num_epochs=20
        )
        
        # Run linear regression MD method
        MD_linear_results = self.md_trainer.train_with_MD_linear_regression(
            train_data, eval_data, eval_data,
            str(output_subdir / "MD_linear"),
            num_epochs=20
        )
        
        results = {
            'InD': {
                'vanilla': {
                    'accuracy': vanilla_acc,
                    'ece': vanilla_ece
                },
                'oracle': {
                    'accuracy': model_results['oracle']['accuracy'],
                    'ece': model_results['oracle']['ece'],
                    'temperature': model_results['oracle']['temperature']
                },
                'thermometer': {
                    'accuracy': original_thermometer_results['test_accuracy'],
                    'ece': original_thermometer_results['test_ece']
                },
                'MD': {
                    'accuracy': MD_MLP_results['final_results']['accuracy'],
                    'ece': MD_MLP_results['final_results']['ece']
                },
                'MD_linear_MD': {
                    'accuracy': MD_linear_results['accuracy'],
                    'ece': MD_linear_results['ece']
                }
            }
        }
        
        logging.info(f"57 baseline - Trial {trial_num} complete")
        return results
    
    def run_56_plus_1(self, trial_num: int = 0, excluded_subject: str = None) -> Dict[str, Any]:
        """Run 56+1 setup: 56 train, 1 OOD test, 56 InD test"""
        if excluded_subject is None:
            # Randomly select subject to exclude
            excluded_subject = random.choice(self.subjects)
        
        logging.info(f"Running 56+1 setup (excluding {excluded_subject} as OOD) - Trial {trial_num}...")
        
        # Split subjects
        train_subjects = [s for s in self.subjects if s != excluded_subject]
        ood_subjects = [excluded_subject]
        
        results = {}
        
        # Only evaluate on test set (not val)
        data_type = 'test'
        
        # Split features
        train_features, train_labels, train_logits, train_domain_ids, train_subjects_list = self._split_features_by_subject(
            self.features['train'], train_subjects
        )
        
        ood_features, ood_labels, ood_logits, ood_domain_ids, ood_subjects_list = self._split_features_by_subject(
            self.features[data_type], ood_subjects
        )
        
        ind_features, ind_labels, ind_logits, ind_domain_ids, ind_subjects_list = self._split_features_by_subject(
            self.features[data_type], train_subjects
        )
        
        # Train data (56 subjects)
        train_data = (train_features, train_labels, train_logits, train_domain_ids, train_subjects_list)
        
        # OOD data (1 subject)
        ood_data = (ood_features, ood_labels, ood_logits, ood_domain_ids, ood_subjects_list)
        
        # InD data (56 subjects)
        ind_data = (ind_features, ind_labels, ind_logits, ind_domain_ids, ind_subjects_list)
        
        # Output directories
        output_subdir = self.output_dir / "56_plus_1" / f"trial_{trial_num}" / excluded_subject / data_type
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        # Get vanilla performance for InD and OOD
        vanilla_ind_acc, vanilla_ind_ece = self._get_vanilla_performance(
            ind_data[2].numpy(), ind_data[1].numpy()
        )
        vanilla_ood_acc, vanilla_ood_ece = self._get_vanilla_performance(
            ood_data[2].numpy(), ood_data[1].numpy()
        )
        
        # Train all models on InD
        model_results = self.evaluator.compare_models(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "standard"),
            num_epochs=20
        )
        
        # Train original thermometer on InD
        original_thermometer_results = self.md_trainer.train_original_thermometer(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "original_thermometer"),
            num_epochs=20
        )
        
        MD_MLP_results_ind = self.md_trainer.train_with_subject_temperature_regression(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "MD"),
            num_epochs=20
        )
        
        # Evaluate on OOD using compare_models
        ood_results = self.evaluator.compare_models(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "standard"),
            num_epochs=20
        )
        
        MD_MLP_results_ood = self.md_trainer.train_with_subject_temperature_regression(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "MD"),
            num_epochs=20
        )
        
        # Linear regression MD method
        MD_linear_results_ind = self.md_trainer.train_with_MD_linear_regression(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "MD_linear_MD"),
            num_epochs=20
        )
        
        MD_linear_results_ood = self.md_trainer.train_with_MD_linear_regression(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "MD_linear_MD"),
            num_epochs=20
        )
        
        results = {
            'excluded_subject': excluded_subject,
            'InD': {
                'vanilla': {
                    'accuracy': vanilla_ind_acc,
                    'ece': vanilla_ind_ece
                },
                'oracle': {
                    'accuracy': model_results['oracle']['accuracy'],
                    'ece': model_results['oracle']['ece'],
                    'temperature': model_results['oracle']['temperature']
                },
                'thermometer': {
                    'accuracy': original_thermometer_results['test_accuracy'],
                    'ece': original_thermometer_results['test_ece']
                },
                'MD': {
                    'accuracy': MD_MLP_results_ind['final_results']['accuracy'],
                    'ece': MD_MLP_results_ind['final_results']['ece']
                },
                'MD_linear_MD': {
                    'accuracy': MD_linear_results_ind['accuracy'],
                    'ece': MD_linear_results_ind['ece']
                }
            },
            'OOD': {
                'vanilla': {
                    'accuracy': vanilla_ood_acc,
                    'ece': vanilla_ood_ece
                },
                'oracle': {
                    'accuracy': ood_results['oracle']['accuracy'],
                    'ece': ood_results['oracle']['ece'],
                    'temperature': ood_results['oracle']['temperature']
                },
                'thermometer': {
                    'accuracy': ood_results['thermometer_global']['accuracy'],
                    'ece': ood_results['thermometer_global']['ece']
                },
                'MD': {
                    'accuracy': MD_MLP_results_ood['final_results']['accuracy'],
                    'ece': MD_MLP_results_ood['final_results']['ece']
                },
                'MD_linear_MD': {
                    'accuracy': MD_linear_results_ood['accuracy'],
                    'ece': MD_linear_results_ood['ece']
                }
            }
        }
        
        logging.info(f"56+1 setup - Trial {trial_num} complete")
        return results
    
    def run_55_plus_2(self, trial_num: int = 0, excluded_subjects: List[str] = None) -> Dict[str, Any]:
        """Run 55+2 setup: 55 train, 2 OOD test, 55 InD test"""
        if excluded_subjects is None:
            # Randomly select 2 subjects to exclude
            excluded_subjects = random.sample(self.subjects, 2)
        
        logging.info(f"Running 55+2 setup (excluding {excluded_subjects} as OOD) - Trial {trial_num}...")
        
        # Split subjects
        train_subjects = [s for s in self.subjects if s not in excluded_subjects]
        ood_subjects = excluded_subjects
        
        results = {}
        
        # Only evaluate on test set (not val)
        data_type = 'test'
        
        # Split features
        train_features, train_labels, train_logits, train_domain_ids, train_subjects_list = self._split_features_by_subject(
            self.features['train'], train_subjects
        )
        
        ood_features, ood_labels, ood_logits, ood_domain_ids, ood_subjects_list = self._split_features_by_subject(
            self.features[data_type], ood_subjects
        )
        
        ind_features, ind_labels, ind_logits, ind_domain_ids, ind_subjects_list = self._split_features_by_subject(
            self.features[data_type], train_subjects
        )
        
        # Train data (55 subjects)
        train_data = (train_features, train_labels, train_logits, train_domain_ids, train_subjects_list)
        
        # OOD data (2 subjects)
        ood_data = (ood_features, ood_labels, ood_logits, ood_domain_ids, ood_subjects_list)
        
        # InD data (55 subjects)
        ind_data = (ind_features, ind_labels, ind_logits, ind_domain_ids, ind_subjects_list)
        
        # Output directories
        excluded_key = "_".join(excluded_subjects)
        output_subdir = self.output_dir / "55_plus_2" / f"trial_{trial_num}" / excluded_key / data_type
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        # Get vanilla performance for InD and OOD
        vanilla_ind_acc, vanilla_ind_ece = self._get_vanilla_performance(
            ind_data[2].numpy(), ind_data[1].numpy()
        )
        vanilla_ood_acc, vanilla_ood_ece = self._get_vanilla_performance(
            ood_data[2].numpy(), ood_data[1].numpy()
        )
        
        # Train all models on InD
        model_results = self.evaluator.compare_models(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "standard"),
            num_epochs=20
        )
        
        # Train original thermometer on InD
        original_thermometer_results = self.md_trainer.train_original_thermometer(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "original_thermometer"),
            num_epochs=20
        )
        
        MD_MLP_results_ind = self.md_trainer.train_with_subject_temperature_regression(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "MD"),
            num_epochs=20
        )
        
        # Evaluate on OOD using compare_models
        ood_results = self.evaluator.compare_models(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "standard"),
            num_epochs=20
        )
        
        MD_MLP_results_ood = self.md_trainer.train_with_subject_temperature_regression(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "MD"),
            num_epochs=20
        )
        
        # Linear regression MD method
        MD_linear_results_ind = self.md_trainer.train_with_MD_linear_regression(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "MD_linear_MD"),
            num_epochs=20
        )
        
        MD_linear_results_ood = self.md_trainer.train_with_MD_linear_regression(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "MD_linear_MD"),
            num_epochs=20
        )
        
        results = {
            'excluded_subjects': excluded_subjects,
            'InD': {
                'vanilla': {
                    'accuracy': vanilla_ind_acc,
                    'ece': vanilla_ind_ece
                },
                'oracle': {
                    'accuracy': model_results['oracle']['accuracy'],
                    'ece': model_results['oracle']['ece'],
                    'temperature': model_results['oracle']['temperature']
                },
                'thermometer': {
                    'accuracy': original_thermometer_results['test_accuracy'],
                    'ece': original_thermometer_results['test_ece']
                },
                'MD': {
                    'accuracy': MD_MLP_results_ind['final_results']['accuracy'],
                    'ece': MD_MLP_results_ind['final_results']['ece']
                },
                'MD_linear_MD': {
                    'accuracy': MD_linear_results_ind['accuracy'],
                    'ece': MD_linear_results_ind['ece']
                }
            },
            'OOD': {
                'vanilla': {
                    'accuracy': vanilla_ood_acc,
                    'ece': vanilla_ood_ece
                },
                'oracle': {
                    'accuracy': ood_results['oracle']['accuracy'],
                    'ece': ood_results['oracle']['ece'],
                    'temperature': ood_results['oracle']['temperature']
                },
                'thermometer': {
                    'accuracy': ood_results['thermometer_global']['accuracy'],
                    'ece': ood_results['thermometer_global']['ece']
                },
                'MD': {
                    'accuracy': MD_MLP_results_ood['final_results']['accuracy'],
                    'ece': MD_MLP_results_ood['final_results']['ece']
                },
                'MD_linear_MD': {
                    'accuracy': MD_linear_results_ood['accuracy'],
                    'ece': MD_linear_results_ood['ece']
                }
            }
        }
        
        logging.info(f"55+2 setup - Trial {trial_num} complete")
        return results
    
    def run_54_plus_3(self, trial_num: int = 0, excluded_subjects: List[str] = None) -> Dict[str, Any]:
        """Run 54+3 setup: 54 train, 3 OOD test, 54 InD test"""
        if excluded_subjects is None:
            # Randomly select 3 subjects to exclude
            excluded_subjects = random.sample(self.subjects, 3)
        
        logging.info(f"Running 54+3 setup (excluding {excluded_subjects} as OOD) - Trial {trial_num}...")
        
        # Split subjects
        train_subjects = [s for s in self.subjects if s not in excluded_subjects]
        ood_subjects = excluded_subjects
        
        results = {}
        
        # Only evaluate on test set (not val)
        data_type = 'test'
        
        # Split features
        train_features, train_labels, train_logits, train_domain_ids, train_subjects_list = self._split_features_by_subject(
            self.features['train'], train_subjects
        )
        
        ood_features, ood_labels, ood_logits, ood_domain_ids, ood_subjects_list = self._split_features_by_subject(
            self.features[data_type], ood_subjects
        )
        
        ind_features, ind_labels, ind_logits, ind_domain_ids, ind_subjects_list = self._split_features_by_subject(
            self.features[data_type], train_subjects
        )
        
        # Train data (54 subjects)
        train_data = (train_features, train_labels, train_logits, train_domain_ids, train_subjects_list)
        
        # OOD data (3 subjects)
        ood_data = (ood_features, ood_labels, ood_logits, ood_domain_ids, ood_subjects_list)
        
        # InD data (54 subjects)
        ind_data = (ind_features, ind_labels, ind_logits, ind_domain_ids, ind_subjects_list)
        
        # Output directories
        excluded_key = "_".join(excluded_subjects)
        output_subdir = self.output_dir / "54_plus_3" / f"trial_{trial_num}" / excluded_key / data_type
        output_subdir.mkdir(parents=True, exist_ok=True)
        
        # Get vanilla performance for InD and OOD
        vanilla_ind_acc, vanilla_ind_ece = self._get_vanilla_performance(
            ind_data[2].numpy(), ind_data[1].numpy()
        )
        vanilla_ood_acc, vanilla_ood_ece = self._get_vanilla_performance(
            ood_data[2].numpy(), ood_data[1].numpy()
        )
        
        # Train all models on InD
        model_results = self.evaluator.compare_models(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "standard"),
            num_epochs=20
        )
        
        # Train original thermometer on InD
        original_thermometer_results = self.md_trainer.train_original_thermometer(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "original_thermometer"),
            num_epochs=20
        )
        
        MD_MLP_results_ind = self.md_trainer.train_with_subject_temperature_regression(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "MD"),
            num_epochs=20
        )
        
        # Evaluate on OOD using compare_models
        ood_results = self.evaluator.compare_models(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "standard"),
            num_epochs=20
        )
        
        MD_MLP_results_ood = self.md_trainer.train_with_subject_temperature_regression(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "MD"),
            num_epochs=20
        )
        
        # Linear regression MD method
        MD_linear_results_ind = self.md_trainer.train_with_MD_linear_regression(
            train_data, ind_data, ind_data,
            str(output_subdir / "InD" / "MD_linear_MD"),
            num_epochs=20
        )
        
        MD_linear_results_ood = self.md_trainer.train_with_MD_linear_regression(
            train_data, ood_data, ood_data,
            str(output_subdir / "OOD" / "MD_linear_MD"),
            num_epochs=20
        )
        
        results = {
            'excluded_subjects': excluded_subjects,
            'InD': {
                'vanilla': {
                    'accuracy': vanilla_ind_acc,
                    'ece': vanilla_ind_ece
                },
                'oracle': {
                    'accuracy': model_results['oracle']['accuracy'],
                    'ece': model_results['oracle']['ece'],
                    'temperature': model_results['oracle']['temperature']
                },
                'thermometer': {
                    'accuracy': original_thermometer_results['test_accuracy'],
                    'ece': original_thermometer_results['test_ece']
                },
                'MD': {
                    'accuracy': MD_MLP_results_ind['final_results']['accuracy'],
                    'ece': MD_MLP_results_ind['final_results']['ece']
                },
                'MD_linear_MD': {
                    'accuracy': MD_linear_results_ind['accuracy'],
                    'ece': MD_linear_results_ind['ece']
                }
            },
            'OOD': {
                'vanilla': {
                    'accuracy': vanilla_ood_acc,
                    'ece': vanilla_ood_ece
                },
                'oracle': {
                    'accuracy': ood_results['oracle']['accuracy'],
                    'ece': ood_results['oracle']['ece'],
                    'temperature': ood_results['oracle']['temperature']
                },
                'thermometer': {
                    'accuracy': ood_results['thermometer_global']['accuracy'],
                    'ece': ood_results['thermometer_global']['ece']
                },
                'MD': {
                    'accuracy': MD_MLP_results_ood['final_results']['accuracy'],
                    'ece': MD_MLP_results_ood['final_results']['ece']
                },
                'MD_linear_MD': {
                    'accuracy': MD_linear_results_ood['accuracy'],
                    'ece': MD_linear_results_ood['ece']
                }
            }
        }
        
        logging.info(f"54+3 setup - Trial {trial_num} complete")
        return results
    
    def run_multiple_trials(self, num_trials: int = 3) -> Dict[str, Any]:
        """Run multiple trials for each configuration"""
        all_results = {}
        
        # Run 57 baseline for multiple trials
        all_results['57_baseline'] = {}
        for trial in range(num_trials):
            all_results['57_baseline'][f'trial_{trial}'] = self.run_57_baseline(trial)
        
        # Run 56+1 for multiple trials with different excluded subjects
        all_results['56_plus_1'] = {}
        for trial in range(num_trials):
            all_results['56_plus_1'][f'trial_{trial}'] = self.run_56_plus_1(trial)
        
        # Run 55+2 for multiple trials with different excluded subject pairs
        all_results['55_plus_2'] = {}
        for trial in range(num_trials):
            all_results['55_plus_2'][f'trial_{trial}'] = self.run_55_plus_2(trial)
        
        # Run 54+3 for multiple trials with different excluded subject triplets
        all_results['54_plus_3'] = {}
        for trial in range(num_trials):
            all_results['54_plus_3'][f'trial_{trial}'] = self.run_54_plus_3(trial)
        
        return all_results
    
    def save_results(self, results: Dict[str, Any]):
        """Save results to JSON"""
        results_path = self.output_dir / "md_ood_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        logging.info(f"Results saved to: {results_path}")


def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Run MD OOD evaluation for MTS2")
    parser.add_argument('--features_dir', required=True, help="Directory containing features")
    parser.add_argument('--output_dir', required=True, help="Output directory for results")
    parser.add_argument('--config', choices=['57', '56+1', '55+2', '54+3', 'all'], default='all',
                       help="Which configuration to run")
    parser.add_argument('--num_trials', type=int, default=10, help="Number of trials for statistical significance")
    parser.add_argument('--seed', type=int, default=42, help="Random seed")
    parser.add_argument('--exclude_subjects', nargs='+', help="Subjects to exclude for OOD")
    parser.add_argument('--num_epochs', type=int, default=20, help="Number of training epochs")
    parser.add_argument('--log_level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    setup_logging(args.log_level)
    
    # Get device
    device = get_device()
    
    # Initialize evaluator
    evaluator = MDOODEvaluator(args.features_dir, args.output_dir, device, args.seed)
    
    # Record start time
    start_time = datetime.now()
    logging.info(f"Starting MD OOD evaluation at {start_time}")
    logging.info(f"Configuration: {args.config}, Trials: {args.num_trials}, Seed: {args.seed}")
    
    # Run specified configuration
    if args.config == '57':
        results = {'57_baseline': {}}
        for trial in range(args.num_trials):
            results['57_baseline'][f'trial_{trial}'] = evaluator.run_57_baseline(trial)
    elif args.config == '56+1':
        results = {'56_plus_1': {}}
        for trial in range(args.num_trials):
            results['56_plus_1'][f'trial_{trial}'] = evaluator.run_56_plus_1(trial)
    elif args.config == '55+2':
        results = {'55_plus_2': {}}
        for trial in range(args.num_trials):
            results['55_plus_2'][f'trial_{trial}'] = evaluator.run_55_plus_2(trial)
    elif args.config == '54+3':
        results = {'54_plus_3': {}}
        for trial in range(args.num_trials):
            results['54_plus_3'][f'trial_{trial}'] = evaluator.run_54_plus_3(trial)
    else:  # all
        results = evaluator.run_multiple_trials(args.num_trials)
    
    # Save results
    evaluator.save_results(results)
    
    # Calculate elapsed time
    elapsed_time = datetime.now() - start_time
    logging.info(f"MD OOD evaluation complete!")
    logging.info(f"Results saved to: {args.output_dir}")
    logging.info(f"Total time: {elapsed_time}")


if __name__ == "__main__":
    main()