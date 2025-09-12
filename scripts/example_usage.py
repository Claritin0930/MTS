#!/usr/bin/env python3
"""
Example usage script for MTS2
Demonstrates how to run different evaluation configurations
"""

import os
import sys
import subprocess
from pathlib import Path

def run_example():
    """Run example MTS2 evaluation"""
    
    print("=== MTS2 Usage Examples ===\n")
    
    # Check if features directory exists
    features_dir = Path("data/features")
    if not features_dir.exists():
        print("❌ Features directory not found!")
        print("Please place your feature files in data/features/ directory")
        print("Required files:")
        print("  - train_features.pkl")
        print("  - val_features.pkl") 
        print("  - test_features.pkl")
        print("  - config.json")
        return
    
    print("✅ Features directory found")
    
    # Example commands
    examples = [
        {
            "name": "Run all configurations with 3 trials",
            "command": "python3 md_ood_evaluation.py --features_dir data/features --output_dir outputs/ --config all --num_trials 3"
        },
        {
            "name": "Run only 57 baseline configuration",
            "command": "python3 md_ood_evaluation.py --features_dir data/features --output_dir outputs/ --config 57 --num_trials 5"
        },
        {
            "name": "Run 56+1 configuration with specific excluded subjects",
            "command": "python3 md_ood_evaluation.py --features_dir data/features --output_dir outputs/ --config 56+1 --exclude_subjects subject1 subject2"
        },
        {
            "name": "Run with debug logging",
            "command": "python3 md_ood_evaluation.py --features_dir data/features --output_dir outputs/ --config 55+2 --log_level DEBUG"
        }
    ]
    
    print("\n📋 Example commands:")
    for i, example in enumerate(examples, 1):
        print(f"\n{i}. {example['name']}:")
        print(f"   {example['command']}")
    
    print("\n💡 Tips:")
    print("  - Use --help to see all available options")
    print("  - Adjust --num_epochs based on your dataset size")
    print("  - Use --seed for reproducible results")
    print("  - Results will be saved in outputs/md_ood_results.json")

if __name__ == "__main__":
    run_example()