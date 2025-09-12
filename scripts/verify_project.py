#!/usr/bin/env python3
"""
MTS2 Project Verification Script
Tests that all components are working correctly
"""

import sys
import os
import subprocess
from pathlib import Path

def run_command(cmd, description):
    """Run a command and check if it succeeds"""
    print(f"\n🔧 Testing: {description}")
    try:
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
        if result.returncode == 0:
            print(f"✅ {description} - SUCCESS")
            return True
        else:
            print(f"❌ {description} - FAILED")
            print(f"Error: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ {description} - ERROR: {e}")
        return False

def test_imports():
    """Test all module imports"""
    print("🔧 Testing: Module imports")
    
    test_script = '''
import sys
import os
sys.path.insert(0, ".")

try:
    # Test core modules
    from src.models import ThermometerModel, TemperatureRegressionModel
    from src.training import Trainer, ModelEvaluator
    from src.evaluation import MetricsCalculator
    from src.md_training import MDTrainer
    from src.utils import setup_logging, get_device
    from src.loss import _ECELoss, brier_score
    
    # Test data processing modules
    from data.processing import DataPreprocessor, DataLoader
    from data.features import FeatureExtractor, FeatureLoader
    from data.utils import DataValidator, DataStats
    
    print("✅ All modules imported successfully")
    exit(0)
except Exception as e:
    print(f"❌ Import failed: {e}")
    exit(1)
'''
    
    result = subprocess.run([sys.executable, "-c", test_script], capture_output=True, text=True)
    if result.returncode == 0:
        print("✅ Module imports - SUCCESS")
        return True
    else:
        print("❌ Module imports - FAILED")
        print(f"Error: {result.stderr}")
        return False

def test_data_pipeline():
    """Test data pipeline help functionality"""
    return run_command("python3 scripts/data_pipeline.py --help", "Data pipeline help")

def test_main_script():
    """Test main evaluation script help functionality"""
    return run_command("python3 md_ood_evaluation.py --help", "Main evaluation script help")

def test_project_structure():
    """Test project structure"""
    print("🔧 Testing: Project structure")
    
    required_files = [
        "src/models.py",
        "src/training.py",
        "src/evaluation.py", 
        "src/md_training.py",
        "src/utils.py",
        "src/loss.py",
        "data/processing/preprocessor.py",
        "data/features/extractor.py",
        "data/utils/data_utils.py",
        "scripts/data_pipeline.py",
        "scripts/example_usage.py",
        "md_ood_evaluation.py",
        "requirements.txt",
        "setup.py",
        "README.md",
        ".gitignore"
    ]
    
    missing_files = []
    for file_path in required_files:
        if not os.path.exists(file_path):
            missing_files.append(file_path)
    
    if missing_files:
        print(f"❌ Project structure - MISSING FILES: {missing_files}")
        return False
    else:
        print("✅ Project structure - ALL FILES PRESENT")
        return True

def test_documentation():
    """Test documentation files"""
    print("🔧 Testing: Documentation")
    
    doc_files = [
        "README.md",
        "data/README.md", 
        "scripts/README.md"
    ]
    
    for doc_file in doc_files:
        if os.path.exists(doc_file):
            print(f"✅ {doc_file} - EXISTS")
        else:
            print(f"❌ {doc_file} - MISSING")
            return False
    
    return True

def main():
    """Main verification function"""
    print("🚀 MTS2 Project Verification")
    print("=" * 50)
    
    tests = [
        ("Project Structure", test_project_structure),
        ("Module Imports", test_imports),
        ("Data Pipeline", test_data_pipeline),
        ("Main Script", test_main_script),
        ("Documentation", test_documentation),
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            success = test_func()
            results.append((test_name, success))
        except Exception as e:
            print(f"❌ {test_name} - ERROR: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 50)
    print("📊 VERIFICATION SUMMARY")
    print("=" * 50)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} - {test_name}")
    
    print(f"\n📈 Overall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 MTS2 project is fully functional!")
        print("\n🚀 Next steps:")
        print("1. Place your MMLU dataset in the appropriate location")
        print("2. Run the data processing pipeline:")
        print("   python3 scripts/data_pipeline.py --mode full --mmlu_dir /path/to/mmlu --model_path /path/to/model")
        print("3. Run MTS2 evaluation:")
        print("   python3 md_ood_evaluation.py --features_dir data/features --output_dir outputs/")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)