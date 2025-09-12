# MTS2: Multi-domain Temperature Scaling v2

A comprehensive implementation of temperature scaling methods for model calibration across multiple domains, featuring advanced OOD evaluation capabilities.

## 🚀 Features

- **Complete Data Pipeline**: MMLU preprocessing and feature extraction
- **Multiple Calibration Methods**: Vanilla, Oracle, Thermometer, MD, MD_Linear
- **Advanced OOD Evaluation**: 57, 56+1, 55+2, 54+3 configurations
- **Statistical Robustness**: Multiple trials with random subject selection
- **Comprehensive Analysis**: Detailed metrics and visualizations
- **Production Ready**: Clean, well-documented, and easy to use

## 📊 Supported Methods

1. **Vanilla**: No calibration (baseline)
2. **Oracle**: Optimal temperature scaling
3. **Thermometer**: Global thermometer method
4. **MD**: Multi-domain with MLP regression
5. **MD_Linear**: Multi-domain with linear regression


## 📁 Project Structure

```
MTS2/
├── src/                          # Core source code
│   ├── __init__.py
│   ├── models.py                  # Model architectures
│   ├── training.py                # Training logic
│   ├── md_training.py            # Multi-domain training
│   ├── evaluation.py             # Evaluation metrics
│   ├── loss.py                   # Loss functions
│   └── utils.py                  # Utilities and helpers
├── data/                         # Data processing modules
│   ├── processing/               # MMLU data preprocessing
│   │   ├── preprocessor.py       # Data preprocessing logic
│   │   └── __init__.py
│   ├── features/                 # Feature extraction
│   │   ├── extractor.py          # Feature extraction logic
│   │   └── __init__.py
│   ├── utils/                    # Data utilities
│   │   ├── data_utils.py         # Common data utilities
│   │   └── __init__.py
│   ├── features/                 # Feature files (to be populated)
│   └── processed/                # Processed data (to be populated)
├── scripts/                      # Main scripts
│   ├── md_ood_evaluation.py      # Main evaluation script
│   ├── data_pipeline.py          # Complete data processing pipeline
│   └── example_usage.py          # Usage examples
├── outputs/                      # Output directory
│   ├── results/                  # Experiment results
│   └── models/                   # Trained models
├── tests/                        # Unit tests
├── docs/                         # Documentation
├── requirements.txt              # Python dependencies
├── setup.py                      # Package setup
├── README.md                     # This file
└── .gitignore                    # Git ignore rules
```

## 📊 Configurations

### 57 Baseline
- 57 subjects training, 57 subjects testing (all InD)
- Baseline performance measurement

### 56+1 Setup
- 56 subjects training, 1 subject OOD testing, 56 subjects InD testing
- Evaluates generalization to unseen domains

### 55+2 Setup
- 55 subjects training, 2 subjects OOD testing, 55 subjects InD testing
- Tests robustness with multiple OOD domains

### 54+3 Setup
- 54 subjects training, 3 subjects OOD testing, 54 subjects InD testing
- Stress tests with significant domain shift

## 🔄 Data Processing Pipeline

MTS2 includes a complete data processing pipeline that handles MMLU dataset from raw data to extracted features:

### Data Processing Steps

1. **MMLU Preprocessing**: Convert raw MMLU arrow files to processed JSONL format
2. **Feature Extraction**: Extract features from language models using 5-shot prompting
3. **Data Validation**: Ensure data integrity and format correctness

### Usage Examples

#### Complete Pipeline
```bash
# Run complete data processing pipeline
python3 scripts/data_pipeline.py --mode full \
    --mmlu_dir /path/to/mmlu \
    --model_path /path/to/model \
    --features_dir data/features \
    --batch_size 1
```

#### Individual Steps
```bash
# Preprocess MMLU data only
python3 scripts/data_pipeline.py --mode preprocess \
    --mmlu_dir /path/to/mmlu \
    --data_dir data/processed

# Extract features only
python3 scripts/data_pipeline.py --mode extract \
    --model_path /path/to/model \
    --data_dir data/processed \
    --features_dir data/features

# Validate setup
python3 scripts/data_pipeline.py --mode validate \
    --features_dir data/features
```

### Required Data Structure

After running the data pipeline, you should have:

```
data/
├── processed/                   # Processed MMLU data
│   ├── train.jsonl              # Training samples
│   ├── val.jsonl                # Validation samples
│   ├── test.jsonl               # Test samples
│   ├── dev_by_subject.json      # 5-shot examples by subject
│   └── config.json              # Dataset configuration
└── features/                    # Extracted features
    ├── train_features.pkl       # Training features
    ├── val_features.pkl         # Validation features
    └── test_features.pkl        # Test features
```