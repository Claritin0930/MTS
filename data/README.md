# Data Directory for MTS2

This directory contains complete data processing pipeline and utilities for MTS2.

## 📁 Directory Structure

```
data/
├── processing/               # MMLU data preprocessing
│   ├── preprocessor.py       # Data preprocessing logic
│   └── __init__.py
├── features/                 # Feature extraction
│   ├── extractor.py          # Feature extraction logic
│   └── __init__.py
├── utils/                    # Data utilities
│   ├── data_utils.py         # Common data utilities
│   └── __init__.py
├── processed/                # Processed MMLU data (generated)
│   ├── train.jsonl           # Training samples
│   ├── val.jsonl             # Validation samples
│   ├── test.jsonl            # Test samples
│   ├── dev_by_subject.json   # 5-shot examples
│   └── config.json           # Dataset configuration
└── features/                 # Extracted features (generated)
    ├── train_features.pkl     # Training features
    ├── val_features.pkl       # Validation features
    ├── test_features.pkl      # Test features
    └── config.json           # Feature configuration
```

## 🚀 Quick Start

### Option 1: Use Complete Pipeline
```bash
# Run complete data processing pipeline
python3 scripts/data_pipeline.py --mode full \
    --mmlu_dir /path/to/mmlu \
    --model_path /path/to/model \
    --features_dir data/features \
    --batch_size 1
```

### Option 2: Individual Steps
```bash
# Step 1: Preprocess MMLU data
python3 scripts/data_pipeline.py --mode preprocess \
    --mmlu_dir /path/to/mmlu \
    --data_dir data/processed

# Step 2: Extract features
python3 scripts/data_pipeline.py --mode extract \
    --model_path /path/to/model \
    --data_dir data/processed \
    --features_dir data/features

# Step 3: Validate setup
python3 scripts/data_pipeline.py --mode validate \
    --features_dir data/features
```

## 📊 Input Requirements

### MMLU Dataset Structure
Your MMLU dataset should have:
```
/path/to/mmlu/
├── subject1/
│   ├── test.arrow
│   ├── validation.arrow
│   └── dev.arrow
├── subject2/
│   ├── test.arrow
│   ├── validation.arrow
│   └── dev.arrow
└── ...
```

### Language Model
Any HuggingFace-compatible language model:
```bash
--model_path /path/to/llama-2-7b-chat-hf
--model_path /path/to/mistral-7b-instruct
```

## 🔧 Manual Processing

### Data Preprocessing
```python
from data.processing import DataPreprocessor

preprocessor = DataPreprocessor(
    input_dir="/path/to/mmlu",
    output_dir="data/processed"
)
config = preprocessor.process_all_subjects()
```

### Feature Extraction
```python
from data.features import FeatureExtractor

extractor = FeatureExtractor("/path/to/model")
extractor.extract_features(
    data_path="data/processed/train.jsonl",
    dev_path="data/processed/dev_by_subject.json",
    output_path="data/features/train_features.pkl"
)
```

### Data Validation
```python
from data.utils import DataValidator, DataStats

# Validate data structure
DataValidator.validate_features("data/features")

# Generate statistics
stats = DataStats.calculate_data_stats("data/processed")
DataStats.print_data_stats(stats)
```

## 📝 Feature Format

Extracted features are saved as pickle files with:
```python
{
    'features': torch.Tensor,      # [num_samples, feature_dim]
    'labels': torch.Tensor,       # [num_samples]
    'logits': torch.Tensor,       # [num_samples, 4] (A,B,C,D)
    'domain_ids': torch.Tensor,   # [num_samples]
    'subjects': List[str]         # [num_samples]
}
```

## 🎯 Next Steps

Once you have processed your data:

1. **Run MTS2 evaluation**:
   ```bash
   python3 md_ood_evaluation.py --features_dir data/features --output_dir outputs/
   ```

2. **Analyze results**:
   ```bash
   python3 scripts/analyze_results.py --results_dir outputs/
   ```

## 🔍 Troubleshooting

### Common Issues
- **CUDA out of memory**: Reduce `--batch_size` or `--max_length`
- **Missing dependencies**: Install `transformers`, `datasets`, `accelerate`
- **Invalid MMLU format**: Ensure arrow files are in correct structure
- **Feature extraction fails**: Check model path and CUDA availability

### Getting Help
- Use `--log_level DEBUG` for detailed logging
- Check the main project README.md for more information
- Review the data pipeline scripts for usage examples