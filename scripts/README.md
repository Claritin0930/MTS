# Scripts Directory for MTS2

This directory contains utility and example scripts for MTS2.

## Available Scripts

### example_usage.py
Demonstrates how to use MTS2 with different configurations.

Usage:
```bash
python3 scripts/example_usage.py
```

## Adding New Scripts

To add your own scripts:

1. **Data processing scripts**: For preparing features from raw data
2. **Visualization scripts**: For plotting evaluation results  
3. **Analysis scripts**: For post-processing evaluation results
4. **Custom evaluation scripts**: For specific experimental setups

Example structure:
```python
#!/usr/bin/env python3
"""
Your custom script description
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging
from src.evaluation import MetricsCalculator

def main():
    # Your script logic here
    pass

if __name__ == "__main__":
    main()
```