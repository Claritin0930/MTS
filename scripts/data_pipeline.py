#!/usr/bin/env python3
"""
Main data processing pipeline for MTS2
Complete pipeline from raw MMLU data to extracted features
"""

import sys
import os
import argparse
import logging
from pathlib import Path
from typing import Optional

# Add parent directory to Python path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from data.processing import DataPreprocessor, DataLoader
from data.features import FeatureExtractor, FeatureLoader
from data.utils import DataValidator, DataStats, PathManager, create_data_directories


class DataPipeline:
    """Complete data processing pipeline"""
    
    def __init__(self, base_dir: str = None):
        self.path_manager = PathManager(base_dir)
        
    def preprocess_mmlu(self, input_dir: str, output_dir: str) -> bool:
        """Preprocess MMLU dataset"""
        try:
            # Validate input
            if not DataValidator.validate_mmlu_structure(input_dir):
                logging.error("MMLU data validation failed")
                return False
            
            # Preprocess data
            preprocessor = DataPreprocessor(input_dir, output_dir)
            config = preprocessor.process_all_subjects()
            
            # Validate output
            if not DataValidator.validate_processed_data(output_dir):
                logging.error("Processed data validation failed")
                return False
            
            logging.info("MMLU preprocessing completed successfully")
            return True
            
        except Exception as e:
            logging.error(f"MMLU preprocessing failed: {e}")
            return False
    
    def extract_features(self, model_path: str, data_dir: str, features_dir: str, 
                        batch_size: int = 1, max_length: int = 1024) -> bool:
        """Extract features from processed data"""
        try:
            # Create feature extractor
            extractor = FeatureExtractor(model_path)
            
            # Extract features for each split
            splits = ['train', 'val', 'test']
            dev_path = os.path.join(data_dir, 'dev_by_subject.json')
            
            for split in splits:
                data_path = os.path.join(data_dir, f'{split}.jsonl')
                output_path = os.path.join(features_dir, f'{split}_features.pkl')
                
                if not os.path.exists(data_path):
                    logging.warning(f"Data file not found: {data_path}")
                    continue
                
                logging.info(f"Extracting features for {split} split")
                extractor.extract_features(data_path, dev_path, output_path, 
                                        batch_size, max_length)
            
            # Validate extracted features
            if not DataValidator.validate_features(features_dir):
                logging.error("Feature validation failed")
                return False
            
            logging.info("Feature extraction completed successfully")
            return True
            
        except Exception as e:
            logging.error(f"Feature extraction failed: {e}")
            return False
    
    def run_full_pipeline(self, mmlu_dir: str, model_path: str, 
                          processed_dir: Optional[str] = None, 
                          features_dir: Optional[str] = None,
                          batch_size: int = 1, max_length: int = 1024) -> bool:
        """Run complete data processing pipeline"""
        
        # Set default directories
        if processed_dir is None:
            processed_dir = self.path_manager.get_processed_data_dir()
        if features_dir is None:
            features_dir = self.path_manager.get_features_dir()
        
        # Create directories
        create_data_directories(self.path_manager.base_dir)
        
        logging.info("Starting full data processing pipeline")
        logging.info(f"MMLU directory: {mmlu_dir}")
        logging.info(f"Model path: {model_path}")
        logging.info(f"Processed data directory: {processed_dir}")
        logging.info(f"Features directory: {features_dir}")
        
        # Step 1: Preprocess MMLU data
        logging.info("Step 1: Preprocessing MMLU data...")
        if not self.preprocess_mmlu(mmlu_dir, processed_dir):
            logging.error("MMLU preprocessing failed")
            return False
        
        # Step 2: Extract features
        logging.info("Step 2: Extracting features...")
        if not self.extract_features(model_path, processed_dir, features_dir, 
                                   batch_size, max_length):
            logging.error("Feature extraction failed")
            return False
        
        # Step 3: Generate statistics
        logging.info("Step 3: Generating statistics...")
        try:
            stats = DataStats.calculate_data_stats(processed_dir)
            DataStats.print_data_stats(stats)
        except Exception as e:
            logging.warning(f"Statistics generation failed: {e}")
        
        logging.info("Full pipeline completed successfully!")
        return True
    
    def validate_setup(self, features_dir: str) -> bool:
        """Validate that the setup is ready for MTS2 evaluation"""
        try:
            # Check if features exist and are valid
            if not DataValidator.validate_features(features_dir):
                logging.error("Features validation failed")
                return False
            
            # Try to load features
            features = FeatureLoader.load_all_features(features_dir)
            
            if not features:
                logging.error("No features found")
                return False
            
            # Print summary
            logging.info("Setup validation successful!")
            for split, data in features.items():
                features_tensor, labels, logits, domain_ids, subjects = data
                logging.info(f"{split}: {len(subjects)} samples, {features_tensor.shape[1]} features")
            
            return True
            
        except Exception as e:
            logging.error(f"Setup validation failed: {e}")
            return False


def main():
    parser = argparse.ArgumentParser(description="MTS2 Data Processing Pipeline")
    
    # Pipeline options
    parser.add_argument('--mode', choices=['preprocess', 'extract', 'full', 'validate'], 
                       default='full', help="Pipeline mode")
    
    # Input paths
    parser.add_argument('--mmlu_dir', help="Directory containing MMLU dataset")
    parser.add_argument('--model_path', help="Path to language model")
    parser.add_argument('--data_dir', help="Directory containing processed data")
    parser.add_argument('--features_dir', help="Directory to save/load features")
    
    # Processing options
    parser.add_argument('--batch_size', type=int, default=1, help="Batch size for feature extraction")
    parser.add_argument('--max_length', type=int, default=1024, help="Maximum sequence length")
    parser.add_argument('--base_dir', help="Base directory for output paths")
    
    # Logging
    parser.add_argument('--log_level', default='INFO', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'])
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create pipeline
    pipeline = DataPipeline(args.base_dir)
    
    # Execute based on mode
    if args.mode == 'preprocess':
        if not args.mmlu_dir or not args.data_dir:
            logging.error("--mmlu_dir and --data_dir required for preprocess mode")
            return
        
        success = pipeline.preprocess_mmlu(args.mmlu_dir, args.data_dir)
    
    elif args.mode == 'extract':
        if not args.model_path or not args.data_dir or not args.features_dir:
            logging.error("--model_path, --data_dir, and --features_dir required for extract mode")
            return
        
        success = pipeline.extract_features(args.model_path, args.data_dir, args.features_dir,
                                          args.batch_size, args.max_length)
    
    elif args.mode == 'full':
        if not args.mmlu_dir or not args.model_path:
            logging.error("--mmlu_dir and --model_path required for full pipeline mode")
            return
        
        success = pipeline.run_full_pipeline(
            args.mmlu_dir, args.model_path,
            args.data_dir, args.features_dir,
            args.batch_size, args.max_length
        )
    
    elif args.mode == 'validate':
        if not args.features_dir:
            logging.error("--features_dir required for validate mode")
            return
        
        success = pipeline.validate_setup(args.features_dir)
    
    else:
        logging.error(f"Unknown mode: {args.mode}")
        success = False
    
    if success:
        logging.info("Pipeline completed successfully!")
    else:
        logging.error("Pipeline failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()