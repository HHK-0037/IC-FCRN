#!/usr/bin/env python3
"""
Load dataset splits from JSON file
Compatible with different split file formats
"""

import json
import os


def load_dataset_splits(split_file, split_type='train'):
    """
    Load dataset splits from JSON file
    
    Args:
        split_file (str): Path to the split JSON file
        split_type (str): 'train', 'val', or 'test'
    
    Returns:
        list: List of sample names for the specified split
    """
    if not os.path.exists(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")
    
    with open(split_file, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    # Handle different split file formats
    if 'splits' in split_data:
        # Format: {"splits": {"train": [...], "val": [...], "test": [...]}}
        if split_type not in split_data['splits']:
            raise ValueError(f"Split type '{split_type}' not found in {split_file}")
        return split_data['splits'][split_type]
    
    elif split_type in split_data:
        # Format: {"train": [...], "val": [...], "test": [...]}
        return split_data[split_type]
    
    else:
        # Try to find the split type in the data structure
        for key, value in split_data.items():
            if isinstance(value, dict) and split_type in value:
                return value[split_type]
        
        raise ValueError(f"Split type '{split_type}' not found in {split_file}")


def get_split_info(split_file):
    """Get information about the dataset splits"""
    if not os.path.exists(split_file):
        raise FileNotFoundError(f"Split file not found: {split_file}")
    
    with open(split_file, 'r', encoding='utf-8') as f:
        split_data = json.load(f)
    
    return split_data


def print_split_summary(split_file):
    """Print a summary of the dataset splits"""
    split_data = get_split_info(split_file)
    
    print("="*60)
    print("DATASET SPLIT SUMMARY")
    print("="*60)
    
    # Try to extract metadata if available
    if 'metadata' in split_data:
        metadata = split_data['metadata']
        print(f"Created: {metadata.get('created_at', 'Unknown')}")
        print(f"Strategy: {metadata.get('split_strategy', 'Unknown')}")
        print(f"Dataset: {metadata.get('dataset_dir', 'Unknown')}")
        print(f"Total samples: {metadata.get('total_samples', 'Unknown')}")
    
    # Try to extract statistics if available
    if 'statistics' in split_data:
        stats = split_data['statistics']
        print(f"\nSplit Statistics:")
        print(f"  Train: {stats.get('train_count', 'Unknown')} ({stats.get('train_ratio', 0)*100:.1f}%)")
        print(f"  Val:   {stats.get('val_count', 'Unknown')} ({stats.get('val_ratio', 0)*100:.1f}%)")
        print(f"  Test:  {stats.get('test_count', 'Unknown')} ({stats.get('test_ratio', 0)*100:.1f}%)")
    else:
        # Try to count from actual splits
        try:
            train_samples = load_dataset_splits(split_file, 'train')
            val_samples = load_dataset_splits(split_file, 'val')
            test_samples = load_dataset_splits(split_file, 'test') if 'test' in str(split_data) else []
            
            total = len(train_samples) + len(val_samples) + len(test_samples)
            print(f"\nSplit Statistics (counted):")
            print(f"  Train: {len(train_samples)} ({len(train_samples)/total*100:.1f}%)")
            print(f"  Val:   {len(val_samples)} ({len(val_samples)/total*100:.1f}%)")
            if test_samples:
                print(f"  Test:  {len(test_samples)} ({len(test_samples)/total*100:.1f}%)")
        except:
            print("\nCould not extract split statistics")
    
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Load and display dataset split information')
    parser.add_argument('split_file', help='Path to split JSON file')
    parser.add_argument('--split_type', choices=['train', 'val', 'test'], default='train',
                        help='Split type to load')
    parser.add_argument('--summary', action='store_true',
                        help='Show split summary')
    
    args = parser.parse_args()
    
    if args.summary:
        print_split_summary(args.split_file)
    else:
        samples = load_dataset_splits(args.split_file, args.split_type)
        print(f"Loaded {len(samples)} {args.split_type} samples")
        print(f"First 10 samples: {samples[:10]}")
