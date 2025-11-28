#!/usr/bin/env python3
"""
Quick Start Script for IC-FCRN Training
Simple interface to start training immediately
"""

import os
import sys
import subprocess
import json

def main():
    print("="*60)
    print(" IC-FCRN Quick Start")
    print("="*60)
    print()
    print("This script helps you quickly start training IC-FCRN for crystal counting.")
    print()
    
    # Check dataset
    print("1. Dataset Configuration")
    print("-"*30)
    
    # Get dataset path from user or use default
    default_dataset_dir = "datasets/picked_meat_crystal"
    dataset_dir = input(f"Enter dataset directory [{default_dataset_dir}]: ")
    if not dataset_dir:
        dataset_dir = default_dataset_dir
    
    # Normalize path
    dataset_dir = os.path.abspath(dataset_dir)
    
    if not os.path.exists(dataset_dir):
        print(f"❌ Dataset directory not found: {dataset_dir}")
        print()
        print("To prepare the dataset:")
        print("1. Create a directory structure:")
        print("   - datasets/")
        print("     - picked_meat_crystal/")
        print("       - images/      (microscopic images)")
        print("       - labels/      (coordinate annotations)")
        print("       - gt/          (precomputed density maps)")
        print("2. Create a dataset_splits.json file in the dataset directory")
        return
    
    # Check split file
    split_file = os.path.join(dataset_dir, "dataset_splits.json")
    if not os.path.exists(split_file):
        print(f"⚠️  Split file not found: {split_file}")
        create_split = input("Create basic split file? [y/N]: ")
        if create_split.lower() == 'y':
            # Create basic split file
            try:
                # List images
                image_dir = os.path.join(dataset_dir, "images")
                images = [f for f in os.listdir(image_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
                
                if not images:
                    print("❌ No images found in images/ directory")
                    return
                
                # Simple split: 70% train, 15% val, 15% test
                total = len(images)
                train_idx = int(total * 0.7)
                val_idx = int(total * 0.85)
                
                splits = {
                    "train": [os.path.splitext(img)[0] for img in images[:train_idx]],
                    "val": [os.path.splitext(img)[0] for img in images[train_idx:val_idx]],
                    "test": [os.path.splitext(img)[0] for img in images[val_idx:]]
                }
                
                with open(split_file, 'w') as f:
                    json.dump(splits, f, indent=2)
                
                print(f"✅ Created split file with {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test samples")
            except Exception as e:
                print(f"❌ Failed to create split file: {e}")
                split_file = None
        else:
            split_file = None
    else:
        print("✅ Split file found")
    
    # Check dependencies
    print()
    print("2. Dependency Check")
    print("-"*30)
    
    # Check GPU
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
            device = "cuda"
        else:
            print("⚠️  No GPU found, using CPU (training will be slow)")
            device = "cpu"
    except ImportError:
        print("❌ PyTorch not installed")
        print("Run 'pip install -r requirements.txt' to install dependencies")
        return
    
    print()
    print("3. Training Configuration")
    print("-"*30)
    
    # Model selection
    model_choice = input("Select model [IC_FCRN/IC_FCRN_NoDeform] [IC_FCRN]: ")
    if not model_choice:
        model_choice = "IC_FCRN"
    
    # Batch size
    batch_size = input("Enter batch size [4]: ")
    if not batch_size:
        batch_size = "4"
    
    # Input size
    input_size = input("Enter input size [512]: ")
    if not input_size:
        input_size = "512"
    
    # Epochs
    epochs = input("Enter epochs [150]: ")
    if not epochs:
        epochs = "150"
    
    print()
    print("Final Configuration:")
    print(f"  Model: {model_choice}")
    print(f"  Dataset: {dataset_dir}")
    print(f"  Batch Size: {batch_size}")
    print(f"  Input Size: {input_size}")
    print(f"  Epochs: {epochs}")
    print(f"  Device: {device}")
    print()
    
    response = input("Start training? [y/N]: ")
    
    if response.lower() != 'y':
        print("Training cancelled.")
        return
    
    # Build command
    cmd = [
        sys.executable, "train_ic_fcrn.py",
        "--dataset_dir", dataset_dir,
        "--model", model_choice,
        "--batch_size", batch_size,
        "--input_size", input_size,
        "--epochs", epochs,
        "--lr", "1e-4",
        "--device", device,
        "--use_focal_loss",
        "--conf_weight", "1.0",
        "--count_weight", "0.2",
        "--eval_freq", "5",
        "--save_freq", "25"
    ]
    
    if split_file:
        cmd.extend(["--split_file", split_file])
    
    # Start training
    print()
    print("Starting training...")
    print("Command:", " ".join(cmd))
    print()
    
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Training failed: {e}")
        print("Check the error message above for details.")

if __name__ == "__main__":
    main()

