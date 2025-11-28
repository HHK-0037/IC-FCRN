"""
Evaluation script for IC-FCRN
Evaluate trained model on test set
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
import json
import matplotlib.pyplot as plt

from models.ic_fcrn_models import create_ic_fcrn_model
from utils.dataset import PrecomputedCellCountingDataset, get_validation_augmentation_precomputed
from utils.helper_functions import MAE, MSE


def parse_args():
    parser = argparse.ArgumentParser(description='IC-FCRN Evaluation')
    
    parser.add_argument('--checkpoint', type=str, required=False,
                        default='../codes_ic_fcrn/results/exp3_full_model/IC_FCRN_bs4_lr5e-05_sz512/best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--dataset_dir', type=str, 
                        default='../datasets/picked_meat_crystal',
                        help='Path to dataset directory')
    parser.add_argument('--split_file', type=str, 
                        default='/app/wzz/datasets/picked_meat_crystal/picked_meat_crystal_splits.json',
                        help='Path to split file')
    parser.add_argument('--density_dir', type=str, default=None,
                        help='Path to density maps directory')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Output directory for results')
    parser.add_argument('--input_size', type=int, default=512,
                        help='Input size')
    parser.add_argument('--scaling_factor', type=float, default=100.0,
                        help='Scaling factor')
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualization images')
    parser.add_argument('--num_vis', type=int, default=10,
                        help='Number of samples to visualize')
    
    return parser.parse_args()


def evaluate(model, dataloader, device, scaling_factor=100.0):
    """Evaluate model on dataset"""
    model.eval()
    
    mae_fn = MAE(scaling_factor=scaling_factor)
    mse_fn = MSE(scaling_factor=scaling_factor)
    
    all_maes = []
    all_mses = []
    all_true_counts = []
    all_pred_counts = []
    all_confidences = []
    
    all_images = []
    all_targets = []
    all_predictions = []
    all_confs = []
    
    with torch.no_grad():
        for images, targets in tqdm(dataloader, desc='Evaluating'):
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward pass
            pred_density, pred_conf = model(images)
            
            # Calculate metrics
            mae = mae_fn(pred_density, targets)
            mse = mse_fn(pred_density, targets)
            
            # Calculate counts
            true_count = targets.sum().item() / scaling_factor
            pred_count = pred_density.sum().item() / scaling_factor
            avg_conf = pred_conf.mean().item()
            
            all_maes.append(mae.item())
            all_mses.append(mse.item())
            all_true_counts.append(true_count)
            all_pred_counts.append(pred_count)
            all_confidences.append(avg_conf)
            
            # Store for visualization
            all_images.append(images.cpu())
            all_targets.append(targets.cpu())
            all_predictions.append(pred_density.cpu())
            all_confs.append(pred_conf.cpu())
    
    results = {
        'mae': np.mean(all_maes),
        'mse': np.mean(all_mses),
        'mae_std': np.std(all_maes),
        'mse_std': np.std(all_mses),
        'avg_confidence': np.mean(all_confidences),
        'true_counts': all_true_counts,
        'pred_counts': all_pred_counts,
        'individual_maes': all_maes,
        'individual_mses': all_mses,
        'confidences': all_confidences
    }
    
    return results, all_images, all_targets, all_predictions, all_confs


def visualize_results(images_list, targets_list, predictions_list, confs_list,
                     output_dir, scaling_factor=100.0, num_samples=10):
    """Visualize evaluation results"""
    
    num_samples = min(num_samples, len(images_list))
    
    for idx in range(num_samples):
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        image = images_list[idx][0].numpy().transpose(1, 2, 0)
        target = targets_list[idx][0, 0].numpy()
        prediction = predictions_list[idx][0, 0].numpy()
        confidence = confs_list[idx][0, 0].numpy()
        
        # Denormalize image
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = image * std + mean
        image = np.clip(image, 0, 1)
        
        # Calculate counts
        true_count = target.sum() / scaling_factor
        pred_count = prediction.sum() / scaling_factor
        error = abs(true_count - pred_count)
        avg_conf = confidence.mean()
        
        # Plot input image
        axes[0, 0].imshow(image)
        axes[0, 0].set_title(f'Input Image\nSample {idx+1}', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')
        
        # Plot GT vs Prediction overlay
        axes[0, 1].imshow(image, alpha=0.3)
        im1 = axes[0, 1].imshow(target, cmap='Greens', alpha=0.4)
        im2 = axes[0, 1].imshow(prediction, cmap='Reds', alpha=0.4)
        axes[0, 1].set_title(
            f'Overlay (Green: GT, Red: Pred)\nGT: {true_count:.1f}, Pred: {pred_count:.1f}, Error: {error:.1f}',
            fontsize=12, fontweight='bold'
        )
        axes[0, 1].axis('off')
        
        # Plot prediction
        im3 = axes[1, 0].imshow(prediction, cmap='jet')
        axes[1, 0].set_title(f'Predicted Density\nCount: {pred_count:.1f}', fontsize=14)
        axes[1, 0].axis('off')
        plt.colorbar(im3, ax=axes[1, 0], fraction=0.046, pad=0.04)
        
        # Plot confidence
        im4 = axes[1, 1].imshow(confidence, cmap='viridis', vmin=0, vmax=1)
        axes[1, 1].set_title(f'Confidence Map\nAvg: {avg_conf:.3f}', fontsize=14)
        axes[1, 1].axis('off')
        plt.colorbar(im4, ax=axes[1, 1], fraction=0.046, pad=0.04)
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f'sample_{idx+1:03d}.png'), dpi=150, bbox_inches='tight')
        plt.close()


def plot_evaluation_summary(results, output_dir):
    """Plot evaluation summary statistics"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Prediction vs Ground Truth scatter
    ax1 = axes[0, 0]
    true_counts = results['true_counts']
    pred_counts = results['pred_counts']
    
    ax1.scatter(true_counts, pred_counts, alpha=0.6, s=60, color='#E63946')
    min_val, max_val = min(true_counts), max(true_counts)
    ax1.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Perfect Prediction')
    
    # Calculate R²
    correlation = np.corrcoef(true_counts, pred_counts)
    r_squared = correlation[0, 1] ** 2
    
    ax1.set_xlabel('Ground Truth Count', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Predicted Count', fontsize=12, fontweight='bold')
    ax1.set_title(f'Prediction vs Ground Truth\nR² = {r_squared:.4f}', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Error distribution
    ax2 = axes[0, 1]
    errors = np.array(pred_counts) - np.array(true_counts)
    ax2.hist(errors, bins=20, color='#118AB2', alpha=0.7, edgecolor='black')
    ax2.axvline(np.mean(errors), color='red', linestyle='--', linewidth=2,
               label=f'Mean: {np.mean(errors):.2f}')
    ax2.axvline(0, color='green', linestyle='-', linewidth=2, alpha=0.5, label='Zero Error')
    ax2.set_xlabel('Prediction Error', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax2.set_title(f'Error Distribution\nStd: {np.std(errors):.2f}', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # MAE distribution
    ax3 = axes[1, 0]
    ax3.hist(results['individual_maes'], bins=20, color='#F77F00', alpha=0.7, edgecolor='black')
    ax3.axvline(results['mae'], color='red', linestyle='--', linewidth=2,
               label=f'Mean MAE: {results["mae"]:.2f}')
    ax3.set_xlabel('MAE per Sample', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax3.set_title('MAE Distribution', fontsize=14, fontweight='bold')
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3)
    
    # Confidence distribution
    ax4 = axes[1, 1]
    ax4.hist(results['confidences'], bins=20, color='#06D6A0', alpha=0.7, edgecolor='black')
    ax4.axvline(results['avg_confidence'], color='red', linestyle='--', linewidth=2,
               label=f'Avg: {results["avg_confidence"]:.3f}')
    ax4.set_xlabel('Average Confidence', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Frequency', fontsize=12, fontweight='bold')
    ax4.set_title('Confidence Distribution', fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'evaluation_summary.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Evaluation summary plot saved to: {os.path.join(output_dir, 'evaluation_summary.png')}")


def main():
    args = parse_args()
    
    # Get device
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    
    # Get model config from checkpoint
    checkpoint_args = checkpoint.get('args', None)
    model_name = checkpoint_args.model if checkpoint_args else 'IC_FCRN'
    
    # Create model
    print(f"Creating model: {model_name}")
    model = create_ic_fcrn_model(model_name, in_channels=3)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Loaded model from epoch {checkpoint['epoch']}")
    
    # Load split file
    print(f"Loading split file: {args.split_file}")
    with open(args.split_file, 'r') as f:
        splits = json.load(f)
    
    test_samples = splits.get('test', [])
    print(f"Test samples: {len(test_samples)}")
    
    # Create test dataset
    density_dir = args.density_dir or os.path.join(args.dataset_dir, 'gt')
    
    test_dataset = PrecomputedCellCountingDataset(
        img_dir=os.path.join(args.dataset_dir, 'images'),
        density_dir=density_dir,
        sample_names=test_samples,
        augmentation=get_validation_augmentation_precomputed(args.input_size),
        scaling_factor=args.scaling_factor,
        target_size=args.input_size
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=4
    )
    
    # Evaluate
    print("\nEvaluating on test set...")
    results, images_list, targets_list, predictions_list, confs_list = evaluate(
        model, test_loader, device, args.scaling_factor
    )
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results:")
    print("="*50)
    print(f"MAE: {results['mae']:.2f} ± {results['mae_std']:.2f}")
    print(f"MSE: {results['mse']:.2f} ± {results['mse_std']:.2f}")
    print(f"Average Confidence: {results['avg_confidence']:.4f}")
    print(f"R²: {np.corrcoef(results['true_counts'], results['pred_counts'])[0,1]**2:.4f}")
    print("="*50)
    
    # Save results
    with open(os.path.join(args.output_dir, 'evaluation_results.json'), 'w') as f:
        # Convert numpy types to native Python types for JSON serialization
        results_json = {
            'mae': float(results['mae']),
            'mse': float(results['mse']),
            'mae_std': float(results['mae_std']),
            'mse_std': float(results['mse_std']),
            'avg_confidence': float(results['avg_confidence']),
            'num_samples': len(test_samples),
            'true_counts': [float(x) for x in results['true_counts']],
            'pred_counts': [float(x) for x in results['pred_counts']],
            'individual_maes': [float(x) for x in results['individual_maes']],
            'individual_mses': [float(x) for x in results['individual_mses']],
            'confidences': [float(x) for x in results['confidences']]
        }
        json.dump(results_json, f, indent=4)
    
    print(f"\nResults saved to: {os.path.join(args.output_dir, 'evaluation_results.json')}")
    
    # Plot summary
    plot_evaluation_summary(results, args.output_dir)
    
    # Visualize samples
    if args.visualize:
        print(f"\nGenerating visualizations for {args.num_vis} samples...")
        visualize_results(
            images_list, targets_list, predictions_list, confs_list,
            args.output_dir, args.scaling_factor, args.num_vis
        )
        print(f"Visualizations saved to: {args.output_dir}")
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()

