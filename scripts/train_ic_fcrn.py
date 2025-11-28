"""
Training script for IC-FCRN
Improved Crystal-Focused Fully Convolutional Regression Network
"""

import os
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingWarmRestarts
import wandb
from tqdm import tqdm

from models.ic_fcrn_models import create_ic_fcrn_model, IC_FCRN
from utils.dataset import (
    PrecomputedCellCountingDataset,
    PrecomputedCellCountingDataLoader,
    get_training_augmentation_precomputed,
    get_validation_augmentation_precomputed,
    prepare_precomputed_data_splits
)
from utils.helper_functions import (
    create_dir, save_metrics, plot_training_history, MCE, MAE, MSE,
    count_parameters, save_checkpoint, AverageMeter, get_learning_rate,
    visualize_predictions
)
import matplotlib.pyplot as plt


def parse_args():
    parser = argparse.ArgumentParser(description='IC-FCRN Training with PyTorch')
    
    # Model parameters
    parser.add_argument('--model', type=str, default='IC_FCRN', 
                        choices=['IC_FCRN', 'IC_FCRN_NoDeform'],
                        help='Model architecture')
    parser.add_argument('--input_size', type=int, default=512,
                        help='Input image size')
    
    # Dataset parameters
    parser.add_argument('--dataset_dir', type=str, 
                        default='../datasets/picked_meat_crystal',
                        help='Path to dataset directory')
    parser.add_argument('--split_file', type=str, default=None,
                        help='Path to JSON file containing dataset splits')
    parser.add_argument('--density_dir', type=str, default=None,
                        help='Path to precomputed density maps directory (default: dataset_dir/gt)')
    parser.add_argument('--scaling_factor', type=float, default=100.0,
                        help='Scaling factor for density maps')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, default=150,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=4,
                        help='Batch size for training')
    parser.add_argument('--lr', type=float, default=5e-5,
                        help='Initial learning rate (default: 5e-5 for IC-FCRN)')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help='Weight decay')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['plateau', 'cosine'],
                        help='Learning rate scheduler (default: cosine)')
    parser.add_argument('--lr_factor', type=float, default=0.5,
                        help='Learning rate reduction factor (for plateau)')
    parser.add_argument('--patience', type=int, default=10,
                        help='Patience for learning rate scheduler')
    parser.add_argument('--warmup_epochs', type=int, default=5,
                        help='Number of warmup epochs for cosine scheduler')
    parser.add_argument('--min_lr', type=float, default=1e-7,
                        help='Minimum learning rate for cosine scheduler')
    
    # Loss function parameters
    parser.add_argument('--use_focal_loss', action='store_true',
                        help='Use focal MSE loss')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                        help='Gamma parameter for focal loss')
    parser.add_argument('--conf_weight', type=float, default=1.0,
                        help='Weight for confidence-weighted loss')
    parser.add_argument('--count_weight', type=float, default=0.2,
                        help='Weight for count consistency loss')
    
    # Device and logging
    parser.add_argument('--device', type=str, default='auto',
                        help='Device to use (auto, cuda, cpu)')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--save_dir', type=str, default='./runs_ic_fcrn',
                        help='Directory to save results')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Name for this run')
    
    # Wandb parameters
    parser.add_argument('--wandb_project', type=str, default='ic-fcrn-crystal-counting',
                        help='Wandb project name')
    parser.add_argument('--wandb_entity', type=str, default=None,
                        help='Wandb entity name')
    parser.add_argument('--no_wandb', action='store_true',
                        help='Disable wandb logging')
    
    # Other parameters
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--eval_freq', type=int, default=5,
                        help='Evaluation frequency (epochs)')
    parser.add_argument('--save_freq', type=int, default=25,
                        help='Checkpoint save frequency (epochs)')
    
    return parser.parse_args()


def set_seed(seed):
    """Set random seed for reproducibility"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_arg):
    """Get the appropriate device"""
    if device_arg == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(device_arg)
    return device


def create_run_name(args):
    """Create a run name based on arguments"""
    if args.run_name:
        return args.run_name
    
    return f"IC_FCRN_bs{args.batch_size}_lr{args.lr}_sz{args.input_size}"


def focal_mse_loss(pred, target, gamma=2.0):
    """
    Focal MSE Loss - focus on hard samples
    
    Args:
        pred: predicted density map
        target: ground truth density map
        gamma: focusing parameter (default: 2.0)
    """
    mse = (pred - target) ** 2
    # Focus on hard samples (large errors)
    weight = (1 + mse.detach()) ** gamma
    return (weight * mse).mean()


def ic_fcrn_loss(pred_density, pred_conf, gt_density, args):
    """
    IC-FCRN Loss Function with multiple constraints
    
    Args:
        pred_density: predicted density map
        pred_conf: predicted confidence map
        gt_density: ground truth density map
        args: arguments containing loss weights
    """
    # 1. Main density loss (Focal MSE or standard MSE)
    if args.use_focal_loss:
        density_loss = focal_mse_loss(pred_density, gt_density, args.focal_gamma)
    else:
        density_loss = F.mse_loss(pred_density, gt_density)
    
    # 2. Confidence-weighted loss
    if args.conf_weight > 0:
        conf_weight = pred_conf.detach()
        weighted_density_loss = (conf_weight * density_loss).mean()
        total_loss = args.conf_weight * weighted_density_loss
    else:
        total_loss = density_loss
    
    # 3. Count consistency loss
    if args.count_weight > 0:
        pred_count = pred_density.sum(dim=[2, 3])
        gt_count = gt_density.sum(dim=[2, 3])
        count_loss = F.l1_loss(pred_count, gt_count)
        total_loss = total_loss + args.count_weight * count_loss
    
    return total_loss


def train_epoch(model, dataloader, optimizer, device, args):
    """Train for one epoch"""
    model.train()
    
    losses = AverageMeter()
    mae_meter = AverageMeter()
    
    mae_fn = MAE(scaling_factor=args.scaling_factor)
    
    pbar = tqdm(dataloader, desc='Training')
    
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        
        # Forward pass
        pred_density, pred_conf = model(images)
        
        # Calculate loss
        loss = ic_fcrn_loss(pred_density, pred_conf, targets, args)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            mae_val = mae_fn(pred_density, targets)
        
        # Update meters
        losses.update(loss.item(), images.size(0))
        mae_meter.update(mae_val.item(), images.size(0))
        
        # Update progress bar
        pbar.set_postfix({
            'Loss': f'{losses.avg:.4f}',
            'MAE': f'{mae_meter.avg:.2f}',
            'LR': f'{get_learning_rate(optimizer):.2e}'
        })
    
    return losses.avg, mae_meter.avg


def validate_epoch(model, dataloader, device, args, visualize=False, 
                   save_dir=None, epoch=None, return_samples=False):
    """Validate for one epoch"""
    model.eval()
    
    losses = AverageMeter()
    mae_meter = AverageMeter()
    mse_meter = AverageMeter()
    conf_meter = AverageMeter()
    
    mae_fn = MAE(scaling_factor=args.scaling_factor)
    mse_fn = MSE(scaling_factor=args.scaling_factor)
    
    all_images, all_targets, all_outputs, all_confs = [], [], [], []
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc='Validation')
        
        for batch_idx, (images, targets) in enumerate(pbar):
            images = images.to(device)
            targets = targets.to(device)
            
            # Forward pass
            pred_density, pred_conf = model(images)
            
            # Calculate loss
            loss = ic_fcrn_loss(pred_density, pred_conf, targets, args)
            
            # Calculate metrics
            mae_val = mae_fn(pred_density, targets)
            mse_val = mse_fn(pred_density, targets)
            conf_avg = pred_conf.mean()
            
            # Update meters
            losses.update(loss.item(), images.size(0))
            mae_meter.update(mae_val.item(), images.size(0))
            mse_meter.update(mse_val.item(), images.size(0))
            conf_meter.update(conf_avg.item(), images.size(0))
            
            # Store for visualization
            if visualize and batch_idx == 0:
                all_images = images[:3].cpu()
                all_targets = targets[:3].cpu()
                all_outputs = pred_density[:3].cpu()
                all_confs = pred_conf[:3].cpu()
            
            pbar.set_postfix({
                'Loss': f'{losses.avg:.4f}',
                'MAE': f'{mae_meter.avg:.2f}',
                'MSE': f'{mse_meter.avg:.2f}',
                'Conf': f'{conf_meter.avg:.3f}'
            })
    
    # Create visualization
    if visualize and len(all_images) > 0 and save_dir is not None:
        vis_path = os.path.join(save_dir, f'predictions_epoch_{epoch}.png')
        visualize_ic_fcrn_predictions(
            all_images, all_targets, all_outputs, all_confs, vis_path,
            scaling_factor=args.scaling_factor, num_samples=3
        )
    
    if return_samples:
        return (losses.avg, mae_meter.avg, mse_meter.avg, 
                conf_meter.avg, all_images, all_targets, all_outputs, all_confs)
    else:
        return losses.avg, mae_meter.avg, mse_meter.avg, conf_meter.avg


def visualize_ic_fcrn_predictions(images, targets, predictions, confidences, 
                                   save_path, scaling_factor=100.0, num_samples=3):
    """
    Visualize IC-FCRN predictions with confidence maps
    """
    num_samples = min(len(images), num_samples)
    
    # Create figure with 4 rows: image, GT, pred, confidence
    fig, axes = plt.subplots(4, num_samples, figsize=(6*num_samples, 24))
    if num_samples == 1:
        axes = axes.reshape(-1, 1)
    
    for i in range(num_samples):
        # Convert tensors to numpy
        image = images[i].numpy().transpose(1, 2, 0)
        target = targets[i, 0].numpy()
        prediction = predictions[i, 0].numpy()
        confidence = confidences[i, 0].numpy()
        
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
        
        # Plot original image
        axes[0, i].imshow(image)
        axes[0, i].set_title(f'Sample {i+1}\nInput Image', fontsize=14, fontweight='bold')
        axes[0, i].axis('off')
        
        # Plot ground truth
        im1 = axes[1, i].imshow(target, cmap='jet', vmin=0, vmax=target.max())
        axes[1, i].set_title(f'Ground Truth\nCount: {true_count:.1f}', fontsize=14)
        axes[1, i].axis('off')
        plt.colorbar(im1, ax=axes[1, i], fraction=0.046, pad=0.04)
        
        # Plot prediction
        im2 = axes[2, i].imshow(prediction, cmap='jet', vmin=0, vmax=prediction.max())
        axes[2, i].set_title(
            f'Prediction\nCount: {pred_count:.1f}\nError: {error:.1f}', 
            fontsize=14
        )
        axes[2, i].axis('off')
        plt.colorbar(im2, ax=axes[2, i], fraction=0.046, pad=0.04)
        
        # Plot confidence
        im3 = axes[3, i].imshow(confidence, cmap='viridis', vmin=0, vmax=1)
        axes[3, i].set_title(
            f'Confidence Map\nAvg Conf: {avg_conf:.3f}', 
            fontsize=14
        )
        axes[3, i].axis('off')
        plt.colorbar(im3, ax=axes[3, i], fraction=0.046, pad=0.04)
    
    plt.tight_layout(pad=2.0)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")
    
    # Create run name and directories
    run_name = create_run_name(args)
    save_dir = os.path.join(args.save_dir, run_name)
    create_dir(save_dir)
    
    # Save args
    import json
    with open(os.path.join(save_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=4)
    
    # Initialize wandb
    if not args.no_wandb:
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config=args,
            dir=save_dir
        )
    
    # Prepare data (always use precomputed density maps)
    print("Preparing data...")
    
    density_dir = args.density_dir or os.path.join(args.dataset_dir, 'gt')
    print(f"Using precomputed density maps from: {density_dir}")
    
    train_samples, valid_samples = prepare_precomputed_data_splits(
        args.dataset_dir, density_dir, split_file=args.split_file
    )
    
    train_dataset = PrecomputedCellCountingDataset(
        img_dir=os.path.join(args.dataset_dir, 'images'),
        density_dir=density_dir,
        sample_names=train_samples,
        augmentation=get_training_augmentation_precomputed(args.input_size),
        scaling_factor=args.scaling_factor,
        target_size=args.input_size
    )
    
    valid_dataset = PrecomputedCellCountingDataset(
        img_dir=os.path.join(args.dataset_dir, 'images'),
        density_dir=density_dir,
        sample_names=valid_samples,
        augmentation=get_validation_augmentation_precomputed(args.input_size),
        scaling_factor=args.scaling_factor,
        target_size=args.input_size
    )
    
    # IC-FCRN doesn't use deeply mode
    train_loader = PrecomputedCellCountingDataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        deeply=False
    )
    
    valid_loader = PrecomputedCellCountingDataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=args.num_workers,
        deeply=False
    )
    
    print(f"Train samples: {len(train_dataset)}, Valid samples: {len(valid_dataset)}")
    
    # Create model
    print("Creating IC-FCRN model...")
    model = create_ic_fcrn_model(args.model, in_channels=3)
    model = model.to(device)
    
    total_params = count_parameters(model)
    print(f"Model parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    
    # Create optimizer
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=args.lr, 
        weight_decay=args.weight_decay,
        betas=(0.9, 0.999)
    )
    
    # Create scheduler with warmup
    if args.scheduler == 'cosine':
        # Cosine annealing with warm restarts
        scheduler = CosineAnnealingWarmRestarts(
            optimizer, 
            T_0=20,  # First restart at 20 epochs
            T_mult=2,  # Double the cycle length after each restart
            eta_min=args.min_lr
        )
    else:  # plateau
        scheduler = ReduceLROnPlateau(
            optimizer, 
            mode='min', 
            factor=args.lr_factor, 
            patience=args.patience
        )
    
    # Training history
    history = {
        'train_loss': [], 'train_mae': [],
        'val_loss': [], 'val_mae': [], 'val_mse': [], 'val_conf': [],
        'best_val_mae': [],
        'lr': []
    }
    
    # Training loop
    best_val_mae = float('inf')
    start_epoch = 0
    
    # Resume from checkpoint if specified
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        start_epoch = checkpoint['epoch']
        best_val_mae = checkpoint.get('best_val_mae', float('inf'))
        history = checkpoint.get('history', history)
        print(f"Resumed from epoch {start_epoch}")
    
    print("Starting training...")
    print(f"Total epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Scheduler: {args.scheduler}")
    
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'='*50}")
        print(f"Epoch {epoch+1}/{args.epochs}")
        print(f"{'='*50}")
        
        # Train
        train_loss, train_mae = train_epoch(model, train_loader, optimizer, device, args)
        
        # Update scheduler (cosine annealing每个epoch都更新)
        if args.scheduler == 'cosine':
            scheduler.step()
        
        # Validate
        if (epoch + 1) % args.eval_freq == 0:
            results = validate_epoch(
                model, valid_loader, device, args,
                visualize=True, save_dir=save_dir, epoch=epoch+1, return_samples=True
            )
            val_loss, val_mae, val_mse, val_conf = results[:4]
            all_images, all_targets, all_outputs, all_confs = results[4:]
            
            # Update scheduler (plateau只在验证时更新)
            if args.scheduler == 'plateau':
                scheduler.step(val_mae)
            
            # Update history
            history['train_loss'].append(train_loss)
            history['train_mae'].append(train_mae)
            history['val_loss'].append(val_loss)
            history['val_mae'].append(val_mae)
            history['val_mse'].append(val_mse)
            history['val_conf'].append(val_conf)
            history['best_val_mae'].append(best_val_mae)  # Track best MAE
            history['lr'].append(get_learning_rate(optimizer))
            
            # Print summary
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f}, Train MAE: {train_mae:.2f}")
            print(f"  Val Loss: {val_loss:.4f}, Val MAE: {val_mae:.2f}")
            print(f"  Val MSE: {val_mse:.2f}, Val Confidence: {val_conf:.3f}")
            print(f"  Best Val MAE: {best_val_mae:.2f}")
            print(f"  Learning Rate: {get_learning_rate(optimizer):.2e}")
            
            # Log to wandb
            if not args.no_wandb:
                log_dict = {
                    'epoch': epoch + 1,
                    'train_loss': train_loss,
                    'train_mae': train_mae,
                    'val_loss': val_loss,
                    'val_mae': val_mae,
                    'val_mse': val_mse,
                    'val_conf': val_conf,
                    'best_val_mae': best_val_mae,  # Add best MAE to wandb
                    'learning_rate': get_learning_rate(optimizer)
                }
                
                # Add visualization images to wandb (3 samples)
                if len(all_images) > 0:
                    vis_images = []
                    for i in range(min(3, len(all_images))):
                        # Create visualization for each sample
                        image = all_images[i].numpy().transpose(1, 2, 0)
                        target = all_targets[i, 0].numpy()
                        prediction = all_outputs[i, 0].numpy()
                        confidence = all_confs[i, 0].numpy()
                        
                        # Denormalize image
                        mean = np.array([0.485, 0.456, 0.406])
                        std = np.array([0.229, 0.224, 0.225])
                        image = image * std + mean
                        image = np.clip(image, 0, 1)
                        
                        # Calculate counts
                        true_count = target.sum() / args.scaling_factor
                        pred_count = prediction.sum() / args.scaling_factor
                        error = abs(true_count - pred_count)
                        avg_conf = confidence.mean()
                        
                        # Create a single figure for this sample
                        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
                        
                        # Input image
                        axes[0].imshow(image)
                        axes[0].set_title(f'Sample {i+1}: Input', fontsize=12, fontweight='bold')
                        axes[0].axis('off')
                        
                        # Ground truth
                        im1 = axes[1].imshow(target, cmap='jet')
                        axes[1].set_title(f'GT (Count: {true_count:.1f})', fontsize=12)
                        axes[1].axis('off')
                        plt.colorbar(im1, ax=axes[1], fraction=0.046)
                        
                        # Prediction
                        im2 = axes[2].imshow(prediction, cmap='jet')
                        axes[2].set_title(f'Pred (Count: {pred_count:.1f}, Err: {error:.1f})', fontsize=12)
                        axes[2].axis('off')
                        plt.colorbar(im2, ax=axes[2], fraction=0.046)
                        
                        # Confidence
                        im3 = axes[3].imshow(confidence, cmap='viridis', vmin=0, vmax=1)
                        axes[3].set_title(f'Confidence (Avg: {avg_conf:.3f})', fontsize=12)
                        axes[3].axis('off')
                        plt.colorbar(im3, ax=axes[3], fraction=0.046)
                        
                        plt.tight_layout()
                        
                        # Convert to wandb Image
                        vis_images.append(wandb.Image(fig, caption=f'Sample {i+1} - Epoch {epoch+1}'))
                        plt.close(fig)
                    
                    # Add visualization images to log dict
                    log_dict['predictions'] = vis_images
                
                wandb.log(log_dict)
            
            # Save best model (based on MAE)
            if val_mae < best_val_mae:
                best_val_mae = val_mae
                save_checkpoint({
                    'epoch': epoch + 1,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'best_val_mae': best_val_mae,
                    'history': history,
                    'args': args
                }, os.path.join(save_dir, 'best_model.pth'))
                
                print(f"\n🎉 New best model saved with val_mae: {best_val_mae:.2f}")
        else:
            # Just train, no validation
            print(f"\nEpoch {epoch+1} Summary:")
            print(f"  Train Loss: {train_loss:.4f}, Train MAE: {train_mae:.2f}")
            print(f"  Learning Rate: {get_learning_rate(optimizer):.2e}")
        
        # Save periodic checkpoint
        if (epoch + 1) % args.save_freq == 0:
            save_checkpoint({
                'epoch': epoch + 1,
                'state_dict': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'best_val_mae': best_val_mae,
                'history': history,
                'args': args
            }, os.path.join(save_dir, f'checkpoint_epoch_{epoch+1}.pth'))
            print(f"Checkpoint saved at epoch {epoch+1}")
    
    # Final evaluation
    print("\n" + "="*50)
    print("Final Evaluation...")
    print("="*50)
    val_loss, val_mae, val_mse, val_conf = validate_epoch(
        model, valid_loader, device, args
    )
    
    # Save final results
    final_metrics = {
        'final_val_loss': val_loss,
        'final_val_mae': val_mae,
        'final_val_mse': val_mse,
        'final_val_conf': val_conf,
        'best_val_mae': best_val_mae
    }
    
    save_metrics(os.path.join(save_dir, 'final_metrics.txt'), final_metrics)
    
    # Plot training history
    if len(history['val_loss']) > 10:
        plot_training_history(
            os.path.join(save_dir, 'training_history.png'),
            history, deeply=False, skip_epochs=10
        )
    
    # Save final checkpoint
    save_checkpoint({
        'epoch': args.epochs,
        'state_dict': model.state_dict(),
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict(),
        'best_val_mae': best_val_mae,
        'history': history,
        'args': args
    }, os.path.join(save_dir, 'final_model.pth'))
    
    print(f"\n{'='*50}")
    print("Training Completed!")
    print(f"{'='*50}")
    print(f"Best validation MAE: {best_val_mae:.2f}")
    print(f"Final validation MAE: {val_mae:.2f}")
    print(f"Results saved to: {save_dir}")
    
    if not args.no_wandb:
        wandb.finish()


if __name__ == "__main__":
    main()

