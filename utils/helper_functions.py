import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def create_dir(folder):
    """Create directory if it doesn't exist"""
    if not os.path.exists(folder):
        os.makedirs(folder, exist_ok=True)


def save_metrics(file_name, metrics_dict):
    """Save metrics to file"""
    with open(file_name, 'w') as f:
        for key, value in metrics_dict.items():
            f.write(f'{key}: {value:.6f}\n')


def plot_training_history(save_path, history, deeply=False, skip_epochs=10):
    """
    Plot training history
    
    Args:
        save_path: path to save the plot
        history: dictionary containing training history
        deeply: whether using auxiliary losses
        skip_epochs: number of initial epochs to skip in plot
    """
    if deeply:
        train_loss_key = 'train_original_loss'
        train_metric_key = 'train_original_mae'
        val_loss_key = 'val_original_loss'
        val_metric_key = 'val_original_mae'
    else:
        train_loss_key = 'train_loss'
        train_metric_key = 'train_mae'
        val_loss_key = 'val_loss'
        val_metric_key = 'val_mae'
    
    # Extract data
    epochs = list(range(len(history[train_loss_key])))
    
    # Skip initial epochs if requested
    if skip_epochs > 0 and len(epochs) > skip_epochs:
        epochs = epochs[skip_epochs:]
        train_loss = history[train_loss_key][skip_epochs:]
        train_mae = history[train_metric_key][skip_epochs:]
        val_loss = history[val_loss_key][skip_epochs:]
        val_mae = history[val_metric_key][skip_epochs:]
    else:
        train_loss = history[train_loss_key]
        train_mae = history[train_metric_key]
        val_loss = history[val_loss_key]
        val_mae = history[val_metric_key]
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Loss plot
    ax1.plot(epochs, train_loss, label='Train', color='blue')
    ax1.plot(epochs, val_loss, label='Validation', color='red')
    ax1.set_xlabel('Epochs', fontsize=12)
    ax1.set_ylabel('MSE Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # MAE plot
    ax2.plot(epochs, train_mae, label='Train', color='blue')
    ax2.plot(epochs, val_mae, label='Validation', color='red')
    ax2.set_xlabel('Epochs', fontsize=12)
    ax2.set_ylabel('MAE', fontsize=12)
    ax2.set_title('Training and Validation MAE', fontsize=14)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


class MCE(torch.nn.Module):
    """Mean Count Error metric"""
    def __init__(self, scaling_factor=100.0):
        super(MCE, self).__init__()
        self.scaling_factor = scaling_factor
    
    def forward(self, y_pred, y_true):
        pred_count = torch.sum(y_pred, dim=[1, 2, 3])
        true_count = torch.sum(y_true, dim=[1, 2, 3])
        return torch.mean(torch.abs(pred_count - true_count)) / self.scaling_factor


class MAE(torch.nn.Module):
    """Mean Absolute Error metric"""
    def __init__(self, scaling_factor=100.0):
        super(MAE, self).__init__()
        self.scaling_factor = scaling_factor
    
    def forward(self, y_pred, y_true):
        # Ensure inputs are float32 and on the same device
        y_pred = y_pred.float()
        y_true = y_true.float()
        
        # Clamp values to reasonable range to avoid numerical issues
        y_pred = torch.clamp(y_pred, min=-1e6, max=1e6)
        y_true = torch.clamp(y_true, min=-1e6, max=1e6)
        
        pred_count = torch.sum(y_pred, dim=[1, 2, 3])
        true_count = torch.sum(y_true, dim=[1, 2, 3])
        
        # Calculate absolute error
        abs_error = torch.abs(pred_count - true_count)
        
        # Check for NaN/Inf
        if torch.isnan(abs_error).any() or torch.isinf(abs_error).any():
            # Replace NaN/Inf with 0
            abs_error = torch.where(
                torch.isfinite(abs_error),
                abs_error,
                torch.zeros_like(abs_error)
            )
        
        mae = torch.mean(abs_error) / self.scaling_factor
        
        # Final check
        if torch.isnan(mae) or torch.isinf(mae):
            return torch.tensor(0.0, device=mae.device, dtype=mae.dtype)
        
        return mae


class MSE(torch.nn.Module):
    """Mean Squared Error metric"""
    def __init__(self, scaling_factor=100.0):
        super(MSE, self).__init__()
        self.scaling_factor = scaling_factor
    
    def forward(self, y_pred, y_true):
        pred_count = torch.sum(y_pred, dim=[1, 2, 3])
        true_count = torch.sum(y_true, dim=[1, 2, 3])
        return torch.mean((pred_count - true_count) ** 2) / (self.scaling_factor ** 2)  # Divide by scaling_factor^2 for MSE


def count_parameters(model):
    """Count the number of parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(state, filename):
    """Save model checkpoint"""
    torch.save(state, filename)


def load_checkpoint(filename, model, optimizer=None):
    """Load model checkpoint"""
    if os.path.isfile(filename):
        print(f"Loading checkpoint '{filename}'")
        checkpoint = torch.load(filename, map_location='cpu')
        
        model.load_state_dict(checkpoint['state_dict'])
        
        if optimizer is not None and 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
        
        print(f"Loaded checkpoint '{filename}' (epoch {checkpoint.get('epoch', 'unknown')})")
        return checkpoint
    else:
        print(f"No checkpoint found at '{filename}'")
        return None


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_learning_rate(optimizer):
    """Get current learning rate from optimizer"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


def adjust_learning_rate(optimizer, epoch, initial_lr, decay_epochs, decay_factor=0.1):
    """Adjust learning rate based on epoch"""
    lr = initial_lr
    for decay_epoch in decay_epochs:
        if epoch >= decay_epoch:
            lr *= decay_factor
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr


def visualize_predictions(images, density_maps, predictions, save_path, scaling_factor=100.0, num_samples=4):
    """
    Visualize model predictions
    
    Args:
        images: batch of input images [B, C, H, W]
        density_maps: batch of ground truth density maps [B, 1, H, W]
        predictions: batch of predicted density maps [B, 1, H, W]
        save_path: path to save visualization
        scaling_factor: scaling factor used for density maps
        num_samples: number of samples to visualize
    """
    batch_size = min(images.shape[0], num_samples)
    
    fig, axes = plt.subplots(3, batch_size, figsize=(4*batch_size, 12))
    if batch_size == 1:
        axes = axes.reshape(-1, 1)
    
    for i in range(batch_size):
        # Convert tensors to numpy
        image = images[i].cpu().numpy().transpose(1, 2, 0)
        density_gt = density_maps[i, 0].cpu().numpy()
        density_pred = predictions[i, 0].cpu().numpy()
        
        # Properly denormalize image (reverse ImageNet normalization)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = image * std + mean
        image = np.clip(image, 0, 1)
        
        # Plot image
        axes[0, i].imshow(image)
        axes[0, i].set_title(f'Image {i+1}')
        axes[0, i].axis('off')
        
        # Plot ground truth density map
        im1 = axes[1, i].imshow(density_gt, cmap='jet', vmin=0, vmax=density_gt.max())
        axes[1, i].set_title(f'GT Density (Count: {density_gt.sum()/scaling_factor:.1f})')
        axes[1, i].axis('off')
        plt.colorbar(im1, ax=axes[1, i], fraction=0.046, pad=0.04)
        
        # Plot predicted density map
        im2 = axes[2, i].imshow(density_pred, cmap='jet', vmin=0, vmax=density_pred.max())
        axes[2, i].set_title(f'Pred Density (Count: {density_pred.sum()/scaling_factor:.1f})')
        axes[2, i].axis('off')
        plt.colorbar(im2, ax=axes[2, i], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=100, bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    # Test metrics
    y_true = torch.randn(2, 1, 64, 64)
    y_pred = torch.randn(2, 1, 64, 64)
    
    mce = MCE()
    mae = MAE()
    mse = MSE()
    
    print(f"MCE: {mce(y_pred, y_true):.4f}")
    print(f"MAE: {mae(y_pred, y_true):.4f}")
    print(f"MSE: {mse(y_pred, y_true):.4f}")
