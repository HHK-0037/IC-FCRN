#!/usr/bin/env python3
"""
使用预生成密度图的数据集类
Dataset class for using precomputed density maps
"""

import os
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_training_augmentation_precomputed(target_size=1024):
    """
    获取训练时的数据增强（用于预生成密度图）
    由于密度图已经预生成，我们主要做图像级别的增强
    """
    train_transform = [
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
    return A.Compose(train_transform)


def get_validation_augmentation_precomputed(target_size=1024):
    """获取验证时的数据增强（用于预生成密度图）"""
    test_transform = [
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ]
    return A.Compose(test_transform)


class PrecomputedCellCountingDataset(Dataset):
    """
    使用预生成密度图的细胞计数数据集
    
    Args:
        img_dir: 图像目录
        density_dir: 预生成密度图目录 (*.npy文件)
        sample_names: 样本名称列表
        augmentation: 数据增强
        target_size: 目标尺寸
    """
    
    def __init__(self, img_dir, density_dir, sample_names, augmentation=None, scaling_factor=100.0, target_size=1024):
        self.img_dir = img_dir
        self.density_dir = density_dir
        self.augmentation = augmentation
        self.scaling_factor = scaling_factor
        self.target_size = target_size
        
        # 构建有效的图像和密度图路径
        self.image_paths = []
        self.density_paths = []
        
        for sample_name in sample_names:
            # 处理样本名称，确保没有扩展名
            if sample_name.endswith('.png'):
                base_name = sample_name[:-4]
            elif sample_name.endswith('.npy'):
                base_name = sample_name[:-4]
            else:
                base_name = sample_name
            
            img_path = os.path.join(img_dir, base_name + '.png')
            density_path = os.path.join(density_dir, base_name + '.npy')
            
            if os.path.exists(img_path) and os.path.exists(density_path):
                self.image_paths.append(img_path)
                self.density_paths.append(density_path)
            else:
                print(f"Warning: Missing files for {base_name} - img: {os.path.exists(img_path)}, density: {os.path.exists(density_path)}")
        
        print(f"Loaded {len(self.image_paths)} valid image-density pairs")
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # 加载图像
        image = cv2.imread(self.image_paths[idx], cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not load image: {self.image_paths[idx]}")
        
        # 加载预生成的密度图
        density_map = np.load(self.density_paths[idx]).astype(np.float32)
        
        # 应用缩放因子（预生成的密度图没有缩放因子，需要在训练时应用）
        density_map = density_map * self.scaling_factor
        
        # 确保密度图是2D
        if len(density_map.shape) == 3 and density_map.shape[2] == 1:
            density_map = density_map[:, :, 0]
        
        # 检查尺寸匹配
        if image.shape[:2] != density_map.shape:
            # 如果图像不是目标尺寸，需要resize图像以匹配密度图
            image = cv2.resize(image, (density_map.shape[1], density_map.shape[0]))
        
        # 应用数据增强
        if self.augmentation:
            # 对于预生成密度图，只对图像应用变换
            augmented = self.augmentation(image=image)
            image = augmented['image']
        
        # 转换为tensor
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(image.transpose(2, 0, 1)).float() / 255.0
        
        if not isinstance(density_map, torch.Tensor):
            density_map = torch.from_numpy(density_map).float()
            if len(density_map.shape) == 2:  # 添加通道维度
                density_map = density_map.unsqueeze(0)
        else:
            if len(density_map.shape) == 2:
                density_map = density_map.unsqueeze(0)
        
        return image, density_map


class PrecomputedCellCountingDataLoader:
    """
    使用预生成密度图的数据加载器
    支持多尺度密度图用于辅助训练
    """
    
    def __init__(self, dataset, batch_size=4, shuffle=True, num_workers=0, deeply=False):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.deeply = deeply
        
        # 创建数据加载器
        self.dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers,
            collate_fn=self._collate_fn,
            pin_memory=True,
            drop_last=False
        )
    
    def _collate_fn(self, batch):
        """自定义批次整理函数"""
        images, density_maps = zip(*batch)
        
        # 堆叠图像
        images = torch.stack(images)
        
        # 处理密度图
        density_maps_list = []
        for dm in density_maps:
            if len(dm.shape) == 2:
                dm = dm.unsqueeze(0)
            density_maps_list.append(dm)
        density_maps = torch.stack(density_maps_list)
        
        if self.deeply:
            # 创建多尺度密度图用于深度监督
            targets = []
            h, w = density_maps.shape[2], density_maps.shape[3]
            
            # 1/8 尺寸 (128x128)
            targets.append(torch.nn.functional.interpolate(
                density_maps, size=(h//8, w//8), mode='bilinear', align_corners=False
            ))
            
            # 1/4 尺寸 (256x256)
            targets.append(torch.nn.functional.interpolate(
                density_maps, size=(h//4, w//4), mode='bilinear', align_corners=False
            ))
            
            # 1/2 尺寸 (512x512)
            targets.append(torch.nn.functional.interpolate(
                density_maps, size=(h//2, w//2), mode='bilinear', align_corners=False
            ))
            
            # 原始尺寸 (1024x1024)
            targets.append(density_maps)
            
            return images, targets
        else:
            return images, density_maps
    
    def __iter__(self):
        return iter(self.dataloader)
    
    def __len__(self):
        return len(self.dataloader)


def prepare_precomputed_data_splits(dataset_dir, density_dir, split_file=None):
    """
    准备使用预生成密度图的数据划分
    
    Args:
        dataset_dir: 数据集目录
        density_dir: 密度图目录
        split_file: 划分文件路径
        
    Returns:
        train_samples, valid_samples: 训练和验证样本列表
    """
    if split_file and os.path.exists(split_file):
        print(f"Loading splits from: {split_file}")
        from .load_dataset_splits import load_dataset_splits, print_split_summary
        print_split_summary(split_file)
        train_samples = load_dataset_splits(split_file, 'train')
        valid_samples = load_dataset_splits(split_file, 'val')
        print(f'Loaded from JSON - Train: {len(train_samples)}, Valid: {len(valid_samples)}')
        return train_samples, valid_samples
    else:
        # 如果没有提供split文件，从密度图目录自动发现样本
        density_files = [f for f in os.listdir(density_dir) if f.endswith('.npy')]
        sample_names = [f[:-4] for f in density_files]  # 移除.npy扩展名
        
        # 简单的随机划分
        import random
        random.seed(42)
        random.shuffle(sample_names)
        
        split_idx = int(len(sample_names) * 0.8)
        train_samples = sample_names[:split_idx]
        valid_samples = sample_names[split_idx:]
        
        print(f'Auto-discovered samples - Train: {len(train_samples)}, Valid: {len(valid_samples)}')
        return train_samples, valid_samples


def test_precomputed_dataset():
    """测试预生成密度图数据集"""
    dataset_dir = '../datasets/organized_dataset'
    img_dir = os.path.join(dataset_dir, 'images')
    density_dir = os.path.join(dataset_dir, 'gt')
    
    # 获取一些测试样本
    sample_names = ['1_neg0.5_1_tile_00', '1_neg0.5_1_tile_01', '1_neg0.5_1_tile_02']
    
    # 创建数据集
    dataset = PrecomputedCellCountingDataset(
        img_dir=img_dir,
        density_dir=density_dir,
        sample_names=sample_names,
        augmentation=get_validation_augmentation_precomputed(),
        target_size=1024
    )
    
    print(f"Dataset length: {len(dataset)}")
    
    if len(dataset) > 0:
        # 测试单个样本
        image, density_map = dataset[0]
        print(f"Image shape: {image.shape}")
        print(f"Density map shape: {density_map.shape}")
        print(f"Density map sum: {density_map.sum():.4f}")
        print(f"Expected count (sum/100): {density_map.sum()/100:.2f}")
        
        # 测试数据加载器
        dataloader = PrecomputedCellCountingDataLoader(
            dataset, batch_size=2, shuffle=False, deeply=False
        )
        
        for batch_idx, (images, density_maps) in enumerate(dataloader):
            print(f"Batch {batch_idx}:")
            print(f"  Images shape: {images.shape}")
            print(f"  Density maps shape: {density_maps.shape}")
            print(f"  Density maps sum: {density_maps.sum(dim=[1,2,3])/100}")
            break
        
        print("✅ Precomputed dataset test passed!")


if __name__ == "__main__":
    test_precomputed_dataset()
