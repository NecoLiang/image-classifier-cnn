"""
image-classifier-cnn - 数据集处理模块

本文件负责：
1. 下载和加载CIFAR-10数据集
2. 数据预处理和增强
3. 创建数据加载器
"""

import torch
import torchvision
import torchvision.transforms as transforms
import numpy as np
from typing import Tuple, Optional
import matplotlib.pyplot as plt


class CIFAR10Dataset:
    """
    CIFAR-10数据集管理类
    
    功能：
    - 自动下载数据集
    - 应用数据增强
    - 创建训练集、验证集、测试集数据加载器
    """
    
    def __init__(self, config):
        """
        初始化数据集管理器
        
        参数:
        ----------
        config : Config
            项目配置对象
        """
        self.config = config
        self.data_dir = config.data_dir
        self.batch_size = config.batch_size
        self.mean = config.mean
        self.std = config.std
        
        # 创建数据变换
        self.train_transform = self._create_train_transform()
        self.test_transform = self._create_test_transform()
        
        # 数据集实例
        self.train_dataset = None
        self.val_dataset = None
        self.test_dataset = None
        
        # 数据加载器
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        
        # 类别信息
        self.classes = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
        print(f"📦 初始化CIFAR-10数据集管理器")
        print(f"   数据目录: {self.data_dir}")
        print(f"   批大小: {self.batch_size}")
    
    def _create_train_transform(self) -> transforms.Compose:
        """
        创建训练数据变换（包含数据增强）
        
        返回:
        ----------
        transforms.Compose
            训练数据变换管道
        """
        return transforms.Compose([
            # 数据增强
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(32, padding=4),
            
            # 转换为张量并归一化
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
        ])
    
    def _create_test_transform(self) -> transforms.Compose:
        """
        创建测试数据变换（不包含数据增强）
        
        返回:
        ----------
        transforms.Compose
            测试数据变换管道
        """
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std)
        ])
    
    def load_datasets(self) -> None:
        """
        加载CIFAR-10数据集
        
        说明:
        ----------
        自动下载数据集（如果不存在），并分割为训练集、验证集、测试集
        """
        print("📥 加载CIFAR-10数据集...")
        
        # 下载训练集
        train_full_dataset = torchvision.datasets.CIFAR10(
            root=self.data_dir,
            train=True,
            download=True,
            transform=self.train_transform
        )
        
        # 分割训练集和验证集（80%训练，20%验证）
        train_size = int(0.8 * len(train_full_dataset))
        val_size = len(train_full_dataset) - train_size
        
        self.train_dataset, self.val_dataset = torch.utils.data.random_split(
            train_full_dataset,
            [train_size, val_size],
            generator=torch.Generator().manual_seed(self.config.seed)
        )
        
        # 下载测试集
        self.test_dataset = torchvision.datasets.CIFAR10(
            root=self.data_dir,
            train=False,
            download=True,
            transform=self.test_transform
        )
        
        print(f"✅ 数据集加载完成:")
        print(f"   训练集: {len(self.train_dataset):,} 样本")
        print(f"   验证集: {len(self.val_dataset):,} 样本")
        print(f"   测试集: {len(self.test_dataset):,} 样本")
    
    def create_data_loaders(self) -> None:
        """
        创建数据加载器
        
        说明:
        ----------
        为训练集、验证集、测试集分别创建数据加载器
        """
        if self.train_dataset is None:
            raise ValueError("请先调用load_datasets()加载数据集")
        
        # 训练集加载器（打乱顺序）
        self.train_loader = torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=0,  # 简化设置，避免多进程问题
            pin_memory=True if self.config.device == "cuda" else False
        )
        
        # 验证集加载器（不打乱顺序）
        self.val_loader = torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if self.config.device == "cuda" else False
        )
        
        # 测试集加载器（不打乱顺序）
        self.test_loader = torch.utils.data.DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=True if self.config.device == "cuda" else False
        )
        
        print("✅ 数据加载器创建完成")
    
    def get_data_loaders(self) -> Tuple:
        """
        获取所有数据加载器
        
        返回:
        ----------
        Tuple
            (train_loader, val_loader, test_loader)
        """
        return self.train_loader, self.val_loader, self.test_loader
    
    def visualize_samples(self, num_samples: int = 10, save_path: Optional[str] = None) -> None:
        """
        可视化数据集样本
        
        参数:
        ----------
        num_samples : int
            要可视化的样本数量，默认为10
        save_path : Optional[str]
            保存图像的路径，如果为None则不保存
        """
        if self.train_loader is None:
            self.create_data_loaders()
        
        # 获取一个批次的数据
        data_iter = iter(self.train_loader)
        images, labels = next(data_iter)
        
        # 反归一化以便显示
        mean = torch.tensor(self.mean).view(3, 1, 1)
        std = torch.tensor(self.std).view(3, 1, 1)
        images_denorm = images * std + mean
        images_denorm = torch.clamp(images_denorm, 0, 1)
        
        # 创建可视化
        num_samples = min(num_samples, len(images))
        fig, axes = plt.subplots(1, num_samples, figsize=(num_samples * 2, 2))
        
        if num_samples == 1:
            axes = [axes]
        
        for i in range(num_samples):
            ax = axes[i]
            img = images_denorm[i].permute(1, 2, 0).numpy()
            ax.imshow(img)
            ax.set_title(self.classes[labels[i].item()])
            ax.axis('off')
        
        plt.suptitle(f'CIFAR-10 数据集示例 (共{len(self.classes)}类)', y=1.05)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📊 样本图像已保存到: {save_path}")
        
        plt.show()
    
    def get_dataset_stats(self) -> dict:
        """
        获取数据集的统计信息
        
        返回:
        ----------
        dict
            包含数据集统计信息的字典
        """
        if self.train_dataset is None:
            return {"error": "数据集未加载"}
        
        stats = {
            "dataset": self.config.dataset_name,
            "num_classes": self.config.num_classes,
            "image_size": self.config.image_size,
            "train_samples": len(self.train_dataset),
            "val_samples": len(self.val_dataset),
            "test_samples": len(self.test_dataset),
            "total_samples": len(self.train_dataset) + len(self.val_dataset) + len(self.test_dataset),
            "classes": self.classes,
            "batch_size": self.batch_size
        }
        
        return stats


if __name__ == "__main__":
    """数据集测试"""
    print("🧪 数据集模块测试开始...")
    
    # 导入配置
    import sys
    sys.path.append(".")
    from config import config
    
    # 创建数据集管理器
    dataset_manager = CIFAR10Dataset(config)
    
    # 加载数据集
    dataset_manager.load_datasets()
    
    # 创建数据加载器
    dataset_manager.create_data_loaders()
    
    # 获取统计信息
    stats = dataset_manager.get_dataset_stats()
    print(f"\n📊 数据集统计信息:")
    for key, value in stats.items():
        if key != "classes":
            print(f"   {key}: {value}")
    
    print(f"   类别列表: {', '.join(stats['classes'])}")
    
    # 测试数据加载器
    train_loader, val_loader, test_loader = dataset_manager.get_data_loaders()
    
    # 检查一个批次的数据
    images, labels = next(iter(train_loader))
    print(f"\n✅ 数据加载器测试通过")
    print(f"   图像形状: {images.shape} (批次大小, 通道数, 高度, 宽度)")
    print(f"   标签形状: {labels.shape}")
    print(f"   数据类型: 图像={images.dtype}, 标签={labels.dtype}")
    
    print("\n🎉 数据集模块测试完成！")