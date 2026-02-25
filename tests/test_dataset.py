"""
image-classifier-cnn - 数据集测试

测试CIFAR10Dataset类的基本功能和正确性。
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import torch
import pytest
from config import Config, config
from dataset import CIFAR10Dataset


class TestCIFAR10Dataset:
    """CIFAR10Dataset测试类"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        # 创建测试配置
        self.test_config = Config(
            data_dir="./test_data",
            batch_size=16,
            num_classes=10,
            image_size=(32, 32),
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
            seed=42
        )
        
        # 确保测试目录存在
        os.makedirs(self.test_config.data_dir, exist_ok=True)
        
        self.dataset_manager = CIFAR10Dataset(self.test_config)
    
    def teardown_method(self):
        """每个测试方法后的清理"""
        # 清理测试数据目录
        import shutil
        if os.path.exists(self.test_config.data_dir):
            shutil.rmtree(self.test_config.data_dir)
    
    def test_initialization(self):
        """测试初始化"""
        assert self.dataset_manager.config == self.test_config
        assert self.dataset_manager.data_dir == self.test_config.data_dir
        assert self.dataset_manager.batch_size == self.test_config.batch_size
        assert self.dataset_manager.mean == self.test_config.mean
        assert self.dataset_manager.std == self.test_config.std
        
        # 检查变换是否创建
        assert hasattr(self.dataset_manager, 'train_transform')
        assert hasattr(self.dataset_manager, 'test_transform')
        
        # 检查类别列表
        assert len(self.dataset_manager.classes) == 10
        assert self.dataset_manager.classes[0] == 'airplane'
        assert self.dataset_manager.classes[9] == 'truck'
    
    def test_load_datasets(self):
        """测试数据集加载"""
        self.dataset_manager.load_datasets()
        
        # 检查数据集是否创建
        assert self.dataset_manager.train_dataset is not None
        assert self.dataset_manager.val_dataset is not None
        assert self.dataset_manager.test_dataset is not None
        
        # 检查数据集大小（CIFAR-10标准大小）
        train_full_size = 50000
        test_size = 10000
        
        # 由于分割，训练集和验证集大小应合理
        train_size = len(self.dataset_manager.train_dataset)
        val_size = len(self.dataset_manager.val_dataset)
        
        assert train_size + val_size == train_full_size
        assert len(self.dataset_manager.test_dataset) == test_size
        
        # 检查分割比例（默认为80%训练，20%验证）
        expected_train_ratio = 0.8
        actual_train_ratio = train_size / train_full_size
        
        # 允许少量误差
        assert abs(actual_train_ratio - expected_train_ratio) < 0.01
    
    def test_data_loaders(self):
        """测试数据加载器创建"""
        self.dataset_manager.load_datasets()
        self.dataset_manager.create_data_loaders()
        
        # 检查数据加载器是否创建
        assert self.dataset_manager.train_loader is not None
        assert self.dataset_manager.val_loader is not None
        assert self.dataset_manager.test_loader is not None
        
        # 检查批大小
        train_batch = next(iter(self.dataset_manager.train_loader))
        assert train_batch[0].shape[0] == self.test_config.batch_size
        
        # 检查图像形状
        images, labels = train_batch
        assert images.shape == (self.test_config.batch_size, 3, 32, 32)
        assert labels.shape == (self.test_config.batch_size,)
        
        # 检查数据类型
        assert images.dtype == torch.float32
        assert labels.dtype == torch.int64
    
    def test_get_data_loaders(self):
        """测试获取数据加载器"""
        self.dataset_manager.load_datasets()
        self.dataset_manager.create_data_loaders()
        
        train_loader, val_loader, test_loader = self.dataset_manager.get_data_loaders()
        
        assert train_loader is self.dataset_manager.train_loader
        assert val_loader is self.dataset_manager.val_loader
        assert test_loader is self.dataset_manager.test_loader
    
    def test_dataset_stats(self):
        """测试数据集统计信息"""
        self.dataset_manager.load_datasets()
        
        stats = self.dataset_manager.get_dataset_stats()
        
        # 检查关键字段
        assert stats['dataset'] == self.test_config.dataset_name
        assert stats['num_classes'] == self.test_config.num_classes
        assert stats['image_size'] == self.test_config.image_size
        
        # 检查样本数量
        train_size = len(self.dataset_manager.train_dataset)
        val_size = len(self.dataset_manager.val_dataset)
        test_size = len(self.dataset_manager.test_dataset)
        
        assert stats['train_samples'] == train_size
        assert stats['val_samples'] == val_size
        assert stats['test_samples'] == test_size
        assert stats['total_samples'] == train_size + val_size + test_size
        
        # 检查类别列表
        assert stats['classes'] == self.dataset_manager.classes
    
    def test_data_augmentation(self):
        """测试数据增强"""
        # 检查训练和测试变换是否不同
        train_transform_str = str(self.dataset_manager.train_transform)
        test_transform_str = str(self.dataset_manager.test_transform)
        
        # 训练变换应包含数据增强，测试变换不应包含
        assert 'RandomHorizontalFlip' in train_transform_str
        assert 'RandomCrop' in train_transform_str
        
        # 测试变换应仅包含基础变换
        assert 'RandomHorizontalFlip' not in test_transform_str
        assert 'RandomCrop' not in test_transform_str
    
    def test_data_loader_shuffling(self):
        """测试数据加载器打乱"""
        self.dataset_manager.load_datasets()
        self.dataset_manager.create_data_loaders()
        
        # 训练加载器应打乱顺序
        assert self.dataset_manager.train_loader.shuffle is True
        
        # 验证和测试加载器不应打乱顺序
        assert self.dataset_manager.val_loader.shuffle is False
        assert self.dataset_manager.test_loader.shuffle is False
    
    def test_batch_size_consistency(self):
        """测试批大小一致性"""
        self.dataset_manager.load_datasets()
        self.dataset_manager.create_data_loaders()
        
        # 检查所有数据加载器使用相同的批大小
        train_batch = next(iter(self.dataset_manager.train_loader))
        val_batch = next(iter(self.dataset_manager.val_loader))
        test_batch = next(iter(self.dataset_manager.test_loader))
        
        assert train_batch[0].shape[0] == self.test_config.batch_size
        assert val_batch[0].shape[0] == self.test_config.batch_size
        assert test_batch[0].shape[0] == self.test_config.batch_size


if __name__ == "__main__":
    """直接运行测试"""
    print("🧪 运行数据集测试...")
    
    test_class = TestCIFAR10Dataset()
    test_class.setup_method()
    
    try:
        # 运行各个测试
        test_class.test_initialization()
        print("✅ test_initialization 通过")
        
        test_class.test_load_datasets()
        print("✅ test_load_datasets 通过")
        
        test_class.test_data_loaders()
        print("✅ test_data_loaders 通过")
        
        test_class.test_get_data_loaders()
        print("✅ test_get_data_loaders 通过")
        
        test_class.test_dataset_stats()
        print("✅ test_dataset_stats 通过")
        
        test_class.test_data_augmentation()
        print("✅ test_data_augmentation 通过")
        
        test_class.test_data_loader_shuffling()
        print("✅ test_data_loader_shuffling 通过")
        
        test_class.test_batch_size_consistency()
        print("✅ test_batch_size_consistency 通过")
        
        print("\n🎉 所有数据集测试通过！")
        
    finally:
        test_class.teardown_method()