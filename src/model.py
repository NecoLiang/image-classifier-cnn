"""
image-classifier-cnn - CNN模型定义

本文件定义了一个简单的卷积神经网络(CNN)模型，用于CIFAR-10图像分类。
模型结构：Conv -> ReLU -> MaxPool -> Conv -> ReLU -> MaxPool -> Fully Connected
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class SimpleCNN(nn.Module):
    """
    简单的CNN模型，用于CIFAR-10图像分类。
    
    架构设计：
    1. 两个卷积层，每个卷积层后接ReLU激活和最大池化
    2. 三个全连接层，用于分类
    
    参数:
    ----------
    input_shape : Tuple[int, int, int]
        输入图像的形状 (通道数, 高度, 宽度)，默认为(3, 32, 32)
    hidden_dims : Tuple[int, ...]
        隐藏层的维度，默认为(64, 128, 256)
    num_classes : int
        分类类别数，默认为10（CIFAR-10）
    """
    
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (3, 32, 32),
                 hidden_dims: Tuple[int, ...] = (64, 128, 256),
                 num_classes: int = 10):
        super(SimpleCNN, self).__init__()
        
        # 输入验证
        if len(input_shape) != 3:
            raise ValueError(f"input_shape应为(通道数, 高度, 宽度)，实际为{input_shape}")
        if input_shape[1] != 32 or input_shape[2] != 32:
            print(f"⚠️  模型设计用于32x32输入，当前输入形状为{input_shape[1]}x{input_shape[2]}")
        
        # 保存配置
        self.input_shape = input_shape
        self.hidden_dims = hidden_dims
        self.num_classes = num_classes
        
        # ========== 卷积层定义 ==========
        # 第一层卷积：3通道 -> 64通道
        self.conv1 = nn.Conv2d(
            in_channels=input_shape[0],
            out_channels=hidden_dims[0],
            kernel_size=3,
            padding=1  # 保持空间维度
        )
        
        # 第二层卷积：64通道 -> 128通道
        self.conv2 = nn.Conv2d(
            in_channels=hidden_dims[0],
            out_channels=hidden_dims[1],
            kernel_size=3,
            padding=1
        )
        
        # 池化层（2x2最大池化，步长2）
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # ========== 全连接层定义 ==========
        # 计算卷积层后的特征图大小
        # 输入32x32 -> 卷积(保持大小) -> 池化(减半) -> 16x16
        # 再经过第二个卷积池化 -> 8x8
        final_height = input_shape[1] // 4  # 经过两次池化
        final_width = input_shape[2] // 4
        
        # 展平后的特征维度：最后隐藏维度 * 最终特征图高度 * 最终特征图宽度
        fc_input_dim = hidden_dims[1] * final_height * final_width
        
        # 全连接层
        self.fc1 = nn.Linear(fc_input_dim, hidden_dims[2])  # 256
        self.fc2 = nn.Linear(hidden_dims[2], 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        # Dropout防止过拟合
        self.dropout = nn.Dropout(0.25)
        
        # 初始化权重
        self._initialize_weights()
        
        print(f"✅ 模型初始化完成：SimpleCNN")
        print(f"   - 输入形状: {input_shape}")
        print(f"   - 隐藏维度: {hidden_dims}")
        print(f"   - 类别数: {num_classes}")
        print(f"   - 参数量: {self._count_parameters():,}")
    
    def _initialize_weights(self):
        """使用He初始化方法初始化模型权重"""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def _count_parameters(self) -> int:
        """计算模型总参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播过程
        
        参数:
        ----------
        x : torch.Tensor
            输入图像张量，形状为(batch_size, 3, 32, 32)
        
        返回:
        ----------
        torch.Tensor
            输出logits，形状为(batch_size, num_classes)
        """
        # 第一层：卷积 -> ReLU -> 池化
        x = self.pool(F.relu(self.conv1(x)))
        
        # 第二层：卷积 -> ReLU -> 池化
        x = self.pool(F.relu(self.conv2(x)))
        
        # 展平特征图
        x = torch.flatten(x, 1)  # 保持batch维度
        
        # 全连接层
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        
        x = F.relu(self.fc2(x))
        x = self.dropout(x)
        
        # 输出层（无激活，使用交叉熵损失时需要logits）
        x = self.fc3(x)
        
        return x
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        预测方法，返回类别概率
        
        参数:
        ----------
        x : torch.Tensor
            输入图像张量
        
        返回:
        ----------
        torch.Tensor
            类别概率，形状为(batch_size, num_classes)
        """
        with torch.no_grad():
            logits = self.forward(x)
            probabilities = F.softmax(logits, dim=1)
        return probabilities
    
    def get_class_name(self, class_idx: int) -> str:
        """
        获取CIFAR-10类别名称
        
        参数:
        ----------
        class_idx : int
            类别索引（0-9）
        
        返回:
        ----------
        str
            类别名称
        """
        cifar10_classes = [
            'airplane', 'automobile', 'bird', 'cat', 'deer',
            'dog', 'frog', 'horse', 'ship', 'truck'
        ]
        
        if 0 <= class_idx < len(cifar10_classes):
            return cifar10_classes[class_idx]
        else:
            return f"未知类别{class_idx}"


if __name__ == "__main__":
    """模型测试"""
    print("🧪 模型测试开始...")
    
    # 创建配置
    import sys
    sys.path.append(".")
    from config import config
    
    # 实例化模型
    model = SimpleCNN(
        input_shape=(3, config.image_size[0], config.image_size[1]),
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes
    )
    
    # 创建随机输入
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 32, 32)
    
    # 前向传播测试
    output = model(dummy_input)
    print(f"✅ 前向传播测试通过")
    print(f"   输入形状: {dummy_input.shape}")
    print(f"   输出形状: {output.shape}")
    
    # 预测测试
    probabilities = model.predict(dummy_input)
    print(f"✅ 预测测试通过")
    print(f"   概率形状: {probabilities.shape}")
    print(f"   概率总和: {probabilities.sum(dim=1)}")
    
    # 类别名称测试
    for i in range(3):
        print(f"   类别{i}: {model.get_class_name(i)}")
    
    print("🎉 所有测试通过！")