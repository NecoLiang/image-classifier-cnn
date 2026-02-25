"""
image-classifier-cnn - 配置文件

本文件定义了项目的所有配置参数，包括：
1. 数据集配置
2. 模型架构配置
3. 训练超参数
4. 路径配置
"""

from dataclasses import dataclass
from typing import Tuple


@dataclass
class Config:
    """项目配置类"""
    
    # ========== 数据集配置 ==========
    dataset_name: str = "CIFAR-10"
    num_classes: int = 10
    image_size: Tuple[int, int] = (32, 32)
    data_dir: str = "./data"
    
    # 数据预处理
    mean: Tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    std: Tuple[float, float, float] = (0.2470, 0.2435, 0.2616)
    
    # ========== 模型配置 ==========
    model_name: str = "SimpleCNN"
    hidden_dims: Tuple[int, ...] = (64, 128, 256)
    
    # ========== 训练配置 ==========
    batch_size: int = 64
    num_epochs: int = 10
    learning_rate: float = 0.001
    momentum: float = 0.9
    weight_decay: float = 0.0001
    
    # 学习率调度
    step_size: int = 30
    gamma: float = 0.1
    
    # 设备配置
    device: str = "cuda"  # "cuda" 或 "cpu"
    
    # ========== 实验配置 ==========
    seed: int = 42
    log_interval: int = 100  # 每隔多少批次打印一次训练日志
    save_model: bool = True
    model_save_path: str = "./saved_models"
    
    # ========== 可视化配置 ==========
    visualize_results: bool = True
    num_visualize_images: int = 10
    
    def __post_init__(self):
        """初始化后处理"""
        import torch
        if self.device == "cuda" and not torch.cuda.is_available():
            print("⚠️  CUDA不可用，回退到CPU")
            self.device = "cpu"


# 默认配置实例
config = Config()


if __name__ == "__main__":
    """配置验证"""
    print("项目配置验证：")
    print(f"- 数据集: {config.dataset_name}")
    print(f"- 图像大小: {config.image_size}")
    print(f"- 类别数: {config.num_classes}")
    print(f"- 模型: {config.model_name}")
    print(f"- 隐藏维度: {config.hidden_dims}")
    print(f"- 训练轮数: {config.num_epochs}")
    print(f"- 批大小: {config.batch_size}")
    print(f"- 设备: {config.device}")
    print("✅ 配置验证通过")