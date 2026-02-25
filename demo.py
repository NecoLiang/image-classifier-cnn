#!/usr/bin/env python3
"""
image-classifier-cnn 演示脚本

这个脚本演示了如何使用本项目进行CIFAR-10图像分类。
包括：
1. 数据集加载和可视化
2. 模型训练（简化版本）
3. 模型评估和预测
"""

import sys
import os
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / "src"))

def setup_environment():
    """设置环境并检查依赖"""
    print("🔧 设置环境...")
    
    # 检查必要目录
    dirs = ["./data", "./saved_models", "./results"]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"   创建目录: {d}")
    
    # 检查PyTorch
    try:
        import torch
        import torchvision
        print(f"✅ PyTorch版本: {torch.__version__}")
        print(f"✅ torchvision版本: {torchvision.__version__}")
    except ImportError as e:
        print(f"❌ 导入错误: {e}")
        print("   请安装依赖: pip install -r requirements.txt")
        return False
    
    return True


def demo_dataset():
    """演示数据集加载和可视化"""
    print("\n📊 演示1: 数据集加载")
    print("=" * 50)
    
    from config import config
    from dataset import CIFAR10Dataset
    
    # 创建数据集管理器
    dataset_manager = CIFAR10Dataset(config)
    
    # 加载数据集
    print("📥 加载CIFAR-10数据集...")
    dataset_manager.load_datasets()
    dataset_manager.create_data_loaders()
    
    # 获取统计信息
    stats = dataset_manager.get_dataset_stats()
    print(f"✅ 数据集加载完成:")
    print(f"   训练样本: {stats['train_samples']:,}")
    print(f"   验证样本: {stats['val_samples']:,}")
    print(f"   测试样本: {stats['test_samples']:,}")
    print(f"   类别数量: {stats['num_classes']}")
    
    # 可视化样本（可选）
    try:
        import matplotlib
        print("\n🖼️  可视化数据集样本...")
        dataset_manager.visualize_samples(num_samples=5)
    except Exception as e:
        print(f"⚠️  可视化失败: {e}")
        print("   请确保matplotlib已安装")
    
    return dataset_manager


def demo_model():
    """演示模型创建"""
    print("\n🏗️  演示2: 模型创建")
    print("=" * 50)
    
    from config import config
    from model import SimpleCNN
    from utils import print_model_summary
    
    # 创建模型
    print("创建SimpleCNN模型...")
    model = SimpleCNN(
        input_shape=(3, config.image_size[0], config.image_size[1]),
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes
    )
    
    # 打印模型摘要
    print_model_summary(model)
    
    # 测试前向传播
    import torch
    dummy_input = torch.randn(4, 3, 32, 32)
    output = model(dummy_input)
    print(f"✅ 前向传播测试通过")
    print(f"   输入形状: {dummy_input.shape}")
    print(f"   输出形状: {output.shape}")
    
    return model


def demo_training():
    """演示训练过程（简化版）"""
    print("\n🚀 演示3: 训练过程（简化）")
    print("=" * 50)
    
    from config import config
    from dataset import CIFAR10Dataset
    from model import SimpleCNN
    from train import Trainer
    
    # 修改配置以加快演示
    config.num_epochs = 2
    config.batch_size = 32
    config.save_model = False  # 演示时不保存模型
    
    print("⚙️  配置:")
    print(f"   训练轮数: {config.num_epochs}")
    print(f"   批大小: {config.batch_size}")
    
    # 加载数据
    dataset_manager = CIFAR10Dataset(config)
    dataset_manager.load_datasets()
    dataset_manager.create_data_loaders()
    train_loader, val_loader, test_loader = dataset_manager.get_data_loaders()
    
    # 创建模型
    model = SimpleCNN(
        input_shape=(3, config.image_size[0], config.image_size[1]),
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes
    )
    
    # 创建训练器
    trainer = Trainer(model, config, train_loader, val_loader, test_loader)
    
    # 运行简化训练
    print("\n🎬 开始简化训练...")
    results = trainer.train()
    
    print(f"\n📊 训练结果:")
    print(f"   最佳验证准确率: {results['best_val_acc']:.2f}%")
    print(f"   测试准确率: {results['test_acc']:.2f}%")
    
    return results


def demo_prediction():
    """演示预测功能"""
    print("\n🔮 演示4: 图像预测")
    print("=" * 50)
    
    from config import config
    from model import SimpleCNN
    import torch
    
    # 创建模型
    model = SimpleCNN(
        input_shape=(3, config.image_size[0], config.image_size[1]),
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes
    )
    
    # 生成随机图像进行预测
    print("生成随机图像进行预测演示...")
    dummy_image = torch.randn(1, 3, 32, 32)
    
    # 预测
    model.eval()
    with torch.no_grad():
        outputs = model(dummy_image)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        prob, predicted = torch.max(probabilities, 1)
    
    # 获取类别名称
    classes = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    predicted_class = classes[predicted.item()]
    confidence = prob.item() * 100
    
    print(f"📊 预测演示结果:")
    print(f"   输入图像: 随机生成32x32 RGB图像")
    print(f"   预测类别: {predicted_class}")
    print(f"   置信度: {confidence:.2f}%")
    
    # 显示前3个最可能的类别
    top_k = 3
    top_probs, top_indices = torch.topk(probabilities[0], top_k)
    
    print(f"\n🏆 Top-{top_k} 预测:")
    for i in range(top_k):
        idx = top_indices[i].item()
        prob_val = top_probs[i].item() * 100
        print(f"   {i+1}. {classes[idx]:<12}: {prob_val:6.2f}%")
    
    return {
        'predicted_class': predicted_class,
        'confidence': confidence
    }


def main():
    """主演示函数"""
    print("🎬 image-classifier-cnn 演示脚本")
    print("=" * 60)
    
    # 环境检查
    if not setup_environment():
        return
    
    # 演示数据集
    dataset_manager = demo_dataset()
    
    # 演示模型
    model = demo_model()
    
    # 演示训练（可选，耗时）
    print("\n⏱️  训练演示需要几分钟时间，是否继续？")
    print("   输入 'y' 继续，其他任意键跳过...")
    user_input = input("   您的选择: ").strip().lower()
    
    if user_input == 'y':
        results = demo_training()
    else:
        print("⏭️  跳过训练演示")
        results = None
    
    # 演示预测
    prediction_results = demo_prediction()
    
    print("\n" + "=" * 60)
    print("🎉 演示完成！")
    print("=" * 60)
    
    print("\n📋 下一步建议:")
    print("1. 完整训练: python -m src.main train --epochs 10")
    print("2. 评估模型: python -m src.main evaluate --model_path ./saved_models/model_best.pth")
    print("3. 单图预测: python -m src.main predict --image_path ./your_image.jpg")
    print("\n📚 详细文档请参考 README.md")


if __name__ == "__main__":
    main()