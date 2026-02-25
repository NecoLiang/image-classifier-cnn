"""
image-classifier-cnn - 工具函数模块

本文件包含各种辅助函数：
1. 可视化工具
2. 指标计算
3. 文件操作
4. 工具类
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Dict
import os
import json
import seaborn as sns
from sklearn.metrics import confusion_matrix
import torchvision


def set_seed(seed: int = 42) -> None:
    """
    设置随机种子以保证可重复性
    
    参数:
    ----------
    seed : int
        随机种子值，默认为42
    """
    import random
    import numpy as np
    import torch
    
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 为了确定性，设置cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    print(f"✅ 随机种子设置为: {seed}")


def visualize_predictions(
    model, 
    loader, 
    classes: List[str],
    num_images: int = 10,
    device: str = "cpu"
) -> None:
    """
    可视化模型预测结果
    
    参数:
    ----------
    model : nn.Module
        训练好的模型
    loader : DataLoader
        数据加载器
    classes : List[str]
        类别名称列表
    num_images : int
        要可视化的图像数量
    device : str
        设备类型
    """
    model.eval()
    model.to(device)
    
    # 获取一个批次的数据
    data_iter = iter(loader)
    images, labels = next(data_iter)
    
    # 限制图像数量
    images = images[:num_images]
    labels = labels[:num_images]
    
    # 移动到设备并预测
    images = images.to(device)
    with torch.no_grad():
        outputs = model(images)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)
    
    # 创建可视化
    fig, axes = plt.subplots(2, num_images, figsize=(num_images * 2, 4))
    
    if num_images == 1:
        axes = axes.reshape(2, 1)
    
    for i in range(num_images):
        # 显示图像
        img = images[i].cpu().permute(1, 2, 0).numpy()
        img = np.clip(img, 0, 1)
        
        axes[0, i].imshow(img)
        axes[0, i].axis('off')
        
        # 真实标签
        true_label = classes[labels[i]]
        
        # 预测标签和概率
        pred_label = classes[predicted[i]]
        prob = probabilities[i, predicted[i]].item()
        
        # 设置标题颜色
        color = 'green' if predicted[i] == labels[i] else 'red'
        
        axes[0, i].set_title(f"真实: {true_label}", fontsize=8)
        axes[1, i].barh([pred_label], [prob], color=color)
        axes[1, i].set_xlim(0, 1)
        axes[1, i].set_xlabel('概率')
        
        if i == 0:
            axes[1, i].set_ylabel('预测类别')
    
    plt.suptitle(f'模型预测结果 (正确率: {(predicted == labels).sum().item()}/{num_images})', 
                fontsize=12, y=1.05)
    plt.tight_layout()
    plt.show()


def plot_confusion_matrix(
    model, 
    loader, 
    classes: List[str],
    device: str = "cpu",
    normalize: bool = True,
    save_path: Optional[str] = None
) -> None:
    """
    绘制混淆矩阵
    
    参数:
    ----------
    model : nn.Module
        训练好的模型
    loader : DataLoader
        数据加载器
    classes : List[str]
        类别名称列表
    device : str
        设备类型
    normalize : bool
        是否归一化（显示百分比）
    save_path : Optional[str]
        保存图像的路径
    """
    model.eval()
    model.to(device)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_preds)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
        title = '归一化混淆矩阵'
    else:
        fmt = 'd'
        title = '混淆矩阵 (样本数)'
    
    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    
    plt.title(title, fontsize=14)
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    
    # 调整标签方向
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"📊 混淆矩阵已保存: {save_path}")
    
    plt.show()
    
    # 计算并打印分类报告
    from sklearn.metrics import classification_report
    print("\n📈 分类报告:")
    print(classification_report(all_labels, all_preds, target_names=classes))


def save_results(
    results: Dict,
    file_path: str = "./results/results.json"
) -> None:
    """
    保存训练结果到JSON文件
    
    参数:
    ----------
    results : Dict
        结果字典
    file_path : str
        保存路径
    """
    # 确保目录存在
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    # 转换不可JSON序列化的对象
    serializable_results = {}
    for key, value in results.items():
        if isinstance(value, np.ndarray):
            serializable_results[key] = value.tolist()
        elif isinstance(value, torch.Tensor):
            serializable_results[key] = value.cpu().tolist()
        elif hasattr(value, '__dict__'):
            # 跳过复杂对象
            continue
        else:
            serializable_results[key] = value
    
    # 保存到文件
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(serializable_results, f, indent=2, ensure_ascii=False)
    
    print(f"💾 结果已保存到: {file_path}")


def load_results(
    file_path: str = "./results/results.json"
) -> Dict:
    """
    从JSON文件加载训练结果
    
    参数:
    ----------
    file_path : str
        文件路径
    
    返回:
    ----------
    Dict
        加载的结果字典
    """
    if not os.path.exists(file_path):
        print(f"⚠️  文件不存在: {file_path}")
        return {}
    
    with open(file_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"📂 结果已从文件加载: {file_path}")
    return results


def print_model_summary(model, input_size: Tuple = (1, 3, 32, 32)) -> None:
    """
    打印模型摘要信息
    
    参数:
    ----------
    model : nn.Module
        要分析的模型
    input_size : Tuple
        输入形状 (批次大小, 通道数, 高度, 宽度)
    """
    import torch
    import torch.nn as nn
    
    print(f"{'='*60}")
    print(f"📊 模型摘要: {model.__class__.__name__}")
    print(f"{'='*60}")
    
    # 打印基本信息
    print(f"模型名称: {model.__class__.__name__}")
    print(f"输入形状: {input_size}")
    
    # 计算总参数量和可训练参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    print(f"不可训练参数量: {total_params - trainable_params:,}")
    
    # 打印各层信息
    print(f"\n📋 层详细信息:")
    print(f"{'层名称':<20} {'输出形状':<20} {'参数量':<15} {'是否可训练'}")
    print(f"{'-'*70}")
    
    # 遍历模型的所有命名模块
    for name, module in model.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear, nn.BatchNorm2d, nn.MaxPool2d)):
            # 获取层的输出形状（近似）
            layer_params = sum(p.numel() for p in module.parameters())
            trainable = any(p.requires_grad for p in module.parameters())
            
            # 简单估计输出形状
            if isinstance(module, nn.Conv2d):
                out_shape = f"(N, {module.out_channels}, H, W)"
            elif isinstance(module, nn.Linear):
                out_shape = f"(N, {module.out_features})"
            elif isinstance(module, nn.BatchNorm2d):
                out_shape = f"(N, {module.num_features}, H, W)"
            elif isinstance(module, nn.MaxPool2d):
                out_shape = "(N, C, H//k, W//k)"
            else:
                out_shape = "N/A"
            
            print(f"{name:<20} {out_shape:<20} {layer_params:<15,} {trainable}")
    
    print(f"{'='*60}")


if __name__ == "__main__":
    """工具模块测试"""
    print("🧪 工具模块测试开始...")
    
    # 测试随机种子设置
    set_seed(42)
    
    # 测试模型摘要打印
    print("\n📊 测试模型摘要...")
    from model import SimpleCNN
    model = SimpleCNN()
    print_model_summary(model)
    
    print("\n✅ 工具模块测试完成")
    print("   包含以下功能:")
    print("   - set_seed(): 设置随机种子")
    print("   - visualize_predictions(): 可视化预测结果")
    print("   - plot_confusion_matrix(): 绘制混淆矩阵")
    print("   - save_results()/load_results(): 结果保存和加载")
    print("   - print_model_summary(): 打印模型摘要")