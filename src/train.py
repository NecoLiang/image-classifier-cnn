"""
image-classifier-cnn - 训练模块

本文件负责：
1. 模型训练循环
2. 验证和测试评估
3. 学习率调度
4. 模型保存和日志记录
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR
import time
import os
from typing import Dict, Tuple, List, Optional
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt


class Trainer:
    """
    模型训练器
    
    功能：
    - 管理整个训练过程
    - 记录训练指标
    - 保存最佳模型
    - 生成训练可视化
    """
    
    def __init__(self, model, config, train_loader, val_loader, test_loader):
        """
        初始化训练器
        
        参数:
        ----------
        model : nn.Module
            要训练的模型
        config : Config
            项目配置对象
        train_loader : DataLoader
            训练集数据加载器
        val_loader : DataLoader
            验证集数据加载器
        test_loader : DataLoader
            测试集数据加载器
        """
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        
        # 设备设置
        self.device = torch.device(config.device)
        self.model = self.model.to(self.device)
        
        # 损失函数和优化器
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay
        )
        
        # 学习率调度器
        self.scheduler = StepLR(
            self.optimizer,
            step_size=config.step_size,
            gamma=config.gamma
        )
        
        # 训练历史记录
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        # 最佳模型跟踪
        self.best_val_acc = 0.0
        self.best_model_path = None
        
        # 创建模型保存目录
        if config.save_model:
            os.makedirs(config.model_save_path, exist_ok=True)
        
        print(f"🚀 训练器初始化完成")
        print(f"   设备: {self.device}")
        print(f"   优化器: SGD (lr={config.learning_rate}, momentum={config.momentum})")
        print(f"   损失函数: 交叉熵损失")
        print(f"   调度器: StepLR (step_size={config.step_size}, gamma={config.gamma})")
    
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """
        训练一个epoch
        
        参数:
        ----------
        epoch : int
            当前epoch序号
        
        返回:
        ----------
        Tuple[float, float]
            平均训练损失和准确率
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # 使用tqdm进度条
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch:03d}', leave=False)
        
        for batch_idx, (images, labels) in enumerate(pbar):
            # 数据移动到设备
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # 梯度清零
            self.optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            self.optimizer.step()
            
            # 计算统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 更新进度条
            current_loss = total_loss / (batch_idx + 1)
            current_acc = 100. * correct / total
            pbar.set_postfix({
                'loss': f'{current_loss:.4f}',
                'acc': f'{current_acc:.2f}%'
            })
            
            # 定期日志
            if batch_idx % self.config.log_interval == 0:
                print(f'  批次 {batch_idx:04d}/{len(self.train_loader):04d} | '
                      f'损失: {current_loss:.4f} | 准确率: {current_acc:.2f}%')
        
        # 计算epoch统计
        avg_loss = total_loss / len(self.train_loader)
        avg_acc = 100. * correct / total
        
        return avg_loss, avg_acc
    
    def validate(self, loader) -> Tuple[float, float]:
        """
        在给定数据加载器上评估模型
        
        参数:
        ----------
        loader : DataLoader
            数据加载器（验证集或测试集）
        
        返回:
        ----------
        Tuple[float, float]
            平均损失和准确率
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in loader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        avg_loss = total_loss / len(loader)
        avg_acc = 100. * correct / total
        
        return avg_loss, avg_acc
    
    def save_model(self, epoch: int, val_acc: float, is_best: bool = False) -> str:
        """
        保存模型检查点
        
        参数:
        ----------
        epoch : int
            当前epoch序号
        val_acc : float
            验证集准确率
        is_best : bool
            是否为最佳模型
        
        返回:
        ----------
        str
            模型保存路径
        """
        if not self.config.save_model:
            return None
        
        # 创建检查点字典
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'val_acc': val_acc,
            'history': self.history,
            'config': self.config
        }
        
        # 基础保存路径
        base_path = os.path.join(
            self.config.model_save_path,
            f'{self.config.model_name.lower()}_epoch{epoch:03d}_acc{val_acc:.2f}.pth'
        )
        
        # 保存检查点
        torch.save(checkpoint, base_path)
        print(f"💾 模型检查点已保存: {base_path}")
        
        # 如果是最佳模型，创建硬链接
        if is_best:
            best_path = os.path.join(
                self.config.model_save_path,
                f'{self.config.model_name.lower()}_best.pth'
            )
            
            # 如果已存在最佳模型，删除
            if os.path.exists(best_path):
                os.remove(best_path)
            
            # 创建硬链接（或复制）
            try:
                os.link(base_path, best_path)
            except:
                import shutil
                shutil.copy2(base_path, best_path)
            
            self.best_model_path = best_path
            print(f"🏆 最佳模型已更新: {best_path}")
        
        return base_path
    
    def train(self) -> Dict:
        """
        执行完整训练过程
        
        返回:
        ----------
        Dict
            训练结果和指标
        """
        print(f"\n{'='*60}")
        print(f"🚀 开始模型训练")
        print(f"{'='*60}")
        
        start_time = time.time()
        
        for epoch in range(1, self.config.num_epochs + 1):
            epoch_start_time = time.time()
            
            print(f"\n📈 Epoch {epoch:03d}/{self.config.num_epochs:03d}")
            print(f"{'-'*40}")
            
            # 训练一个epoch
            train_loss, train_acc = self.train_epoch(epoch)
            
            # 验证
            val_loss, val_acc = self.validate(self.val_loader)
            
            # 记录学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 更新历史记录
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            # 更新学习率
            self.scheduler.step()
            
            # 计算epoch时间
            epoch_time = time.time() - epoch_start_time
            
            # 打印epoch结果
            print(f"✅ Epoch {epoch:03d} 完成 | 时间: {epoch_time:.1f}秒")
            print(f"   训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}%")
            print(f"   验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.2f}%")
            print(f"   学习率: {current_lr:.6f}")
            
            # 保存最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.save_model(epoch, val_acc, is_best=True)
            
            # 定期保存检查点
            if epoch % 5 == 0:
                self.save_model(epoch, val_acc, is_best=False)
        
        # 训练完成
        total_time = time.time() - start_time
        
        print(f"\n{'='*60}")
        print(f"🎉 训练完成！")
        print(f"{'='*60}")
        print(f"📊 最终结果:")
        print(f"   最佳验证准确率: {self.best_val_acc:.2f}%")
        print(f"   总训练时间: {total_time:.1f}秒")
        print(f"   平均每epoch时间: {total_time/self.config.num_epochs:.1f}秒")
        
        # 在测试集上评估最佳模型
        if self.best_model_path and os.path.exists(self.best_model_path):
            print(f"\n🧪 加载最佳模型进行测试集评估...")
            
            # 加载最佳模型
            checkpoint = torch.load(self.best_model_path)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            # 测试集评估
            test_loss, test_acc = self.validate(self.test_loader)
            print(f"📊 测试集结果:")
            print(f"   测试损失: {test_loss:.4f}")
            print(f"   测试准确率: {test_acc:.2f}%")
        else:
            # 使用当前模型评估
            test_loss, test_acc = self.validate(self.test_loader)
            print(f"\n📊 测试集结果（当前模型）:")
            print(f"   测试损失: {test_loss:.4f}")
            print(f"   测试准确率: {test_acc:.2f}%")
        
        return {
            'best_val_acc': self.best_val_acc,
            'test_acc': test_acc,
            'test_loss': test_loss,
            'total_time': total_time,
            'history': self.history,
            'best_model_path': self.best_model_path
        }
    
    def plot_training_history(self, save_path: Optional[str] = None) -> None:
        """
        绘制训练历史图表
        
        参数:
        ----------
        save_path : Optional[str]
            保存图表的路径，如果为None则不保存
        """
        if not self.history['train_loss']:
            print("⚠️  没有训练历史数据可绘制")
            return
        
        epochs = range(1, len(self.history['train_loss']) + 1)
        
        # 创建2x2的子图
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))
        
        # 损失曲线
        axes[0, 0].plot(epochs, self.history['train_loss'], 'b-', label='训练损失')
        axes[0, 0].plot(epochs, self.history['val_loss'], 'r-', label='验证损失')
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('损失')
        axes[0, 0].set_title('训练和验证损失')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # 准确率曲线
        axes[0, 1].plot(epochs, self.history['train_acc'], 'b-', label='训练准确率')
        axes[0, 1].plot(epochs, self.history['val_acc'], 'r-', label='验证准确率')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('准确率 (%)')
        axes[0, 1].set_title('训练和验证准确率')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # 学习率曲线
        axes[1, 0].plot(epochs, self.history['learning_rate'], 'g-')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('学习率')
        axes[1, 0].set_title('学习率变化')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 训练与验证准确率对比
        axes[1, 1].plot(epochs, self.history['train_acc'], 'b-', alpha=0.5, label='训练')
        axes[1, 1].plot(epochs, self.history['val_acc'], 'r-', alpha=0.5, label='验证')
        axes[1, 1].fill_between(epochs, 
                               self.history['train_acc'], 
                               self.history['val_acc'],
                               alpha=0.2, color='purple')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('准确率 (%)')
        axes[1, 1].set_title('训练-验证准确率差异')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle(f'{self.config.model_name} 训练历史 (最佳验证准确率: {self.best_val_acc:.2f}%)', 
                    fontsize=14, y=1.02)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"📈 训练历史图表已保存: {save_path}")
        
        plt.show()


if __name__ == "__main__":
    """训练模块测试"""
    print("🧪 训练模块测试开始...")
    
    # 导入相关模块
    import sys
    sys.path.append(".")
    
    from config import config
    from model import SimpleCNN
    from dataset import CIFAR10Dataset
    
    # 修改配置为快速测试
    config.num_epochs = 2
    config.batch_size = 32
    
    print("📋 配置:")
    print(f"   训练轮数: {config.num_epochs}")
    print(f"   批大小: {config.batch_size}")
    print(f"   设备: {config.device}")
    
    # 创建数据集
    print("\n📥 加载数据集...")
    dataset_manager = CIFAR10Dataset(config)
    dataset_manager.load_datasets()
    dataset_manager.create_data_loaders()
    
    train_loader, val_loader, test_loader = dataset_manager.get_data_loaders()
    
    # 创建模型
    print("\n🏗️  创建模型...")
    model = SimpleCNN(
        input_shape=(3, config.image_size[0], config.image_size[1]),
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes
    )
    
    # 创建训练器
    print("\n⚙️  初始化训练器...")
    trainer = Trainer(model, config, train_loader, val_loader, test_loader)
    
    # 执行训练
    print("\n🎬 开始测试训练...")
    results = trainer.train()
    
    print(f"\n✅ 训练模块测试完成")
    print(f"   最佳验证准确率: {results['best_val_acc']:.2f}%")
    print(f"   测试准确率: {results['test_acc']:.2f}%")