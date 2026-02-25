"""
image-classifier-cnn - 主程序入口

功能描述：
- 协调整个图像分类器项目的训练和评估流程
- 提供命令行接口，支持训练、评估、推理等模式
"""

import argparse
import sys
import os
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent))

from config import config
from model import SimpleCNN
from dataset import CIFAR10Dataset
from train import Trainer
from utils import set_seed, visualize_predictions, plot_confusion_matrix, save_results


def train_mode(args):
    """训练模式"""
    print("🎯 进入训练模式")
    print("=" * 60)
    
    # 设置随机种子
    set_seed(config.seed)
    
    # 创建数据集
    print("\n📥 加载数据集...")
    dataset_manager = CIFAR10Dataset(config)
    dataset_manager.load_datasets()
    dataset_manager.create_data_loaders()
    
    train_loader, val_loader, test_loader = dataset_manager.get_data_loaders()
    
    # 可视化数据集样本
    if args.visualize:
        print("\n📊 可视化数据集样本...")
        dataset_manager.visualize_samples(num_samples=10)
    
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
    print("\n🚀 开始训练...")
    results = trainer.train()
    
    # 绘制训练历史
    if args.plot:
        print("\n📈 绘制训练历史...")
        trainer.plot_training_history(save_path="./results/training_history.png")
    
    # 保存结果
    print("\n💾 保存训练结果...")
    save_results(results, file_path="./results/training_results.json")
    
    print("\n✅ 训练完成！")
    return results


def evaluate_mode(args):
    """评估模式"""
    print("🎯 进入评估模式")
    print("=" * 60)
    
    # 加载数据集
    dataset_manager = CIFAR10Dataset(config)
    dataset_manager.load_datasets()
    dataset_manager.create_data_loaders()
    
    _, _, test_loader = dataset_manager.get_data_loaders()
    
    # 创建模型
    model = SimpleCNN(
        input_shape=(3, config.image_size[0], config.image_size[1]),
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes
    )
    
    # 加载模型权重
    if args.model_path and os.path.exists(args.model_path):
        print(f"📂 加载模型权重: {args.model_path}")
        checkpoint = torch.load(args.model_path)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("⚠️  未提供有效模型路径，使用随机初始化的模型")
    
    # 移动到设备
    device = torch.device(config.device)
    model = model.to(device)
    
    # 评估模型
    from train import Trainer
    trainer = Trainer(model, config, None, None, test_loader)
    test_loss, test_acc = trainer.validate(test_loader)
    
    print(f"\n📊 评估结果:")
    print(f"   测试损失: {test_loss:.4f}")
    print(f"   测试准确率: {test_acc:.2f}%")
    
    # 可视化预测结果
    if args.visualize:
        print("\n📊 可视化预测结果...")
        visualize_predictions(
            model, 
            test_loader, 
            dataset_manager.classes,
            num_images=min(10, args.num_samples),
            device=config.device
        )
    
    # 绘制混淆矩阵
    if args.confusion_matrix:
        print("\n📊 绘制混淆矩阵...")
        plot_confusion_matrix(
            model,
            test_loader,
            dataset_manager.classes,
            device=config.device,
            save_path="./results/confusion_matrix.png" if args.save else None
        )
    
    return {
        'test_loss': test_loss,
        'test_acc': test_acc,
        'model_path': args.model_path
    }


def predict_mode(args):
    """预测模式"""
    print("🎯 进入预测模式")
    print("=" * 60)
    
    # 检查输入图像
    if not os.path.exists(args.image_path):
        print(f"❌ 图像文件不存在: {args.image_path}")
        return None
    
    # 创建模型
    model = SimpleCNN(
        input_shape=(3, config.image_size[0], config.image_size[1]),
        hidden_dims=config.hidden_dims,
        num_classes=config.num_classes
    )
    
    # 加载模型权重
    if args.model_path and os.path.exists(args.model_path):
        print(f"📂 加载模型权重: {args.model_path}")
        checkpoint = torch.load(args.model_path)
        
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("⚠️  未提供模型路径，使用随机初始化的模型")
    
    # 移动到设备
    device = torch.device(config.device)
    model = model.to(device)
    model.eval()
    
    # 加载并预处理图像
    from PIL import Image
    import torchvision.transforms as transforms
    
    # 定义预处理
    preprocess = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(config.mean, config.std)
    ])
    
    # 加载图像
    image = Image.open(args.image_path).convert('RGB')
    input_tensor = preprocess(image).unsqueeze(0).to(device)
    
    # 预测
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        prob, predicted = torch.max(probabilities, 1)
    
    # 获取类别名称
    classes = [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck'
    ]
    
    predicted_class = classes[predicted.item()]
    confidence = prob.item() * 100
    
    print(f"\n📊 预测结果:")
    print(f"   输入图像: {args.image_path}")
    print(f"   预测类别: {predicted_class} (索引: {predicted.item()})")
    print(f"   置信度: {confidence:.2f}%")
    
    # 显示所有类别的概率
    if args.show_all:
        print(f"\n📋 所有类别概率:")
        for i, prob_val in enumerate(probabilities[0].cpu().numpy()):
            print(f"   {classes[i]:<12}: {prob_val*100:6.2f}%")
    
    return {
        'image_path': args.image_path,
        'predicted_class': predicted_class,
        'predicted_idx': predicted.item(),
        'confidence': confidence,
        'probabilities': probabilities[0].cpu().numpy().tolist()
    }


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="PyTorch CIFAR-10图像分类器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 训练模型
  python main.py train --epochs 10 --visualize
  
  # 评估模型
  python main.py evaluate --model_path ./saved_models/model_best.pth
  
  # 单张图像预测
  python main.py predict --image_path ./test_image.jpg --model_path ./saved_models/model_best.pth
  
  # 查看帮助
  python main.py --help
        """
    )
    
    # 子命令
    subparsers = parser.add_subparsers(dest='mode', help='运行模式')
    
    # 训练模式
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--epochs', type=int, default=10, help='训练轮数')
    train_parser.add_argument('--batch_size', type=int, default=64, help='批大小')
    train_parser.add_argument('--learning_rate', type=float, default=0.001, help='学习率')
    train_parser.add_argument('--visualize', action='store_true', help='可视化数据集样本')
    train_parser.add_argument('--plot', action='store_true', help='绘制训练历史图表')
    
    # 评估模式
    eval_parser = subparsers.add_parser('evaluate', help='评估模型')
    eval_parser.add_argument('--model_path', type=str, required=True, help='模型权重路径')
    eval_parser.add_argument('--visualize', action='store_true', help='可视化预测结果')
    eval_parser.add_argument('--confusion_matrix', action='store_true', help='绘制混淆矩阵')
    eval_parser.add_argument('--num_samples', type=int, default=10, help='可视化样本数量')
    eval_parser.add_argument('--save', action='store_true', help='保存可视化结果')
    
    # 预测模式
    predict_parser = subparsers.add_parser('predict', help='单张图像预测')
    predict_parser.add_argument('--image_path', type=str, required=True, help='图像文件路径')
    predict_parser.add_argument('--model_path', type=str, help='模型权重路径')
    predict_parser.add_argument('--show_all', action='store_true', help='显示所有类别概率')
    
    # 解析参数
    args = parser.parse_args()
    
    # 如果没有提供模式，显示帮助
    if not args.mode:
        parser.print_help()
        return
    
    # 更新配置（根据命令行参数）
    if args.mode == 'train':
        if hasattr(args, 'epochs'):
            config.num_epochs = args.epochs
        if hasattr(args, 'batch_size'):
            config.batch_size = args.batch_size
        if hasattr(args, 'learning_rate'):
            config.learning_rate = args.learning_rate
        
        # 执行训练
        results = train_mode(args)
        
    elif args.mode == 'evaluate':
        # 导入torch（仅在此模式需要）
        global torch
        import torch
        
        # 执行评估
        results = evaluate_mode(args)
        
    elif args.mode == 'predict':
        # 导入torch（仅在此模式需要）
        global torch
        import torch
        
        # 执行预测
        results = predict_mode(args)
        
    else:
        print(f"❌ 未知模式: {args.mode}")
        return
    
    print("\n🎉 程序执行完成！")
    return results


if __name__ == "__main__":
    main()