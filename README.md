# image-classifier-cnn

基于PyTorch的卷积神经网络图像分类器，使用CIFAR-10数据集，包含完整的训练、评估和推理流程。

## 📋 项目概述

本项目是GitHub AI开源计划的第一阶段项目，旨在通过实践深度学习项目快速建立GitHub活跃轨迹并掌握AI工程核心技能。项目实现了一个简单的CNN模型，能够对CIFAR-10数据集中的10类物体图像进行分类。

**核心目标**：
- 提供完整、注释清晰的PyTorch深度学习项目模板
- 展示从数据加载到模型部署的全流程
- 建立规范的代码结构和文档标准
- 便于快速学习和二次开发

## ✨ 功能特性

### ✅ 已完成功能
- **数据加载**：自动下载CIFAR-10数据集，支持训练/验证/测试集分割
- **数据增强**：包含随机水平翻转、随机裁剪等数据增强技术
- **模型架构**：实现SimpleCNN模型，包含两个卷积层和三个全连接层
- **训练流程**：完整的训练循环，支持学习率调度和模型保存
- **评估工具**：提供准确率、损失计算，支持混淆矩阵可视化
- **预测接口**：支持单张图像分类预测，输出类别概率
- **代码规范**：所有函数/类包含完整文档字符串，关键逻辑有行内注释

### 🔄 计划功能
- 支持更多CNN架构（ResNet、VGG等）
- 模型量化与优化
- Web界面部署
- 实时摄像头分类

## 🛠️ 技术栈

### 核心框架
- **Python 3.8+**：主要编程语言
- **PyTorch 2.0+**：深度学习框架
- **torchvision**：计算机视觉库

### 数据处理
- **NumPy**：数值计算
- **PIL/Pillow**：图像处理

### 可视化
- **Matplotlib**：图表绘制
- **Seaborn**：统计可视化

### 开发工具
- **pytest**：单元测试
- **flake8**：代码检查
- **black**：代码格式化

## 🚀 快速开始

### 1. 环境配置

```bash
# 克隆项目
git clone <repository-url>
cd image-classifier-cnn

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或 venv\Scripts\activate  # Windows

# 安装依赖
pip install -r requirements.txt
```

### 2. 运行演示脚本

```bash
# 运行完整演示（包含数据集展示、模型测试、简化训练、预测演示）
python demo.py
```

### 3. 完整训练

```bash
# 使用默认配置训练10个epoch
python -m src.main train --epochs 10

# 使用自定义参数
python -m src.main train --epochs 20 --batch_size 64 --learning_rate 0.001
```

### 4. 模型评估

```bash
# 评估训练好的模型
python -m src.main evaluate --model_path ./saved_models/simplecnn_best.pth

# 评估并可视化
python -m src.main evaluate --model_path ./saved_models/simplecnn_best.pth --visualize --confusion_matrix
```

### 5. 单图预测

```bash
# 使用模型预测单张图像
python -m src.main predict --image_path ./test_image.jpg --model_path ./saved_models/simplecnn_best.pth
```

## 📁 项目结构

```
image-classifier-cnn/
├── src/                    # 源代码目录
│   ├── config.py          # 配置文件（数据类配置）
│   ├── model.py           # CNN模型定义
│   ├── dataset.py         # 数据加载和预处理
│   ├── train.py           # 训练循环和模型管理
│   ├── utils.py           # 工具函数（可视化、指标计算）
│   └── main.py            # 主程序入口（命令行接口）
│
├── tests/                  # 单元测试
│   ├── __init__.py
│   ├── test_model.py      # 模型测试
│   └── test_dataset.py    # 数据集测试
│
├── docs/                   # 项目文档（自动创建）
├── data/                   # 数据集存储目录（自动创建）
├── saved_models/           # 模型保存目录（自动创建）
├── results/                # 实验结果目录（自动创建）
│
├── requirements.txt        # Python依赖列表
├── .gitignore             # Git忽略文件
├── demo.py                # 演示脚本
└── README.md              # 本文档
```

## 📊 使用示例

### 示例1：快速训练和评估

```python
# 导入必要模块
from config import config
from dataset import CIFAR10Dataset
from model import SimpleCNN
from train import Trainer

# 加载数据集
dataset_manager = CIFAR10Dataset(config)
dataset_manager.load_datasets()
dataset_manager.create_data_loaders()
train_loader, val_loader, test_loader = dataset_manager.get_data_loaders()

# 创建模型
model = SimpleCNN()

# 创建训练器并训练
trainer = Trainer(model, config, train_loader, val_loader, test_loader)
results = trainer.train()

# 评估模型
test_loss, test_acc = trainer.validate(test_loader)
print(f"测试准确率: {test_acc:.2f}%")
```

### 示例2：单张图像预测

```python
from PIL import Image
import torch
import torchvision.transforms as transforms

# 加载模型
model = SimpleCNN()
model.load_state_dict(torch.load('./saved_models/simplecnn_best.pth'))
model.eval()

# 预处理图像
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

image = Image.open('your_image.jpg').convert('RGB')
input_tensor = transform(image).unsqueeze(0)

# 预测
with torch.no_grad():
    output = model(input_tensor)
    probability = torch.nn.functional.softmax(output, dim=1)
    predicted_class = torch.argmax(probability, dim=1).item()

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
           'dog', 'frog', 'horse', 'ship', 'truck']
print(f"预测类别: {classes[predicted_class]}")
```

## 🔧 主要模块说明

### 1. config.py
- **功能**：集中管理所有配置参数
- **包含**：数据集配置、模型架构、训练超参数、路径配置
- **特点**：使用数据类，支持类型提示，便于修改和扩展

### 2. model.py
- **功能**：定义SimpleCNN神经网络架构
- **包含**：卷积层、池化层、全连接层、前向传播、预测方法
- **特点**：支持参数初始化、参数量统计、类别名称映射

### 3. dataset.py
- **功能**：CIFAR-10数据集管理
- **包含**：数据下载、预处理、增强、数据加载器创建
- **特点**：自动分割验证集，支持数据可视化

### 4. train.py
- **功能**：模型训练和评估
- **包含**：训练循环、验证、模型保存、学习率调度
- **特点**：记录训练历史，支持早停，自动保存最佳模型

### 5. utils.py
- **功能**：辅助工具函数
- **包含**：可视化、指标计算、文件操作、模型摘要
- **特点**：模块化设计，便于复用

## 📈 实验结果

### 训练配置
- **模型**：SimpleCNN（约1.2M参数）
- **数据集**：CIFAR-10（50k训练，10k测试）
- **超参数**：学习率0.001，批大小64，动量0.9，权重衰减0.0001
- **训练轮数**：10个epoch

### 预期性能
- **训练准确率**：约85-90%
- **验证准确率**：约75-80%
- **测试准确率**：约75-80%
- **训练时间**：约10-15分钟（GPU）或1-2小时（CPU）

### 可视化结果
项目支持生成以下可视化图表：
- 训练/验证损失曲线
- 训练/验证准确率曲线
- 学习率变化曲线
- 混淆矩阵
- 预测结果示例

## 🤝 贡献指南

我们欢迎任何形式的贡献！以下是参与项目的步骤：

### 1. 开发流程
1. Fork本仓库
2. 创建功能分支 (`git checkout -b feat/your-feature`)
3. 提交更改 (`git commit -m 'feat: 添加新功能'`)
4. 推送到分支 (`git push origin feat/your-feature`)
5. 创建Pull Request

### 2. 代码规范
- 遵循PEP 8风格指南
- 所有函数/类必须包含文档字符串
- 关键逻辑需有行内注释
- 提交前运行测试：`pytest tests/`
- 格式化代码：`black src/ tests/`

### 3. 提交信息规范
使用约定式提交：
- `feat:` 新功能
- `fix:` 错误修复
- `docs:` 文档更新
- `style:` 代码格式
- `refactor:` 代码重构
- `test:` 测试相关
- `chore:` 构建过程或辅助工具

### 4. 报告问题
请使用GitHub Issues报告bug或提出功能建议。

## 📄 许可证

本项目采用MIT许可证。详情请见[LICENSE](LICENSE)文件。

## 🙏 致谢

- **CIFAR-10数据集**：由Alex Krizhevsky、Vinod Nair和Geoffrey Hinton收集
- **PyTorch团队**：提供优秀的深度学习框架
- **GitHub AI开源计划**：项目组织和管理框架

## 📞 联系方式

如有问题或建议，请通过以下方式联系：
- GitHub Issues：[项目Issues页面](<repository-url>/issues)
- 电子邮件：[your-email@example.com]

---

**GitHub AI开源计划** · 让AI开发更简单、更专业

*最后更新：2026-02-25*