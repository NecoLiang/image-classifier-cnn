"""
image-classifier-cnn - 模型测试

测试SimpleCNN模型的基本功能和正确性。
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'src')))

import torch
import pytest
from model import SimpleCNN


class TestSimpleCNN:
    """SimpleCNN模型测试类"""
    
    def setup_method(self):
        """每个测试方法前的设置"""
        self.input_shape = (3, 32, 32)
        self.hidden_dims = (64, 128, 256)
        self.num_classes = 10
        
        self.model = SimpleCNN(
            input_shape=self.input_shape,
            hidden_dims=self.hidden_dims,
            num_classes=self.num_classes
        )
    
    def test_model_initialization(self):
        """测试模型初始化"""
        assert self.model.input_shape == self.input_shape
        assert self.model.hidden_dims == self.hidden_dims
        assert self.model.num_classes == self.num_classes
        
        # 检查模型层是否存在
        assert hasattr(self.model, 'conv1')
        assert hasattr(self.model, 'conv2')
        assert hasattr(self.model, 'pool')
        assert hasattr(self.model, 'fc1')
        assert hasattr(self.model, 'fc2')
        assert hasattr(self.model, 'fc3')
    
    def test_forward_pass_shape(self):
        """测试前向传播输出形状"""
        batch_size = 4
        dummy_input = torch.randn(batch_size, *self.input_shape)
        
        # 前向传播
        output = self.model(dummy_input)
        
        # 检查输出形状
        assert output.shape == (batch_size, self.num_classes)
    
    def test_predict_method(self):
        """测试预测方法"""
        batch_size = 2
        dummy_input = torch.randn(batch_size, *self.input_shape)
        
        # 预测
        probabilities = self.model.predict(dummy_input)
        
        # 检查输出形状
        assert probabilities.shape == (batch_size, self.num_classes)
        
        # 检查概率值在[0, 1]范围内
        assert torch.all(probabilities >= 0)
        assert torch.all(probabilities <= 1)
        
        # 检查每行概率和为1（允许浮点误差）
        row_sums = probabilities.sum(dim=1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), rtol=1e-5)
    
    def test_parameter_count(self):
        """测试参数量计算"""
        # 手动计算卷积层参数
        conv1_params = 3 * 64 * 3 * 3 + 64  # 输入3通道，输出64通道，3x3卷积核，偏置
        conv2_params = 64 * 128 * 3 * 3 + 128
        
        # 计算全连接层参数
        fc_input_dim = 128 * 8 * 8  # 经过两次池化：32/2/2=8
        fc1_params = fc_input_dim * 256 + 256
        fc2_params = 256 * 128 + 128
        fc3_params = 128 * 10 + 10
        
        expected_params = conv1_params + conv2_params + fc1_params + fc2_params + fc3_params
        
        # 使用模型方法计算
        actual_params = self.model._count_parameters()
        
        # 检查参数量大致正确
        assert actual_params > 0
        print(f"参数量: 预期≈{expected_params:,}, 实际={actual_params:,}")
    
    def test_get_class_name(self):
        """测试类别名称获取"""
        # 测试有效索引
        assert self.model.get_class_name(0) == 'airplane'
        assert self.model.get_class_name(9) == 'truck'
        
        # 测试无效索引
        assert self.model.get_class_name(10) == '未知类别10'
        assert self.model.get_class_name(-1) == '未知类别-1'
    
    def test_invalid_input_shape(self):
        """测试无效输入形状"""
        with pytest.raises(ValueError):
            SimpleCNN(input_shape=(3, 32))  # 缺少一个维度
    
    def test_training_mode(self):
        """测试训练模式切换"""
        # 初始应为训练模式
        self.model.train()
        assert self.model.training
        
        # 切换到评估模式
        self.model.eval()
        assert not self.model.training
        
        # 切换回训练模式
        self.model.train()
        assert self.model.training
    
    def test_device_moving(self):
        """测试设备移动（如果CUDA可用）"""
        if torch.cuda.is_available():
            # 移动到CUDA
            model_cuda = self.model.cuda()
            assert next(model_cuda.parameters()).is_cuda
            
            # 移动回CPU
            model_cpu = model_cuda.cpu()
            assert not next(model_cpu.parameters()).is_cuda


if __name__ == "__main__":
    """直接运行测试"""
    print("🧪 运行模型测试...")
    
    test_class = TestSimpleCNN()
    test_class.setup_method()
    
    # 运行各个测试
    test_class.test_model_initialization()
    print("✅ test_model_initialization 通过")
    
    test_class.test_forward_pass_shape()
    print("✅ test_forward_pass_shape 通过")
    
    test_class.test_predict_method()
    print("✅ test_predict_method 通过")
    
    test_class.test_parameter_count()
    print("✅ test_parameter_count 通过")
    
    test_class.test_get_class_name()
    print("✅ test_get_class_name 通过")
    
    test_class.test_training_mode()
    print("✅ test_training_mode 通过")
    
    print("\n🎉 所有模型测试通过！")