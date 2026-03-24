# test_unet.py
from led.archs.unet_tiny_arch import UNetArch_tiny # 这会触发注册，但只一次
import torch
from led.utils.model_info import print_model_info
model = UNetArch_tiny(inchannels=4, outchannels=4, channels=16)
print_model_info(model, model_name='Denoising Network')
# 测试前向传播
x = torch.randn(1, 4, 100, 100)
y = model(x)
print(f"\n输入形状: {x.shape}")
print(f"输出形状: {y.shape}")