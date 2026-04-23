# test_unet.py
from led.archs.unet_tiny_400k_arch import UNetArch_tiny_400k # 这会触发注册，但只一次
from led.archs.unet_tiny_arch import UNetArch_tiny # 这会触发注册，但只一次
from led.archs.unet_tiny_arch_mix import UNetArch_tiny_mix # 导入新创建的混合模型
from led.archs.tiny_denoise_net_arch import TinyDenoiseNet # 导入新创建的轻量级去噪网络
import torch
from led.utils.model_info import print_model_info
from thop import profile
import glob

# 测试新创建的UNetArch_tiny_mix模型
print("="*70)
print("测试 UNetArch_tiny_mix (混合架构，输入82x80x8，输出82x80x4)")
print("="*70)
model_mix = UNetArch_tiny_mix(inchannels=8, outchannels=4, channels=32)
print_model_info(model_mix, model_name='UNetArch_tiny_mix', input_shape=(1, 8, 82, 80))

# 测试前向传播
x = torch.randn(1, 8, 82, 80)
y = model_mix(x)
print(f"\n输入形状: {x.shape}")
print(f"输出形状: {y.shape}")

