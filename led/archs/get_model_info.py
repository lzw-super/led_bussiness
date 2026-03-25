# test_unet.py
from led.archs.unet_tiny_arch import UNetArch_tiny # 这会触发注册，但只一次
import torch
from led.utils.model_info import print_model_info
from thop import profile
import glob
model = UNetArch_tiny(inchannels=4, outchannels=4, channels=16)
print_model_info(model, model_name='Denoising Network',input_shape=(1, 4, 128, 128))
# 测试前向传播
x = torch.randn(1, 4, 128, 128)
y = model(x)
print(f"\n输入形状: {x.shape}")
print(f"输出形状: {y.shape}")

