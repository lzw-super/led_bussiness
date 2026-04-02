# test_unet.py
from led.archs.unet_tiny_400k_arch import UNetArch_tiny_400k # 这会触发注册，但只一次
from led.archs.unet_tiny_arch import UNetArch_tiny # 这会触发注册，但只一次
from led.archs.tiny_denoise_net_arch import TinyDenoiseNet # 导入新创建的轻量级去噪网络
import torch
from led.utils.model_info import print_model_info
from thop import profile
import glob

# 测试新创建的TinyDenoiseNet
print("="*70)
print("测试 TinyDenoiseNet (轻量级去噪网络)")
print("="*70)
model = TinyDenoiseNet(img_channel=4, width=12, middle_blk_num=1,
                       enc_blk_nums=[1, 1, 1], dec_blk_nums=[1, 1, 1])
print_model_info(model, model_name='TinyDenoiseNet', input_shape=(1, 4, 128, 128))

# 测试前向传播
x = torch.randn(1, 4, 128, 128)
y = model(x)
print(f"\n输入形状: {x.shape}")
print(f"输出形状: {y.shape}")

