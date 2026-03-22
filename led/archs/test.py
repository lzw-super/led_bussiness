import torch
from led.archs.unet_dws_arch import UNetArch_dws

# 初始化原配置的UNet（输入4通道，输出4通道，基础通道32）
net = UNetArch_dws(inchannels=4, outchannels=4, channels=32)
# 计算参数量
total_params = sum(p.numel() for p in net.parameters())
print(f"轻量化后总参数量: {total_params / 1e6:.2f}M")  # 原普通卷积版本约1.48M，轻量化后约0.23M（减少84.5%）

# 测试前向传播兼容性
x = torch.randn(1, 4, 256, 256)
out = net(x)
print(f"输入形状: {x.shape}, 输出形状: {out.shape}")  # 应输出 (1,4,256,256)